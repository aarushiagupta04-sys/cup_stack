#!/usr/bin/env python3
"""Handles MoveIt IK, trajectory execution, controller switching, and gripper service calls."""

import time
from control_msgs.action import FollowJointTrajectory
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import PoseStamped
from moveit_msgs.srv import GetPositionIK
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from cup_stacking_project.kinematics import UR7E_TWISTS, spatial_jacobian
from cup_stacking_project.trajectories import LinearTrajectory

JOINT_NAMES = [
    'shoulder_pan_joint',
    'shoulder_lift_joint',
    'elbow_joint',
    'wrist_1_joint',
    'wrist_2_joint',
    'wrist_3_joint',
]


class MotionController:
    def __init__(
        self,
        node: Node,
        group_name: str = 'ur_manipulator',
        ik_link_name: str = 'wrist_3_link',
        base_frame: str = 'base_link',
        quat_xyzw: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.0),
    ):
        self.node = node
        self.group_name = group_name
        self.ik_link_name = ik_link_name
        self.base_frame = base_frame
        self.qx, self.qy, self.qz, self.qw = quat_xyzw

        self.ik_client = node.create_client(GetPositionIK, '/compute_ik')
        self.gripper_client = node.create_client(Trigger, '/toggle_gripper')
        self.switch_client = node.create_client(SwitchController, '/controller_manager/switch_controller')
        self.traj_ac = ActionClient(
            node,
            FollowJointTrajectory,
            '/scaled_joint_trajectory_controller/follow_joint_trajectory',
        )

        while not self.ik_client.wait_for_service(timeout_sec=1.0):
            node.get_logger().info('Waiting for /compute_ik service...')

    def current_spatial_jacobian(self, joint_state: JointState) -> np.ndarray:
        q_map = {name: pos for name, pos in zip(joint_state.name, joint_state.position)}
        theta = np.array([q_map[jn] for jn in JOINT_NAMES], dtype=np.float64)
        return spatial_jacobian(theta, UR7E_TWISTS)

    def ensure_trajectory_controller(self):
        if not self.switch_client.wait_for_service(timeout_sec=3.0):
            return
        req = SwitchController.Request()
        req.activate_controllers = ['scaled_joint_trajectory_controller']
        req.deactivate_controllers = [
            'freedrive_mode_controller',
            'forward_position_controller',
            'forward_velocity_controller',
        ]
        req.strictness = SwitchController.Request.BEST_EFFORT
        req.activate_asap = True
        fut = self.switch_client.call_async(req)
        rclpy.spin_until_future_complete(self.node, fut, timeout_sec=3.0)

    def compute_ik(self, joint_state: JointState, x: float, y: float, z: float) -> JointState | None:
        pose = PoseStamped()
        pose.header.frame_id = self.base_frame
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        pose.pose.position.z = float(z)
        pose.pose.orientation.x = self.qx
        pose.pose.orientation.y = self.qy
        pose.pose.orientation.z = self.qz
        pose.pose.orientation.w = self.qw

        req = GetPositionIK.Request()
        req.ik_request.group_name = self.group_name
        req.ik_request.robot_state.joint_state = joint_state
        req.ik_request.ik_link_name = self.ik_link_name
        req.ik_request.pose_stamped = pose
        req.ik_request.timeout = Duration(seconds=3).to_msg()
        req.ik_request.avoid_collisions = True

        fut = self.ik_client.call_async(req)
        rclpy.spin_until_future_complete(self.node, fut, timeout_sec=4.0)
        res = fut.result()
        if res is None or res.error_code.val != res.error_code.SUCCESS:
            self.node.get_logger().warn(f'IK failed for ({x:.3f}, {y:.3f}, {z:.3f})')
            return None
        return res.solution.joint_state

    def move_linear(
        self,
        joint_state: JointState,
        start_xyz: np.ndarray,
        goal_xyz: np.ndarray,
        duration_sec: float = 2.0,
        num_waypoints: int = 15,
    ) -> bool:
        traj = LinearTrajectory(
            start_pos=start_xyz,
            goal_pos=goal_xyz,
            total_time=duration_sec,
            quat_xyzw=(self.qx, self.qy, self.qz, self.qw),
        )
        times = np.linspace(0.0, duration_sec, num_waypoints)
        jt = JointTrajectory()
        jt.joint_names = list(JOINT_NAMES)

        for t in times:
            p = traj.target_pose(float(t))
            sol = self.compute_ik(joint_state, float(p[0]), float(p[1]), float(p[2]))
            if sol is None:
                return False
            q_map = {name: pos for name, pos in zip(sol.name, sol.position)}
            pt = JointTrajectoryPoint()
            pt.positions = [float(q_map[jn]) for jn in JOINT_NAMES]
            pt.time_from_start.sec = int(t)
            pt.time_from_start.nanosec = int((t - int(t)) * 1e9)
            jt.points.append(pt)

        self.traj_ac.wait_for_server()
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = jt

        send_fut = self.traj_ac.send_goal_async(goal)
        rclpy.spin_until_future_complete(self.node, send_fut, timeout_sec=5.0)
        gh = send_fut.result()
        if gh is None or not gh.accepted:
            self.node.get_logger().error('Trajectory goal rejected by controller.')
            return False

        res_fut = gh.get_result_async()
        rclpy.spin_until_future_complete(self.node, res_fut, timeout_sec=duration_sec + 5.0)
        return res_fut.result() is not None

    def toggle_gripper(self, pause_sec: float = 0.4) -> None:
        if not self.gripper_client.wait_for_service(timeout_sec=2.0):
            self.node.get_logger().warn('/toggle_gripper unavailable; skipping gripper toggle.')
            return
        fut = self.gripper_client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(self.node, fut, timeout_sec=2.0)
        time.sleep(pause_sec)