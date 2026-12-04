#!/usr/bin/env python3
"""Main orchestration node for auto-detecting and stacking cups into a pyramid."""

import copy
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformException, TransformListener

from cup_stacking_project.motion_controller import MotionController
from cup_stacking_project.pyramid_planner import PyramidPlanner


class CupStackerNode(Node):
    def __init__(self):
        super().__init__('stacker_node')

        self.cup_ids = list(self.declare_parameter('cup_ids', [1, 2, 3, 4, 5, 6]).value)
        self.table_frame = str(self.declare_parameter('table_frame', 'ar_marker_0').value)
        self.auto_measure_cup = bool(self.declare_parameter('auto_measure_cup', True).value)
        self.fallback_table_z = float(self.declare_parameter('fallback_table_z', -0.12).value)

        self.cup_height = float(self.declare_parameter('cup_height', 0.095).value)
        self.cup_top_radius = float(self.declare_parameter('cup_top_radius', 0.036).value)
        self.spacing_factor = float(self.declare_parameter('spacing_factor', 2.35).value)

        self.pyramid_x = float(self.declare_parameter('pyramid_x', 0.45).value)
        self.pyramid_y = float(self.declare_parameter('pyramid_y', 0.10).value)
        self.pyramid_offset_x = float(self.declare_parameter('pyramid_offset_x', 0.0).value)
        self.pyramid_offset_y = float(self.declare_parameter('pyramid_offset_y', 0.15).value)

        self.gripper_length = float(self.declare_parameter('gripper_length', 0.14).value)
        self.pre_grasp_clearance = float(self.declare_parameter('pre_grasp_clearance', 0.06).value)
        self.table_clearance = float(self.declare_parameter('table_clearance', 0.01).value)
        self.max_tf_age_sec = float(self.declare_parameter('max_tf_age_sec', 1.0).value)
        self.segment_duration_sec = float(self.declare_parameter('segment_duration_sec', 2.0).value)

        quat = (
            float(self.declare_parameter('qx', 0.0).value),
            float(self.declare_parameter('qy', 1.0).value),
            float(self.declare_parameter('qz', 0.0).value),
            float(self.declare_parameter('qw', 0.0).value),
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.joint_state: JointState | None = None
        self.home_joint_state: JointState | None = None

        self.create_subscription(JointState, '/joint_states', self._on_joint_state, 1)
        self.motion = MotionController(self, quat_xyzw=quat)
        self.motion.ensure_trajectory_controller()

    def _on_joint_state(self, msg: JointState):
        self.joint_state = msg
        if self.home_joint_state is None:
            self.home_joint_state = copy.deepcopy(msg)

    def _lookup_xyz(self, frame_id: str) -> np.ndarray | None:
        try:
            tf = self.tf_buffer.lookup_transform('base_link', frame_id, Time())
            age = (self.get_clock().now() - Time.from_msg(tf.header.stamp)).nanoseconds * 1e-9
            if age > self.max_tf_age_sec:
                return None
            t = tf.transform.translation
            return np.array([t.x, t.y, t.z], dtype=np.float64)
        except TransformException:
            return None

    def _get_wrist_xyz(self) -> np.ndarray | None:
        return self._lookup_xyz('wrist_3_link')

    def _detect_scene(self) -> tuple[float, tuple[float, float], list[tuple[int, np.ndarray]]]:
        table_xyz = self._lookup_xyz(self.table_frame)
        table_z = float(table_xyz[2]) if table_xyz is not None else self.fallback_table_z

        if table_xyz is not None:
            center_xy = (
                float(table_xyz[0]) + self.pyramid_offset_x,
                float(table_xyz[1]) + self.pyramid_offset_y,
            )
        else:
            center_xy = (self.pyramid_x, self.pyramid_y)

        cups: list[tuple[int, np.ndarray]] = []
        for cid in self.cup_ids:
            pos = self._lookup_xyz(f'ar_marker_{int(cid)}')
            if pos is not None:
                cups.append((int(cid), pos))

        if self.auto_measure_cup and table_xyz is not None and cups:
            highest_tag_z = max(float(p[2]) for _, p in cups)
            est_h = highest_tag_z - table_z
            if 0.04 <= est_h <= 0.25:
                self.cup_height = est_h
                self.get_logger().info(f'Auto-estimated cup_height = {self.cup_height:.4f} m')

        return table_z, center_xy, cups

    def run(self):
        while rclpy.ok() and (self.joint_state is None or self.home_joint_state is None):
            rclpy.spin_once(self, timeout_sec=0.1)

        table_z, (cx, cy), cups = self._detect_scene()
        if not cups:
            self.get_logger().error('No cup ArUco tags detected in TF2.')
            return

        planner = PyramidPlanner(
            center_x=cx,
            center_y=cy,
            table_z=table_z,
            cup_height=self.cup_height,
            cup_top_radius=self.cup_top_radius,
            spacing_factor=self.spacing_factor,
        )
        slots = planner.build_slots(num_cups=len(cups))
        self.get_logger().info(f'Detected {len(cups)} cup(s); stacking {len(slots)} pyramid slot(s).')

        grasp_offset = max(0.5 * self.cup_height, self.table_clearance)

        for cid, cup_tag_xyz in cups:
            if not slots:
                break
            slot = slots.pop(0)

            cup_top_z = float(cup_tag_xyz[2])
            cup_bottom_z = cup_top_z - self.cup_height

            p_pre_grasp = np.array([
                cup_tag_xyz[0],
                cup_tag_xyz[1],
                cup_top_z + self.pre_grasp_clearance + self.gripper_length,
            ])
            p_grasp = np.array([
                cup_tag_xyz[0],
                cup_tag_xyz[1],
                cup_bottom_z + grasp_offset + self.gripper_length,
            ])
            p_place_high = np.array([
                slot.x,
                slot.y,
                slot.bottom_z + grasp_offset + self.pre_grasp_clearance + self.gripper_length,
            ])
            p_place_low = np.array([
                slot.x,
                slot.y,
                slot.bottom_z + grasp_offset + self.table_clearance + self.gripper_length,
            ])

            cur_xyz = self._get_wrist_xyz()
            if cur_xyz is None or self.joint_state is None:
                self.get_logger().error('Missing wrist_3_link TF or /joint_states.')
                break

            self.get_logger().info(
                f'Cup #{slot.cup_index} (tag {cid}) -> Tier {slot.tier} Slot {slot.slot} '
                f'at ({slot.x:.3f}, {slot.y:.3f}, z_bot={slot.bottom_z:.3f})'
            )

            steps = [
                (cur_xyz, p_pre_grasp, self.segment_duration_sec),
                (p_pre_grasp, p_grasp, 1.2),
                ('toggle_grip', None, None),
                (p_grasp, p_pre_grasp, 1.2),
                (p_pre_grasp, p_place_high, self.segment_duration_sec),
                (p_place_high, p_place_low, 1.2),
                ('toggle_grip', None, None),
                (p_place_low, p_place_high, 1.2),
            ]

            aborted = False
            for step in steps:
                if step[0] == 'toggle_grip':
                    self.motion.toggle_gripper()
                else:
                    start_p, goal_p, dur = step
                    if not self.motion.move_linear(self.joint_state, start_p, goal_p, dur):
                        self.get_logger().error(f'Motion failed during cup #{slot.cup_index}.')
                        aborted = True
                        break
            if aborted:
                break

        self.get_logger().info('Pyramid stacking sequence finished.')


def main(args=None):
    rclpy.init(args=args)
    node = CupStackerNode()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()