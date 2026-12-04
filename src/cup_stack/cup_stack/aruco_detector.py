#!/usr/bin/env python3
"""Detects cup and reference ArUco tags and publishes poses in base_link."""

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, PointStamped, Pose, PoseArray, TransformStamped
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Int32MultiArray
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray


class ArucoDetectorNode(Node):
    def __init__(self):
        super().__init__('aruco_detector')

        self.image_topic = str(self.declare_parameter('image_topic', '/camera/camera/color/image_raw').value)
        self.info_topic = str(self.declare_parameter('info_topic', '/camera/camera/color/camera_info').value)
        self.target_frame = str(self.declare_parameter('target_frame', 'base_link').value)
        self.dict_name = str(self.declare_parameter('aruco_dict', 'DICT_4X4_50').value)
        self.marker_length = float(self.declare_parameter('marker_length', 0.04).value)

        self.base_tag_id = int(self.declare_parameter('base_tag_id', 0).value)
        self.min_cup_id = int(self.declare_parameter('min_cup_id', 1).value)
        self.max_cup_id = int(self.declare_parameter('max_cup_id', 10).value)
        self.cup_height = float(self.declare_parameter('cup_height', 0.095).value)
        self.cup_top_radius = float(self.declare_parameter('cup_top_radius', 0.036).value)
        self.publish_aruco_tf = bool(self.declare_parameter('publish_aruco_tf', True).value)

        self.camera_matrix: np.ndarray | None = None
        self.dist_coeffs: np.ndarray | None = None
        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = TransformBroadcaster(self)

        dict_code = getattr(cv2.aruco, self.dict_name, cv2.aruco.DICT_4X4_50)
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(dict_code)
        self.aruco_params = cv2.aruco.DetectorParameters()

        self.create_subscription(CameraInfo, self.info_topic, self._on_info, 1)
        self.create_subscription(Image, self.image_topic, self._on_image, 1)

        self.cups_pub = self.create_publisher(PoseArray, '/cup_stacker/detected_cups', 1)
        self.ids_pub = self.create_publisher(Int32MultiArray, '/cup_stacker/cup_ids', 1)
        self.next_cup_pub = self.create_publisher(PointStamped, '/cup_stacker/next_cup_pose', 1)
        self.markers_pub = self.create_publisher(MarkerArray, '/cup_stacker/cup_markers', 1)

        self.get_logger().info(f'ArucoDetectorNode ready ({self.dict_name}, size={self.marker_length}m)')

    def _on_info(self, msg: CameraInfo):
        if self.camera_matrix is None:
            self.camera_matrix = np.array(msg.k, dtype=np.float64).reshape(3, 3)
            self.dist_coeffs = np.array(msg.d, dtype=np.float64)

    def _marker_corners_3d(self) -> np.ndarray:
        half = 0.5 * self.marker_length
        return np.array(
            [
                [-half, half, 0.0],
                [half, half, 0.0],
                [half, -half, 0.0],
                [-half, -half, 0.0],
            ],
            dtype=np.float64,
        )

    def _on_image(self, msg: Image):
        if self.camera_matrix is None or self.dist_coeffs is None:
            return

        bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = cv2.aruco.detectMarkers(gray, self.aruco_dict, parameters=self.aruco_params)
        if ids is None or len(ids) == 0:
            return

        cam_frame = msg.header.frame_id or 'camera_color_optical_frame'
        try:
            tf_to_base = self.tf_buffer.lookup_transform(self.target_frame, cam_frame, Time())
        except TransformException as exc:
            self.get_logger().warn(f'TF {cam_frame} -> {self.target_frame} unavailable: {exc}', throttle_duration_sec=2.0)
            return

        obj_pts = self._marker_corners_3d()
        cups: list[tuple[int, float, float, float]] = []

        for corner, id_arr in zip(corners, ids):
            mid = int(id_arr[0])
            ok, rvec, tvec = cv2.solvePnP(
                obj_pts,
                corner.reshape(4, 2).astype(np.float64),
                self.camera_matrix,
                self.dist_coeffs,
            )
            if not ok:
                continue

            t_cam = tvec.reshape(3)
            q_cam = Rotation.from_rotvec(rvec.reshape(3)).as_quat()

            if self.publish_aruco_tf:
                ts = TransformStamped()
                ts.header.stamp = msg.header.stamp
                ts.header.frame_id = cam_frame
                ts.child_frame_id = f'ar_marker_{mid}'
                ts.transform.translation.x = float(t_cam[0])
                ts.transform.translation.y = float(t_cam[1])
                ts.transform.translation.z = float(t_cam[2])
                ts.transform.rotation.x = float(q_cam[0])
                ts.transform.rotation.y = float(q_cam[1])
                ts.transform.rotation.z = float(q_cam[2])
                ts.transform.rotation.w = float(q_cam[3])
                self.tf_broadcaster.sendTransform(ts)

            if mid == self.base_tag_id or not (self.min_cup_id <= mid <= self.max_cup_id):
                continue

            pt_cam = PointStamped()
            pt_cam.header = msg.header
            pt_cam.header.frame_id = cam_frame
            pt_cam.point = Point(x=float(t_cam[0]), y=float(t_cam[1]), z=float(t_cam[2]))

            pt_base = do_transform_point(pt_cam, tf_to_base)
            # Top tag sits on cup rim; cup center is ~0.5 * cup_height lower
            cups.append((
                mid,
                float(pt_base.point.x),
                float(pt_base.point.y),
                float(pt_base.point.z - 0.5 * self.cup_height),
            ))

        if not cups:
            return

        cups.sort(key=lambda item: item[0])

        pose_array = PoseArray()
        pose_array.header.stamp = msg.header.stamp
        pose_array.header.frame_id = self.target_frame
        ids_msg = Int32MultiArray()
        markers = MarkerArray()

        for idx, (mid, cx, cy, cz) in enumerate(cups):
            pose = Pose()
            pose.position.x = cx
            pose.position.y = cy
            pose.position.z = cz
            pose.orientation.w = 1.0
            pose_array.poses.append(pose)
            ids_msg.data.append(mid)

            marker = Marker()
            marker.header = pose_array.header
            marker.ns = 'cup_stacker_cups'
            marker.id = idx
            marker.type = Marker.CYLINDER
            marker.action = Marker.ADD
            marker.pose.position.x = cx
            marker.pose.position.y = cy
            marker.pose.position.z = cz
            marker.pose.orientation.w = 1.0
            marker.scale.x = 2.0 * self.cup_top_radius
            marker.scale.y = 2.0 * self.cup_top_radius
            marker.scale.z = self.cup_height
            marker.color.r = 0.10
            marker.color.g = 0.75
            marker.color.b = 0.95
            marker.color.a = 0.75
            markers.markers.append(marker)

        self.cups_pub.publish(pose_array)
        self.ids_pub.publish(ids_msg)
        self.markers_pub.publish(markers)

        _, fx, fy, fz = cups[0]
        next_msg = PointStamped()
        next_msg.header = pose_array.header
        next_msg.point = Point(x=fx, y=fy, z=fz)
        self.next_cup_pub.publish(next_msg)


def main(args=None):
    rclpy.init(args=args)
    node = ArucoDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()