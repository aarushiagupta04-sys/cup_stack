#!/usr/bin/env python3
"""Static TF broadcaster for camera mount frame in the standalone cup stacking package."""

import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from scipy.spatial.transform import Rotation
from tf2_ros import StaticTransformBroadcaster


class StaticCameraTFNode(Node):
    def __init__(self):
        super().__init__('tf_publisher')
        self.parent_frame = str(self.declare_parameter('parent_frame', 'wrist_3_link').value)
        self.child_frame = str(self.declare_parameter('child_frame', 'camera_color_optical_frame').value)

        tx = float(self.declare_parameter('tx', -0.025).value)
        ty = float(self.declare_parameter('ty', 0.130).value)
        tz = float(self.declare_parameter('tz', 0.000).value)
        rx = float(self.declare_parameter('rx', 0.0).value)
        ry = float(self.declare_parameter('ry', 0.0).value)
        rz = float(self.declare_parameter('rz', 0.0).value)

        quat = Rotation.from_euler('xyz', [rx, ry, rz]).as_quat()  # (x, y, z, w)

        self.tf_msg = TransformStamped()
        self.tf_msg.header.frame_id = self.parent_frame
        self.tf_msg.child_frame_id = self.child_frame
        self.tf_msg.transform.translation.x = tx
        self.tf_msg.transform.translation.y = ty
        self.tf_msg.transform.translation.z = tz
        self.tf_msg.transform.rotation.x = float(quat[0])
        self.tf_msg.transform.rotation.y = float(quat[1])
        self.tf_msg.transform.rotation.z = float(quat[2])
        self.tf_msg.transform.rotation.w = float(quat[3])

        self.broadcaster = StaticTransformBroadcaster(self)
        self.timer = self.create_timer(0.05, self._on_timer)
        self.get_logger().info(
            f'Publishing static TF {self.parent_frame} -> {self.child_frame} '
            f't=({tx:.4f}, {ty:.4f}, {tz:.4f})'
        )

    def _on_timer(self):
        self.tf_msg.header.stamp = self.get_clock().now().to_msg()
        self.broadcaster.sendTransform(self.tf_msg)


def main(args=None):
    rclpy.init(args=args)
    node = StaticCameraTFNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()