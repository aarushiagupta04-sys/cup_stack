import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('cup_stack')
    params_file = os.path.join(pkg_share, 'config', 'stacker_params.yaml')

    return LaunchDescription([
        Node(
            package='cup_stack',
            executable='tf_publisher',
            name='tf_publisher',
            parameters=[params_file],
            output='screen',
        ),
        Node(
            package='cup_stack',
            executable='aruco_detector',
            name='aruco_detector',
            parameters=[params_file],
            output='screen',
        ),
        Node(
            package='cup_stack',
            executable='stacker_node',
            name='stacker_node',
            parameters=[params_file],
            output='screen',
        ),
    ])