from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'cup_stack'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ur7e_team',
    maintainer_email='student@berkeley.edu',
    description='Standalone UR7e ArUco cup detection and pyramid stacking ROS 2 package.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'tf_publisher = cup_stack.tf_publisher:main',
            'aruco_detector = cup_stack.aruco_detector:main',
            'stacker_node = cup_stack.stacker_node:main',
        ],
    },
)