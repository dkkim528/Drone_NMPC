#!/usr/bin/env python3
"""
depth_frame_republisher.py

depth 이미지와 camera_info의 frame_id를 
camera_link → camera_optical_link 로 변환하여 재퍼블리시

nvblox는 ROS optical frame (z=전방, x=오른쪽, y=아래)을 기대하는데
Gazebo camera frame (x=전방, y=왼쪽, z=위)과 다르기 때문에
별도 optical frame을 만들어서 nvblox에 넘겨줌

TF:
  camera_link → camera_optical_link
  roll=-π/2, yaw=-π/2 (Gazebo→ROS optical 표준 변환)
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
import copy


class DepthFrameRepublisher(Node):
    def __init__(self):
        super().__init__('depth_frame_republisher')

        # depth 이미지 구독 및 재퍼블리시
        self.image_sub = self.create_subscription(
            Image,
            '/depth_camera/image',
            self.image_callback,
            10
        )
        self.image_pub = self.create_publisher(
            Image,
            '/depth_camera/image_optical',
            10
        )

        # camera_info 구독 및 재퍼블리시
        self.info_sub = self.create_subscription(
            CameraInfo,
            '/depth_camera/camera_info',
            self.info_callback,
            10
        )
        self.info_pub = self.create_publisher(
            CameraInfo,
            '/depth_camera/camera_info_optical',
            10
        )

        self.get_logger().info(
            '✅ DepthFrameRepublisher started.\n'
            '   /depth_camera/image        → /depth_camera/image_optical\n'
            '   /depth_camera/camera_info  → /depth_camera/camera_info_optical\n'
            '   frame_id: camera_link → camera_optical_link'
        )

    def image_callback(self, msg: Image):
        new_msg = copy.copy(msg)
        new_msg.header = copy.copy(msg.header)
        new_msg.header.frame_id = 'camera_optical_link'
        self.image_pub.publish(new_msg)

    def info_callback(self, msg: CameraInfo):
        new_msg = copy.copy(msg)
        new_msg.header = copy.copy(msg.header)
        new_msg.header.frame_id = 'camera_optical_link'
        self.info_pub.publish(new_msg)


def main(args=None):
    rclpy.init(args=args)
    node = DepthFrameRepublisher()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == '__main__':
    main()
