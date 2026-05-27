#!/usr/bin/env python3
"""
depth_frame_republisher.py

depth 이미지와 camera_info 의 header 를 다시 찍어서 publish:
  - frame_id : 'camera_link'  →  'camera_optical_link'
  - stamp    : 캡처 시각      →  현재 시각 (재발행 시점)

nvblox 는 ROS optical frame (z=전방, x=오른쪽, y=아래) 을 기대하는데
Gazebo camera frame (x=전방, y=왼쪽, z=위) 과 다르기 때문에 별도
optical frame 을 만들어서 nvblox 에 넘겨줌.

TF:
  camera_link → camera_optical_link
  roll=-π/2, yaw=-π/2  (Gazebo → ROS optical 표준 변환)

★ stamp 갱신 이유:
  Gazebo → relay → republisher 체인이 길어 sim_time 기준 ~수백 ms
  pipeline lag 가 발생함. nvblox 가 depth header.stamp 시점의 TF 를
  lookup 할 때 그 시점 transform 은 이미 buffer 에서 폐기되어
  "Lookup would require extrapolation into the past" 에러로 모든
  프레임이 drop 됨. 여기서 stamp 를 현재 시각으로 다시 찍으면 항상
  buffer 안의 유효 시간이 되어 lookup 통과.

  ⚠ 정적 매핑 / 저속 비행에선 무해. 빠르게 움직이는 드론이거나
     동적 장애물 회피가 필요하면 진짜 캡처 시각이 중요해서 이 hack
     에 따른 위치 오차 (속도 × lag) 가 누적될 수 있음. 이런 경우엔
     pipeline 자체의 lag 를 줄이거나 nvblox 의 input queue 길이를
     늘리는 게 더 정공법.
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
            '   frame_id : camera_link → camera_optical_link\n'
            '   stamp    : original    → now (sim_time, lag 보정)'
        )

    def image_callback(self, msg: Image):
        new_msg = copy.copy(msg)
        new_msg.header = copy.copy(msg.header)
        new_msg.header.frame_id = 'camera_optical_link'
        # ★ stamp 를 현재 시각으로 다시 찍어 nvblox lookup 실패 방지
        new_msg.header.stamp = self.get_clock().now().to_msg()
        self.image_pub.publish(new_msg)

    def info_callback(self, msg: CameraInfo):
        new_msg = copy.copy(msg)
        new_msg.header = copy.copy(msg.header)
        new_msg.header.frame_id = 'camera_optical_link'
        # ★ stamp 를 현재 시각으로 다시 찍어 nvblox lookup 실패 방지
        new_msg.header.stamp = self.get_clock().now().to_msg()
        self.info_pub.publish(new_msg)


def main(args=None):
    rclpy.init(args=args)
    node = DepthFrameRepublisher()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == '__main__':
    main()