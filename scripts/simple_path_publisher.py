#!/usr/bin/env python3
"""
simple_path_publisher.py

직선 왕복 경로 퍼블리셔 (A → B → A)
- 드론 현재 위치를 A로 설정
- B = A + (10m, 0, 0) (x 방향으로 10m)
- 경로 중간에 장애물이 있어도 NMPC+ESDF가 회피
- /local_planner/planned_path 에 퍼블리시
"""

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Path, Odometry
from geometry_msgs.msg import PoseStamped
import math


class SimplePathPublisher(Node):
    def __init__(self):
        super().__init__('simple_path_publisher')

        # ── 파라미터 ──────────────────────────────────────────────────
        self.declare_parameter('waypoint_b_x',    10.0)  # B 지점 x 오프셋 (m)
        self.declare_parameter('waypoint_b_y',     0.0)  # B 지점 y 오프셋 (m)
        self.declare_parameter('flight_height',    2.0)  # 비행 고도 (m)
        self.declare_parameter('path_resolution',  0.5)  # 경로 포인트 간격 (m)
        self.declare_parameter('publish_rate',     1.0)  # 퍼블리시 주기 (Hz)

        self.bx_offset = self.get_parameter('waypoint_b_x').value
        self.by_offset = self.get_parameter('waypoint_b_y').value
        self.height    = self.get_parameter('flight_height').value
        self.res       = self.get_parameter('path_resolution').value
        rate_hz        = self.get_parameter('publish_rate').value

        # ── 상태 ──────────────────────────────────────────────────────
        self.start_x   = None  # A 지점 (첫 odom 수신 시 설정)
        self.start_y   = None
        self.path_msg  = None
        self.going_to_b = True  # True: A→B, False: B→A

        # ── Subscriber ────────────────────────────────────────────────
        self.odom_sub = self.create_subscription(
            Odometry, '/bridge/odom', self.odom_callback, 10)

        # ── Publisher ─────────────────────────────────────────────────
        self.path_pub = self.create_publisher(Path, '/local_planner/planned_path', 10)

        # ── 타이머 ────────────────────────────────────────────────────
        period = 1.0 / rate_hz
        self.timer = self.create_timer(period, self.publish_path)

        self.get_logger().info(
            f'✅ Simple Path Publisher started. '
            f'A→B offset: ({self.bx_offset}, {self.by_offset}), '
            f'height: {self.height}m'
        )

    def odom_callback(self, msg: Odometry):
        """첫 odom 수신 시 시작점(A) 설정"""
        if self.start_x is None:
            self.start_x = msg.pose.pose.position.x
            self.start_y = msg.pose.pose.position.y
            self.get_logger().info(
                f'📍 Start point A set: ({self.start_x:.2f}, {self.start_y:.2f}, {self.height:.2f})'
            )
            self.build_path()

    def build_path(self):
        """A → B → A 전체 경로 생성"""
        if self.start_x is None:
            return

        ax = self.start_x
        ay = self.start_y
        bx = self.start_x + self.bx_offset
        by = self.start_y + self.by_offset
        z  = self.height

        waypoints = []

        # A → B 구간
        dist = math.sqrt((bx - ax)**2 + (by - ay)**2)
        steps = max(2, int(dist / self.res))
        for i in range(steps + 1):
            t = i / steps
            waypoints.append((ax + t * (bx - ax), ay + t * (by - ay), z))

        # B → A 구간 (되돌아오기)
        for i in range(1, steps + 1):
            t = i / steps
            waypoints.append((bx + t * (ax - bx), by + t * (ay - by), z))

        # nav_msgs/Path 생성
        path = Path()
        path.header.frame_id = 'map'

        for (x, y, pz) in waypoints:
            ps = PoseStamped()
            ps.header.frame_id = 'map'
            ps.pose.position.x = x
            ps.pose.position.y = y
            ps.pose.position.z = pz
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)

        self.path_msg = path
        self.get_logger().info(
            f'🗺️  Path built: {len(waypoints)} points, '
            f'A({ax:.1f},{ay:.1f}) → B({bx:.1f},{by:.1f}) → A'
        )

    def publish_path(self):
        if self.path_msg is None:
            self.get_logger().warn_throttle(
                self.get_clock(), 3000, 'Waiting for first odometry...')
            return

        self.path_msg.header.stamp = self.get_clock().now().to_msg()
        self.path_pub.publish(self.path_msg)


def main(args=None):
    rclpy.init(args=args)
    node = SimplePathPublisher()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == '__main__':
    main()
