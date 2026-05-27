#!/usr/bin/env python3
"""
apf_planner.py  (v6)

수정사항:
  1. rollout_trajectory: 매 스텝 APF 재계산 (핵심 버그 수정)
  2. momentum_alpha: 0.7 → 0.2 (관성 감소, 빠른 장애물 반응)
  3. d_stop 처리: z만 → ESDF gradient 방향으로 수평 후퇴
  4. IDLE → YAW_ALIGN 자동 전환 (첫 odom 수신 시)
"""

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped
from nvblox_msgs.srv import EsdfAndGradients
from interactive_markers.interactive_marker_server import InteractiveMarkerServer
from visualization_msgs.msg import (
    InteractiveMarker, InteractiveMarkerControl,
    InteractiveMarkerFeedback, Marker
)
import numpy as np
import math
from rclpy.qos import QoSProfile, ReliabilityPolicy

IDLE      = 'IDLE'
YAW_ALIGN = 'YAW_ALIGN'
MOVE      = 'MOVE'
ARRIVED   = 'ARRIVED'


class ApfPlanner(Node):
    def __init__(self):
        super().__init__('apf_planner')

        # ── 파라미터 ──────────────────────────────────────────────────
        self.declare_parameter('goal_x',          5.0)
        self.declare_parameter('goal_y',          5.0)
        self.declare_parameter('goal_z',          2.0)
        self.declare_parameter('k_att',           1.0)
        self.declare_parameter('k_rep',           8.0)
        self.declare_parameter('d_safe',          2.0)
        self.declare_parameter('d_stop',          1.0)
        self.declare_parameter('flight_height',   2.0)
        self.declare_parameter('max_speed',       0.5)
        self.declare_parameter('momentum_alpha',  0.2)   # FIX: 0.7 → 0.2
        self.declare_parameter('publish_rate',   10.0)
        self.declare_parameter('n_horizon',        20)
        self.declare_parameter('dt',              0.1)
        self.declare_parameter('esdf_margin',     3.0)
        self.declare_parameter('goal_tol',        0.4)
        self.declare_parameter('yaw_tol',         0.15)
        self.declare_parameter('yaw_align_time',  3.0)
        self.declare_parameter('yaw_lock_dist',   1.5)

        self.goal = np.array([
            self.get_parameter('goal_x').value,
            self.get_parameter('goal_y').value,
            self.get_parameter('goal_z').value,
        ])
        self.k_att          = self.get_parameter('k_att').value
        self.k_rep          = self.get_parameter('k_rep').value
        self.d_safe         = self.get_parameter('d_safe').value
        self.d_stop         = self.get_parameter('d_stop').value
        self.height         = self.get_parameter('flight_height').value
        self.max_spd        = self.get_parameter('max_speed').value
        self.alpha          = self.get_parameter('momentum_alpha').value
        self.N              = self.get_parameter('n_horizon').value
        self.dt             = self.get_parameter('dt').value
        self.esdf_margin    = self.get_parameter('esdf_margin').value
        self.goal_tol       = self.get_parameter('goal_tol').value
        self.yaw_tol        = self.get_parameter('yaw_tol').value
        self.yaw_align_time = self.get_parameter('yaw_align_time').value
        self.yaw_lock_dist  = self.get_parameter('yaw_lock_dist').value

        # ── 상태 ──────────────────────────────────────────────────────
        self.state           = IDLE
        self.pos             = None
        self.yaw             = 0.0
        self.v_prev          = np.zeros(3)
        self.has_odom        = False
        self.yaw_align_start = None
        self.last_move_dir   = np.zeros(2)
        self._pending_start  = True   # FIX: 첫 odom 수신 시 자동 시작 플래그

        # ESDF 캐시
        self.esdf_origin   = None
        self.esdf_voxel_sz = None
        self.esdf_data     = None
        self.esdf_dims     = None
        self.esdf_n_ch     = 1

        # ── ROS ───────────────────────────────────────────────────────
        self.odom_sub = self.create_subscription(
            Odometry, '/bridge/odom', self.odom_callback, 10)

        self.esdf_client = self.create_client(
            EsdfAndGradients, '/nvblox_node/get_esdf_and_gradient')

        self.path_pub = self.create_publisher(Path, '/local_planner/planned_path', 10)

        self.marker_server = InteractiveMarkerServer(self, 'goal_marker')
        self._setup_interactive_marker()

        rate = self.get_parameter('publish_rate').value
        self.timer      = self.create_timer(1.0 / rate, self.plan_and_publish)
        self.esdf_timer = self.create_timer(0.5, self.request_esdf)

        self.get_logger().info(
            f'✅ APF Planner v6\n'
            f'   k_rep={self.k_rep}, d_safe={self.d_safe}, d_stop={self.d_stop}\n'
            f'   momentum_alpha={self.alpha}, max_speed={self.max_spd}\n'
            f'   yaw_tol={math.degrees(self.yaw_tol):.1f}°'
        )

    # ================================================================
    # Interactive Marker
    # ================================================================
    def _setup_interactive_marker(self):
        im = InteractiveMarker()
        im.header.frame_id    = 'map'
        im.name               = 'goal'
        im.description        = 'Drag to set goal'
        im.scale              = 1.0
        im.pose.position.x    = float(self.goal[0])
        im.pose.position.y    = float(self.goal[1])
        im.pose.position.z    = float(self.goal[2])
        im.pose.orientation.w = 1.0

        sphere = Marker()
        sphere.type    = Marker.SPHERE
        sphere.scale.x = sphere.scale.y = sphere.scale.z = 0.4
        sphere.color.g = 1.0
        sphere.color.a = 0.8

        vc = InteractiveMarkerControl()
        vc.always_visible   = True
        vc.interaction_mode = InteractiveMarkerControl.MOVE_3D
        vc.markers.append(sphere)
        im.controls.append(vc)

        for name, ox, oy, oz in [
            ('move_x', 1, 0, 0), ('move_y', 0, 0, 1), ('move_z', 0, 1, 0)]:
            c = InteractiveMarkerControl()
            c.name = name
            c.orientation.w = 1.0
            c.orientation.x = float(ox)
            c.orientation.y = float(oy)
            c.orientation.z = float(oz)
            c.interaction_mode = InteractiveMarkerControl.MOVE_AXIS
            im.controls.append(c)

        self.marker_server.insert(im, feedback_callback=self._marker_feedback)
        self.marker_server.applyChanges()

    def _marker_feedback(self, feedback):
        if feedback.event_type == InteractiveMarkerFeedback.POSE_UPDATE:
            ng = np.array([feedback.pose.position.x,
                           feedback.pose.position.y,
                           feedback.pose.position.z])
            if np.linalg.norm(ng - self.goal) > 0.05:
                self.goal   = ng
                self.v_prev = np.zeros(3)
                self._set_state(YAW_ALIGN)
                self.get_logger().info(
                    f'🎯 Goal: ({ng[0]:.2f},{ng[1]:.2f},{ng[2]:.2f})')
                self.plan_and_publish()
        self.marker_server.applyChanges()

    def _set_state(self, s):
        if self.state != s:
            self.get_logger().info(f'State: {self.state} → {s}')
            self.state = s
            if s == YAW_ALIGN:
                self.yaw_align_start = self.get_clock().now()

    # ================================================================
    # Callbacks
    # ================================================================
    def odom_callback(self, msg):
        self.pos = np.array([msg.pose.pose.position.x,
                             msg.pose.pose.position.y,
                             msg.pose.pose.position.z])
        q = msg.pose.pose.orientation
        self.yaw = math.atan2(
            2.0*(q.w*q.z + q.x*q.y),
            1.0 - 2.0*(q.y*q.y + q.z*q.z))
        self.has_odom = True

        # FIX: 첫 odom 수신 시 IDLE → YAW_ALIGN 자동 전환
        if self._pending_start and self.state == IDLE:
            self._pending_start = False
            self._set_state(YAW_ALIGN)
            self.get_logger().info(
                f'🚀 Auto-start: IDLE → YAW_ALIGN, '
                f'goal=({self.goal[0]:.2f},{self.goal[1]:.2f},{self.goal[2]:.2f})')

    # ================================================================
    # ESDF
    # ================================================================
    def request_esdf(self):
        if not self.has_odom or not self.esdf_client.service_is_ready():
            return
        req = EsdfAndGradients.Request()
        req.update_esdf    = True
        req.visualize_esdf = False
        req.use_aabb       = True
        req.frame_id       = 'map'
        m = self.esdf_margin
        req.aabb_min_m.x  = float(self.pos[0] - m)
        req.aabb_min_m.y  = float(self.pos[1] - m)
        req.aabb_min_m.z  = float(self.pos[2] - m)
        req.aabb_size_m.x = req.aabb_size_m.y = req.aabb_size_m.z = float(m * 2)
        self.esdf_client.call_async(req).add_done_callback(self._esdf_cb)

    def _esdf_cb(self, future):
        try:
            res = future.result()
            if not res.success:
                return
            vs   = res.voxel_size_m
            data = np.array(res.esdf_and_gradients.data, dtype=np.float32)

            if len(data) == 0 or vs <= 0:
                return

            layout = res.esdf_and_gradients.layout
            if len(layout.dim) >= 4:
                nx = layout.dim[0].size
                ny = layout.dim[1].size
                nz = layout.dim[2].size
                nc = layout.dim[3].size
            else:
                m  = self.esdf_margin
                nx = int(round(m * 2 / vs)) + 1
                ny = nx; nz = nx
                nc = max(1, len(data) // (nx * ny * nz))

            if nx * ny * nz * nc != len(data):
                nc = 1
                if nx * ny * nz != len(data):
                    return

            self.esdf_origin   = (res.origin_m.x, res.origin_m.y, res.origin_m.z)
            self.esdf_voxel_sz = vs
            self.esdf_dims     = (nx, ny, nz)
            self.esdf_n_ch     = nc
            self.esdf_data     = data.reshape(nx * ny * nz, nc)
        except Exception as e:
            self.get_logger().warn(f'ESDF error: {e}')

    def _get_d(self, ix, iy, iz):
        nx, ny, nz = self.esdf_dims
        if not (0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz):
            return 100.0
        v = float(self.esdf_data[ix * ny * nz + iy * nz + iz, 0])
        return 100.0 if (v > 90.0 or v < -900.0) else v

    def query_esdf(self, x, y, z):
        """(x,y,z) → (distance, grad_x, grad_y, grad_z)
        gradient = 장애물에서 멀어지는 방향 (양수 = 멀어짐)
        """
        if self.esdf_data is None:
            return 100.0, 0.0, 0.0, 0.0

        ox, oy, oz = self.esdf_origin
        vs         = self.esdf_voxel_sz
        nx, ny, nz = self.esdf_dims

        ix = int((x - ox) / vs)
        iy = int((y - oy) / vs)
        iz = int((z - oz) / vs)

        if not (0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz):
            return 100.0, 0.0, 0.0, 0.0

        d = self._get_d(ix, iy, iz)
        if d >= 90.0:
            return 100.0, 0.0, 0.0, 0.0

        if self.esdf_n_ch >= 4:
            idx = ix * ny * nz + iy * nz + iz
            gx = float(self.esdf_data[idx, 1])
            gy = float(self.esdf_data[idx, 2])
            gz = float(self.esdf_data[idx, 3])
        else:
            # 수치 미분 (중앙 차분)
            gx = (self._get_d(ix+1,iy,iz) - self._get_d(ix-1,iy,iz)) / (2.0*vs)
            gy = (self._get_d(ix,iy+1,iz) - self._get_d(ix,iy-1,iz)) / (2.0*vs)
            gz = (self._get_d(ix,iy,iz+1) - self._get_d(ix,iy,iz-1)) / (2.0*vs)

        return d, gx, gy, gz

    # ================================================================
    # APF
    # ================================================================
    def compute_apf_velocity(self, pos):
        diff   = self.goal - pos
        dist_g = np.linalg.norm(diff)

        if dist_g < self.goal_tol:
            return np.zeros(3)

        # 인력 (goal에 가까울수록 감속)
        att_spd = min(self.k_att * dist_g, self.max_spd)
        f_att   = att_spd * diff / (dist_g + 1e-6)

        # 척력
        f_rep = np.zeros(3)
        if self.esdf_data is not None:
            d, gx, gy, gz = self.query_esdf(pos[0], pos[1], pos[2])

            # FIX: d_stop 이내 → ESDF gradient 방향으로 수평 후퇴
            if d < self.d_stop:
                grad_norm = math.sqrt(gx**2 + gy**2 + gz**2 + 1e-6)
                escape_spd = self.max_spd * 1.5
                self.get_logger().warn(
                    f'⛔ Too close! d={d:.2f}m < d_stop={self.d_stop}m → ESCAPE',
                    throttle_duration_sec=0.5)
                return np.array([
                    escape_spd * gx / grad_norm,
                    escape_spd * gy / grad_norm,
                    1.5 * (self.height - pos[2])
                ])

            if 0.01 < d < self.d_safe:
                rep_mag   = self.k_rep * (1.0/d - 1.0/self.d_safe) / (d**2)
                grad_norm = math.sqrt(gx**2 + gy**2 + gz**2 + 1e-6)

                f_rep[0] = rep_mag * gx / grad_norm
                f_rep[1] = rep_mag * gy / grad_norm
                f_rep[2] = rep_mag * gz / grad_norm

                self.get_logger().info(
                    f'🚧 Obstacle d={d:.2f}m '
                    f'grad=({gx:.2f},{gy:.2f},{gz:.2f}) '
                    f'rep=({f_rep[0]:.2f},{f_rep[1]:.2f})',
                    throttle_duration_sec=0.3)

        f_total    = f_att + f_rep
        f_total[2] += 1.5 * (self.height - pos[2])

        spd_xy = math.sqrt(f_total[0]**2 + f_total[1]**2)
        if spd_xy > self.max_spd:
            f_total[0] *= self.max_spd / spd_xy
            f_total[1] *= self.max_spd / spd_xy
        f_total[2] = np.clip(f_total[2], -0.5, 0.5)

        # goal 근처 yaw 고정
        if dist_g < self.yaw_lock_dist and np.linalg.norm(self.last_move_dir) > 0.01:
            d_unit = self.last_move_dir / np.linalg.norm(self.last_move_dir)
            proj = np.dot(f_total[:2], d_unit)
            proj = max(proj, 0.0)
            f_total[0] = d_unit[0] * proj
            f_total[1] = d_unit[1] * proj
        else:
            if spd_xy > 0.05:
                self.last_move_dir = np.array([f_total[0], f_total[1]])

        return f_total

    def get_yaw_error(self):
        diff = self.goal[:2] - self.pos[:2]
        if np.linalg.norm(diff) < 0.1:
            return 0.0
        target = math.atan2(diff[1], diff[0])
        err = target - self.yaw
        while err >  math.pi: err -= 2*math.pi
        while err < -math.pi: err += 2*math.pi
        return err

    def rollout_trajectory(self, pos, v_apf):
        # FIX: 모멘텀은 현재 스텝에만 적용 (v_prev 업데이트)
        v_smooth = self.alpha * self.v_prev + (1.0 - self.alpha) * v_apf
        self.v_prev = v_smooth.copy()

        pts = []
        p   = pos.copy()
        for k in range(self.N + 1):
            pts.append(p.copy())
            dist = np.linalg.norm(self.goal - p)
            if dist < self.goal_tol:
                for _ in range(self.N - k):
                    pts.append(self.goal.copy())
                break
            # FIX: 매 스텝 APF 재계산 → 경로 상의 장애물 회피
            v_step = self.compute_apf_velocity(p)
            step   = v_step * self.dt
            if np.linalg.norm(step) > dist:
                p = self.goal.copy()
            else:
                p = p + step
        return pts

    # ================================================================
    # 메인 루프
    # ================================================================
    def plan_and_publish(self):
        if not self.has_odom:
            return

        if self.state == IDLE:
            self._pub_hover(); return

        if self.state == ARRIVED:
            self._pub_static(); return

        dist = np.linalg.norm(self.goal - self.pos)

        if self.state == YAW_ALIGN:
            yaw_err = self.get_yaw_error()
            elapsed = 0.0
            if self.yaw_align_start:
                elapsed = (self.get_clock().now() - self.yaw_align_start).nanoseconds / 1e9

            self.get_logger().info(
                f'[YAW_ALIGN] err={math.degrees(yaw_err):.1f}° elapsed={elapsed:.1f}s',
                throttle_duration_sec=0.5)

            if abs(yaw_err) < self.yaw_tol or elapsed > self.yaw_align_time:
                self._set_state(MOVE)
            else:
                self._pub_hover(); return

        if self.state == MOVE:
            if dist < self.goal_tol:
                self._set_state(ARRIVED)
                self._pub_static(); return

            v_apf = self.compute_apf_velocity(self.pos)
            self._pub_path(self.rollout_trajectory(self.pos, v_apf))

    def _pub_path(self, traj):
        path = Path()
        path.header.stamp    = self.get_clock().now().to_msg()
        path.header.frame_id = 'map'
        for pt in traj:
            ps = PoseStamped()
            ps.header          = path.header
            ps.pose.position.x = float(pt[0])
            ps.pose.position.y = float(pt[1])
            ps.pose.position.z = float(pt[2])
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)
        self.path_pub.publish(path)

    def _pub_hover(self):
        if self.pos is not None:
            self._pub_path([self.pos.copy()] * (self.N + 1))

    def _pub_static(self):
        self._pub_path([self.goal.copy()] * (self.N + 1))


def main(args=None):
    rclpy.init(args=args)
    rclpy.spin(ApfPlanner())
    rclpy.shutdown()


if __name__ == '__main__':
    main()
