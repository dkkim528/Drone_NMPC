#!/usr/bin/env python3
"""
rrt_star_global_planner.py

  ★ 패치 (인터페이스 통합) :
   - 자동 replan 비활성화: MOUSE_UP 시 marker 위치만 저장, replan 안 함
   - /cmd/set_goal_trigger (Empty) 구독: 수신 시 현재 marker 위치를 goal 로
     확정하고 replan 트리거
   - /cmd/takeoff_path (nav_msgs/Path) 구독: px4_bridge 가 takeoff/land path
     를 발행하면 그걸 그대로 받아서 self.path_msg 로 등록 → tick() 이
     republish → NMPC 가 추종.

  사전 매핑된 global point cloud(.ply)를 로드한 뒤, 현재 드론 위치로부터
  goal 까지 3D RRT* 로 경로를 탐색하여 /global_planner/path 로 발행한다.
"""
import os
import math
import time
import threading
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, HistoryPolicy, ReliabilityPolicy

from nav_msgs.msg import Path, Odometry
from geometry_msgs.msg import PoseStamped, Point, Quaternion, Vector3
from sensor_msgs.msg import PointCloud2
import sensor_msgs_py.point_cloud2 as pc2
from std_msgs.msg import Header, ColorRGBA, Empty
from ament_index_python.packages import get_package_share_directory

from visualization_msgs.msg import (
    InteractiveMarker,
    InteractiveMarkerControl,
    InteractiveMarkerFeedback,
    Marker,
)
from interactive_markers.interactive_marker_server import InteractiveMarkerServer


# ──────────────────────────────────────────────────────────────────────
# .ply 로딩 (open3d 우선, plyfile fallback)
# ──────────────────────────────────────────────────────────────────────
def load_ply_xyz(path: str) -> np.ndarray:
    try:
        import open3d as o3d
        pcd = o3d.io.read_point_cloud(path)
        pts = np.asarray(pcd.points, dtype=np.float32)
        if pts.size > 0:
            return pts
    except Exception:
        pass
    try:
        from plyfile import PlyData
        ply = PlyData.read(path)
        v = ply['vertex']
        return np.column_stack([v['x'], v['y'], v['z']]).astype(np.float32)
    except Exception:
        pass
    raise RuntimeError(
        f"Failed to load PLY {path}. Install open3d or plyfile.")


# ──────────────────────────────────────────────────────────────────────
# RRT* 3D 클래스 (기존 그대로)
# ──────────────────────────────────────────────────────────────────────
class RRTStar3D:
    def __init__(self, start, goal, kdtree, bounds,
                 step_size=0.6, max_iter=3000,
                 goal_threshold=0.5, search_radius=1.5, safety_dist=0.6,
                 kdtree2=None):
        self.start = np.asarray(start, dtype=float)
        self.goal  = np.asarray(goal,  dtype=float)
        self.kdt   = kdtree    # 사전 .ply 맵
        self.kdt2  = kdtree2   # 발견 장애물(융합맵)
        self.bounds = bounds
        self.step_size = step_size
        self.max_iter = max_iter
        self.goal_threshold = goal_threshold
        self.search_radius = search_radius
        self.safety_dist = safety_dist
        self.nodes  = [self.start.copy()]
        self.parent = [-1]
        self.cost   = [0.0]
        # 벡터화 nearest/near 용 사전할당 노드 배열 (파이썬 선형스캔 제거)
        self._cap  = int(max_iter) + 8
        self._narr = np.empty((self._cap, 3), dtype=float)
        self._narr[0] = self.start
        self._n = 1

    def _add_node(self, p, parent_idx, cost):
        idx = len(self.nodes)
        self.nodes.append(p)
        self.parent.append(parent_idx)
        self.cost.append(cost)
        if self._n >= self._cap:
            self._narr = np.vstack([self._narr, np.empty((self._cap, 3))])
            self._cap *= 2
        self._narr[self._n] = p
        self._n += 1
        return idx

    def _is_collision_free(self, p):
        for kdt in (self.kdt, self.kdt2):
            if kdt is None:
                continue
            d, _ = kdt.query(p, k=1)
            if d <= self.safety_dist:
                return False
        return True

    def _is_segment_free(self, p1, p2, n_check=10):
        for i in range(n_check + 1):
            p = p1 + (p2 - p1) * (i / n_check)
            if not self._is_collision_free(p):
                return False
        return True

    def _sample(self):
        if np.random.rand() < 0.1:
            return self.goal.copy()
        x = np.random.uniform(self.bounds[0][0], self.bounds[0][1])
        y = np.random.uniform(self.bounds[1][0], self.bounds[1][1])
        z = np.random.uniform(self.bounds[2][0], self.bounds[2][1])
        return np.array([x, y, z])

    def _nearest_node_idx(self, p):
        d2 = np.einsum('ij,ij->i', self._narr[:self._n] - p,
                       self._narr[:self._n] - p)
        return int(np.argmin(d2))

    def _steer(self, p_from, p_to):
        d = p_to - p_from
        n = np.linalg.norm(d)
        if n <= self.step_size:
            return p_to.copy()
        return p_from + d / n * self.step_size

    def _near_indices(self, p):
        diff = self._narr[:self._n] - p
        d2 = np.einsum('ij,ij->i', diff, diff)
        return np.where(d2 <= self.search_radius * self.search_radius)[0].tolist()

    def plan(self):
        for _ in range(self.max_iter):
            p_rand = self._sample()
            i_near = self._nearest_node_idx(p_rand)
            p_new  = self._steer(self.nodes[i_near], p_rand)

            if not self._is_collision_free(p_new):
                continue
            if not self._is_segment_free(self.nodes[i_near], p_new):
                continue

            near_idx = self._near_indices(p_new)
            best_parent = i_near
            best_cost = self.cost[i_near] + np.linalg.norm(self.nodes[i_near] - p_new)
            for i in near_idx:
                c = self.cost[i] + np.linalg.norm(self.nodes[i] - p_new)
                if c < best_cost and self._is_segment_free(self.nodes[i], p_new):
                    best_parent = i
                    best_cost = c

            new_idx = self._add_node(p_new, best_parent, best_cost)

            for i in near_idx:
                if i == best_parent:
                    continue
                c = self.cost[new_idx] + np.linalg.norm(p_new - self.nodes[i])
                if c < self.cost[i] and self._is_segment_free(p_new, self.nodes[i]):
                    self.parent[i] = new_idx
                    self.cost[i] = c

            if np.linalg.norm(p_new - self.goal) < self.goal_threshold:
                if self._is_segment_free(p_new, self.goal):
                    self._add_node(self.goal.copy(), new_idx,
                                   self.cost[new_idx] + np.linalg.norm(p_new - self.goal))
                    return self._shortcut(self._extract())
        return None

    # 경로 단축: line-of-sight 로 중간 waypoint 를 건너뛰어 우회 제거
    def _shortcut(self, path):
        if len(path) < 3:
            return path
        out = [path[0]]
        i = 0
        n = len(path)
        while i < n - 1:
            j = n - 1
            while j > i + 1 and not self._is_segment_free(path[i], path[j]):
                j -= 1
            out.append(path[j])
            i = j
        return out

    def _extract(self):
        path = []
        i = len(self.nodes) - 1
        while i != -1:
            path.append(self.nodes[i])
            i = self.parent[i]
        return list(reversed(path))


def interpolate_path(path, step):
    if len(path) < 2:
        return path
    out = [path[0]]
    for i in range(1, len(path)):
        seg = path[i] - path[i-1]
        n = np.linalg.norm(seg)
        if n < step:
            out.append(path[i])
            continue
        n_steps = int(np.ceil(n / step))
        for k in range(1, n_steps + 1):
            out.append(path[i-1] + seg * (k / n_steps))
    return out


# ──────────────────────────────────────────────────────────────────────
# Interactive marker maker (기존 그대로)
# ──────────────────────────────────────────────────────────────────────
def make_goal_interactive_marker(position: np.ndarray, frame_id: str = 'map') -> InteractiveMarker:
    im = InteractiveMarker()
    im.header.frame_id = frame_id
    im.name = 'goal'
    im.description = 'Goal'
    im.pose.position.x = float(position[0])
    im.pose.position.y = float(position[1])
    im.pose.position.z = float(position[2])
    im.pose.orientation.w = 1.0
    im.scale = 1.0

    visual_ctrl = InteractiveMarkerControl()
    visual_ctrl.always_visible = True
    visual_ctrl.interaction_mode = InteractiveMarkerControl.NONE
    sphere = Marker()
    sphere.type = Marker.SPHERE
    sphere.scale.x = sphere.scale.y = sphere.scale.z = 0.4
    sphere.color.r = 0.0; sphere.color.g = 1.0; sphere.color.b = 0.0; sphere.color.a = 0.8
    visual_ctrl.markers.append(sphere)
    arrow_z = Marker()
    arrow_z.type = Marker.ARROW
    arrow_z.scale.x = 0.05; arrow_z.scale.y = 0.05; arrow_z.scale.z = 0.4
    arrow_z.points.append(Point(x=0.0, y=0.0, z=0.0))
    arrow_z.points.append(Point(x=0.0, y=0.0, z=0.5))
    arrow_z.color.r = 0.0; arrow_z.color.g = 0.0; arrow_z.color.b = 1.0; arrow_z.color.a = 0.7
    visual_ctrl.markers.append(arrow_z)
    im.controls.append(visual_ctrl)

    ctrl_x = InteractiveMarkerControl()
    ctrl_x.name = 'move_x'
    ctrl_x.orientation.w = 1.0; ctrl_x.orientation.x = 1.0
    ctrl_x.interaction_mode = InteractiveMarkerControl.MOVE_AXIS
    im.controls.append(ctrl_x)

    ctrl_y = InteractiveMarkerControl()
    ctrl_y.name = 'move_y'
    ctrl_y.orientation.w = 1.0; ctrl_y.orientation.z = 1.0
    ctrl_y.interaction_mode = InteractiveMarkerControl.MOVE_AXIS
    im.controls.append(ctrl_y)

    ctrl_z = InteractiveMarkerControl()
    ctrl_z.name = 'move_z'
    ctrl_z.orientation.w = 1.0; ctrl_z.orientation.y = 1.0
    ctrl_z.interaction_mode = InteractiveMarkerControl.MOVE_AXIS
    im.controls.append(ctrl_z)

    ctrl_xy = InteractiveMarkerControl()
    ctrl_xy.name = 'move_xy'
    ctrl_xy.orientation.w = 1.0; ctrl_xy.orientation.y = 1.0
    ctrl_xy.interaction_mode = InteractiveMarkerControl.MOVE_PLANE
    im.controls.append(ctrl_xy)

    return im


class RRTStarPlannerNode(Node):
    def __init__(self):
        super().__init__('rrt_star_global_planner')

        # ── Parameters (기존 그대로) ─────────────────────────────────
        self.declare_parameter('map_pkg',          'drone_nmpc')
        self.declare_parameter('map_file',         'global_map.ply')
        self.declare_parameter('goal_x',           5.0)
        self.declare_parameter('goal_y',           5.0)
        self.declare_parameter('goal_z',           2.0)
        self.declare_parameter('safety_dist',      0.8)
        self.declare_parameter('step_size',        0.6)
        self.declare_parameter('max_iter',         3000)
        self.declare_parameter('search_radius',    1.5)
        self.declare_parameter('goal_threshold',   0.5)
        self.declare_parameter('interp_step',      0.15)
        self.declare_parameter('z_min',            0.3)
        self.declare_parameter('z_max',            5.0)
        self.declare_parameter('xy_margin',        2.0)
        self.declare_parameter('republish_period', 1.0)
        self.declare_parameter('publish_map',      True)
        self.declare_parameter('replan_dist_threshold', 0.1)
        self.declare_parameter('floor_z_threshold', 0.15)
        # ★ mapless 모드: 사전 .ply 맵 미사용 — 융합맵만으로 계획
        self.declare_parameter('use_prior_map', True)
        # mapless 일 때 start/goal 주변 계획영역 여유(m)
        self.declare_parameter('mapless_bounds_margin', 5.0)

        self.map_pkg          = self.get_parameter('map_pkg').value
        self.map_file         = self.get_parameter('map_file').value
        self.goal             = np.array([
            float(self.get_parameter('goal_x').value),
            float(self.get_parameter('goal_y').value),
            float(self.get_parameter('goal_z').value),
        ])
        self.safety_dist      = float(self.get_parameter('safety_dist').value)
        self.step_size        = float(self.get_parameter('step_size').value)
        self.max_iter         = int(self.get_parameter('max_iter').value)
        self.search_radius    = float(self.get_parameter('search_radius').value)
        self.goal_threshold   = float(self.get_parameter('goal_threshold').value)
        self.interp_step      = float(self.get_parameter('interp_step').value)
        self.z_min            = float(self.get_parameter('z_min').value)
        self.z_max            = float(self.get_parameter('z_max').value)
        self.xy_margin        = float(self.get_parameter('xy_margin').value)
        self.republish_period = float(self.get_parameter('republish_period').value)
        self.publish_map      = bool(self.get_parameter('publish_map').value)
        self.replan_dist_thr  = float(self.get_parameter('replan_dist_threshold').value)
        self.floor_z_threshold = float(self.get_parameter('floor_z_threshold').value)
        self.use_prior_map    = bool(self.get_parameter('use_prior_map').value)
        self.mapless_bounds_margin = float(self.get_parameter('mapless_bounds_margin').value)

        # ── 글로벌 맵 로드 (prior map 사용 시에만) ───────────────────────
        if self.use_prior_map:
            share = get_package_share_directory(self.map_pkg)
            ply_path = os.path.join(share, 'maps', self.map_file)
            if not os.path.exists(ply_path):
                self.get_logger().error(f"Map file not found: {ply_path}")
                raise FileNotFoundError(ply_path)

            self.get_logger().info(f"Loading global map: {ply_path}")
            raw_points = load_ply_xyz(ply_path)
            self.get_logger().info(f"Loaded {len(raw_points)} points (raw)")

            if self.floor_z_threshold > -1e6:
                floor_mask = raw_points[:, 2] >= self.floor_z_threshold
                self.points = raw_points[floor_mask]
                n_removed = int(len(raw_points) - len(self.points))
                self.get_logger().info(
                    f"Floor filter: removed {n_removed} points with z < "
                    f"{self.floor_z_threshold:.2f}m. Remaining: {len(self.points)}")
            else:
                self.points = raw_points

            if len(self.points) == 0:
                self.get_logger().warn(
                    "No obstacle points after floor filtering — collision check disabled.")

            from scipy.spatial import cKDTree
            self.kdt = cKDTree(self.points) if len(self.points) > 0 else None

            # ── 플래닝 영역 ───────────────────────────────────────────────
            if len(self.points) > 0:
                mn = self.points.min(axis=0)
                mx = self.points.max(axis=0)
                self.bounds = [
                    (float(mn[0] - self.xy_margin), float(mx[0] + self.xy_margin)),
                    (float(mn[1] - self.xy_margin), float(mx[1] + self.xy_margin)),
                    (float(max(self.z_min, mn[2])), float(min(self.z_max, mx[2] + 1.0))),
                ]
            else:
                self.bounds = [(-20.0, 20.0), (-20.0, 20.0), (self.z_min, self.z_max)]
            self.get_logger().info(f"Planning bounds: {self.bounds}")
        else:
            # ── mapless: 사전 .ply 미로드 — 융합맵만으로 계획 ───────────────
            self.points = np.empty((0, 3), dtype=np.float32)
            self.kdt = None
            self.publish_map = False   # 발행할 사전맵 없음
            # marker 검증용 넓은 기본 bounds. 실제 계획 bounds 는 _run_planning 에서
            # 매 계획마다 start/goal 주변으로 동적 계산(샘플링 집중 → 속도).
            self.bounds = [(-50.0, 50.0), (-50.0, 50.0),
                           (self.z_min, self.z_max)]
            self.get_logger().warn(
                "[mapless] use_prior_map=false: NOT loading .ply prior. "
                "Planning on fused map only; bounds computed per-plan "
                "around start/goal.")

        # ── 상태 ─────────────────────────────────────────────────────
        self.start    = None
        self.path_msg = None
        self._planning_lock = threading.Lock()
        self._last_committed_goal = self.goal.copy()
        # ★ marker 의 현재 (드래그 중) 위치. POSE_UPDATE 가 갱신.
        self._marker_pos = self.goal.copy()
        # ★ 첫 자동 replan 비활성화 — GUI 에서 trigger 받기 전엔 path 없음
        self._goal_committed = False

        # ── 발견 장애물(융합맵) KDTree — fused_map_node 가 발행 ──────────
        self.fused_kdt = None

        # ── Pub / Sub ─────────────────────────────────────────────────
        self.create_subscription(Odometry, '/bridge/odom', self.odom_cb, 10)
        self.create_subscription(
            PointCloud2, '/fused_map/occupied_voxels', self.fused_cb, 5)

        latched = QoSProfile(
            depth=1,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.path_pub = self.create_publisher(Path, '/global_planner/path', latched)

        if self.publish_map:
            self.map_pub = self.create_publisher(
                PointCloud2, '/global_planner/map', latched)
            self._publish_map()

        # ── ★ GUI 명령 구독 ─────────────────────────────────────────
        self.create_subscription(
            Empty, '/cmd/set_goal_trigger',
            self._set_goal_trigger_cb, 10)

        # ── ★ 로컬 플래너 막힘 → 강제 replan 구독 ──────────────────────
        #   local_planner_node 가 A* 로 carrot 까지 길을 못 찾으면 발행.
        #   현재 확정 목표를 유지한 채 융합맵(발견 장애물) 포함해 재계획.
        self._last_force_replan = 0.0
        self._force_replan_cooldown = 2.0
        self.create_subscription(
            Empty, '/cmd/force_replan',
            self._force_replan_cb, 10)

        # px4_bridge 가 발행하는 takeoff/land path 받아서 그대로 republish
        self.create_subscription(
            Path, '/cmd/takeoff_path',
            self._takeoff_path_cb,
            QoSProfile(
                depth=1,
                history=HistoryPolicy.KEEP_LAST,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            ))

        # ── Interactive Marker 서버 ────────────────────────────────────
        self._im_server = InteractiveMarkerServer(self, 'goal_interactive_marker')
        self._setup_interactive_marker()

        self.timer = self.create_timer(self.republish_period, self.tick)
        self.get_logger().info(
            "RRT* ready. Use GUI 'Set Goal' to trigger replan after dragging marker.")

    # ── 발견 장애물(융합맵) 콜백 — 점유 복셀 → KDTree ────────────────
    def fused_cb(self, msg: PointCloud2):
        from scipy.spatial import cKDTree
        # 순수 파이썬 read_points(21만점@5Hz) 대신 np.frombuffer 벡터 파싱
        off = {f.name: f.offset for f in msg.fields}
        if not all(k in off for k in ('x', 'y', 'z')) or msg.width * msg.height == 0:
            self.fused_kdt = None
            return
        dt = np.dtype({'names': ['x', 'y', 'z'],
                       'formats': ['<f4', '<f4', '<f4'],
                       'offsets': [off['x'], off['y'], off['z']],
                       'itemsize': msg.point_step})
        a = np.frombuffer(msg.data, dtype=dt)
        arr = np.column_stack([a['x'], a['y'], a['z']]).astype(np.float64, copy=False)
        finite = np.isfinite(arr).all(axis=1)
        arr = arr[finite & (arr[:, 2] >= self.floor_z_threshold)]
        if arr.shape[0] == 0:
            self.fused_kdt = None
            return
        # 0.2m 복셀 다운샘플 — KDTree 크기·빌드 비용 축소(중복 셀 제거)
        keys = np.floor(arr / 0.2).astype(np.int64)
        _, uidx = np.unique(keys, axis=0, return_index=True)
        arr = arr[uidx]
        # cKDTree 는 불변 — 참조 교체는 GIL 하에서 원자적 (planning 스레드 안전)
        self.fused_kdt = cKDTree(arr)

    # ── 안전거리 / 경계 검사 (사전맵 + 발견 장애물) ────────────────────
    def _nearest_obstacle_dist(self, p) -> float:
        q = np.asarray(p, dtype=float)
        best = float('inf')
        for kdt in (self.kdt, self.fused_kdt):
            if kdt is None:
                continue
            d, _ = kdt.query(q, k=1)
            best = min(best, float(d))
        return best

    def _is_pose_safe(self, p) -> bool:
        return self._nearest_obstacle_dist(p) > self.safety_dist

    # ── 가장 가까운 장애물 점 좌표 (사전맵 + 발견 장애물) ────────────────
    def _nearest_obstacle_point(self, p):
        q = np.asarray(p, dtype=float)
        best_d = float('inf')
        best_pt = None
        for kdt in (self.kdt, self.fused_kdt):
            if kdt is None:
                continue
            d, idx = kdt.query(q, k=1)
            if float(d) < best_d:
                best_d = float(d)
                best_pt = np.asarray(kdt.data[idx], dtype=float)
        return best_pt

    # ── 점이 장애물 안전반경 안이면 도달 가능한 안전점으로 투영 (목표/시작 공용) ─
    #   가장 가까운 장애물 점 o 에서 멀어지는 방향(p - o)으로 safety_dist 바로
    #   바깥까지 빼낸 점을 반환.
    #   · 목표에 쓰면: 도달 불가 목표로 인한 무한 재계획 방지 + 경로 끝점이
    #     안전점이 되어 NMPC 가 거기서 "도착" 처리.
    #   · 시작에 쓰면: 드론이 안전반경 안일 때 RRT* 가 start 에서 확장 못 해
    #     실패하는 문제 방지 (탈출점에서 계획).
    #   반환: (safe_point, was_projected)
    def _project_point_to_safe(self, p):
        p = np.asarray(p, dtype=float)
        if self._nearest_obstacle_dist(p) > self.safety_dist:
            return p, False
        o = self._nearest_obstacle_point(p)
        if o is None:
            return p, False
        v = p - o                      # 장애물에서 멀어지는 방향
        nv = float(np.linalg.norm(v))
        if nv < 1e-3:                  # 점이 장애물 셀과 거의 일치 → 임의 방향
            v = np.array([1.0, 0.0, 0.0]); nv = 1.0
        u = v / nv
        margin = self.safety_dist + 0.15
        for _ in range(8):   # 평면/곡면 장애물에서 바깥점이 또 가까우면 더 빼냄
            cand = o + u * margin
            cand[2] = float(np.clip(cand[2], self.z_min, self.z_max))
            if self._nearest_obstacle_dist(cand) > self.safety_dist:
                return cand, True
            margin += self.interp_step
        return p, False                # 투영 실패(드묾) → 원래 점

    def _is_in_bounds(self, p) -> bool:
        return (self.bounds[0][0] <= p[0] <= self.bounds[0][1] and
                self.bounds[1][0] <= p[1] <= self.bounds[1][1] and
                self.bounds[2][0] <= p[2] <= self.bounds[2][1])

    # ── mapless 계획영역: start/goal AABB + margin (샘플링 집중 → 속도) ──
    def _mapless_bounds(self, start, goal):
        lo = np.minimum(start, goal)
        hi = np.maximum(start, goal)
        m = self.mapless_bounds_margin
        return [
            (float(lo[0] - m), float(hi[0] + m)),
            (float(lo[1] - m), float(hi[1] + m)),
            (float(max(self.z_min, min(start[2], goal[2]) - 1.0)),
             float(min(self.z_max, max(start[2], goal[2]) + 1.0))),
        ]

    def _setup_interactive_marker(self):
        im = make_goal_interactive_marker(self.goal)
        self._im_server.insert(im, feedback_callback=self._im_feedback_cb)
        self._im_server.applyChanges()

    # ─────────────────────────────────────────────────────────────────
    #  ★ InteractiveMarker 콜백 — 자동 replan 안 함
    #    drag 중 (POSE_UPDATE) : marker 위치만 추적
    #    drag 끝 (MOUSE_UP)    : marker 위치 확정만, replan 안 함
    #    실제 replan 은 /cmd/set_goal_trigger 로만 트리거.
    # ─────────────────────────────────────────────────────────────────
    def _im_feedback_cb(self, feedback: InteractiveMarkerFeedback):
        new_pos = np.array([
            feedback.pose.position.x,
            feedback.pose.position.y,
            feedback.pose.position.z,
        ])

        # POSE_UPDATE 와 MOUSE_UP 둘 다 marker 위치만 갱신
        self._marker_pos = new_pos

        # MOUSE_UP 시 사전 검증만 표시 (실제 commit 은 GUI 에서)
        if feedback.event_type == InteractiveMarkerFeedback.MOUSE_UP:
            if not self._is_in_bounds(new_pos):
                self.get_logger().warn(
                    f"[IM] Marker placed OUT OF BOUNDS at "
                    f"({new_pos[0]:.2f},{new_pos[1]:.2f},{new_pos[2]:.2f})")
            elif self._nearest_obstacle_dist(new_pos) <= self.safety_dist:
                self.get_logger().warn(
                    f"[IM] Marker placed too close to obstacle "
                    f"({self._nearest_obstacle_dist(new_pos):.2f}m)")
            else:
                self.get_logger().info(
                    f"[IM] Marker at ({new_pos[0]:.2f},{new_pos[1]:.2f},{new_pos[2]:.2f}). "
                    f"Click 'Set Goal' in GUI to replan.")

    # ─────────────────────────────────────────────────────────────────
    #  ★ /cmd/set_goal_trigger 콜백 — GUI 에서 Set Goal 클릭 시
    # ─────────────────────────────────────────────────────────────────
    def _set_goal_trigger_cb(self, msg: Empty):
        candidate = self._marker_pos.copy()

        # 검증
        if not self._is_in_bounds(candidate):
            self.get_logger().warn(
                f"[CMD] Goal trigger rejected: marker OUT OF BOUNDS "
                f"({candidate[0]:.2f},{candidate[1]:.2f},{candidate[2]:.2f}). "
                f"Move marker first.")
            return

        # 목표가 장애물 안전반경 안이어도 거부하지 않음 — 계획 시 안전점으로
        # 투영해 거기까지 가서 "도착" 처리 (무한 재계획 방지).
        d_obs = self._nearest_obstacle_dist(candidate)
        if d_obs <= self.safety_dist:
            self.get_logger().warn(
                f"[CMD] Goal inside obstacle safety zone "
                f"({d_obs:.2f}m <= {self.safety_dist:.2f}m) — will approach to "
                f"safe distance and report arrival there.")

        # 확정
        self.goal = candidate
        self._last_committed_goal = candidate.copy()
        self._goal_committed = True

        # 경로 무효화 → tick 이 replan 시작
        self.path_msg = None

        self.get_logger().info(
            f"[CMD] Goal committed: ({candidate[0]:.2f},{candidate[1]:.2f},"
            f"{candidate[2]:.2f}) — replanning...")

    # ─────────────────────────────────────────────────────────────────
    #  ★ /cmd/force_replan 콜백 — 로컬 A* 가 막혔을 때
    #    확정 목표는 그대로 두고 path_msg 만 무효화 → tick 이 융합맵
    #    포함해 재계획. 쿨다운으로 thrash 방지.
    # ─────────────────────────────────────────────────────────────────
    def _force_replan_cb(self, msg: Empty):
        now = time.time()
        if now - self._last_force_replan < self._force_replan_cooldown:
            return
        if not self._goal_committed:
            return
        # 계획 중이면 무시(겹치기 방지)
        if self._planning_lock.locked():
            return
        self._last_force_replan = now
        self.path_msg = None  # tick 이 현재 목표로 재계획
        self.get_logger().warn(
            "[CMD] force_replan received (local blocked) — "
            "replanning toward current goal with discovered obstacles.")

    # ─────────────────────────────────────────────────────────────────
    #  ★ /cmd/takeoff_path 콜백 — px4_bridge 발행 takeoff/land path
    #    그대로 self.path_msg 로 등록 → tick 이 republish.
    # ─────────────────────────────────────────────────────────────────
    def _takeoff_path_cb(self, msg: Path):
        if len(msg.poses) < 2:
            self.get_logger().warn(
                f"[CMD] takeoff_path received but only {len(msg.poses)} pts — ignoring")
            return

        # 보간 (RRT* 출력과 같은 dense 형태로)
        pts = np.array([
            [p.pose.position.x, p.pose.position.y, p.pose.position.z]
            for p in msg.poses
        ])
        pts_dense = interpolate_path([p for p in pts], self.interp_step)

        path_msg = Path()
        path_msg.header.frame_id = 'map'
        path_msg.header.stamp = self.get_clock().now().to_msg()
        for p in pts_dense:
            ps = PoseStamped()
            ps.header = path_msg.header
            ps.pose.position.x = float(p[0])
            ps.pose.position.y = float(p[1])
            ps.pose.position.z = float(p[2])
            ps.pose.orientation.w = 1.0
            path_msg.poses.append(ps)

        self.path_msg = path_msg
        self.path_pub.publish(path_msg)
        self.get_logger().info(
            f"[CMD] Takeoff/land path registered: "
            f"start_z={pts[0][2]:.2f} → end_z={pts[-1][2]:.2f} "
            f"({len(pts_dense)} dense waypoints)")

    def _publish_map(self):
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = 'map'
        pts = self.points
        if len(pts) > 200_000:
            idx = np.random.choice(len(pts), 200_000, replace=False)
            pts = pts[idx]
        cloud = pc2.create_cloud_xyz32(header, pts.tolist())
        self.map_pub.publish(cloud)

    def odom_cb(self, msg: Odometry):
        self.start = np.array([
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            msg.pose.pose.position.z,
        ])

    # ─────────────────────────────────────────────────────────────────
    #  주기 동작 — _goal_committed 가 true 일 때만 replan
    # ─────────────────────────────────────────────────────────────────
    def tick(self):
        if self.path_msg is not None:
            self.path_msg.header.stamp = self.get_clock().now().to_msg()
            self.path_pub.publish(self.path_msg)
            return

        # ★ GUI Set Goal 받기 전엔 자동 replan 안 함
        if not self._goal_committed:
            self.get_logger().info(
                "Idle. Waiting for GUI 'Set Goal' or '/cmd/takeoff_path' ...",
                throttle_duration_sec=5.0)
            return

        if self.start is None:
            self.get_logger().info(
                "Waiting for /bridge/odom ...", throttle_duration_sec=2.0)
            return

        if not self._planning_lock.acquire(blocking=False):
            return

        t = threading.Thread(target=self._run_planning, daemon=True)
        t.start()

    def _run_planning(self):
        try:
            start_snap = self.start.copy()
            goal_snap  = self.goal.copy()

            d_start = self._nearest_obstacle_dist(start_snap)
            d_goal  = self._nearest_obstacle_dist(goal_snap)

            # ★ 시작점(드론)이 안전반경 안이면 탈출점에서 계획 시작.
            #   드론이 장애물에 너무 붙으면 RRT* 가 start 에서 확장 못 해
            #   실패하므로, 가장 가까운 장애물 반대쪽 안전점에서 계획하고
            #   실제 start 를 경로 앞에 붙여(아래) 먼저 빠져나오게 한다.
            escape = None
            if d_start <= self.safety_dist:
                esc, ok = self._project_point_to_safe(start_snap)
                if ok:
                    escape = esc
                    self.get_logger().warn(
                        f"START inside safety zone (clearance={d_start:.2f}m) — "
                        f"escaping to ({esc[0]:.2f},{esc[1]:.2f},{esc[2]:.2f}) first.")
                else:
                    self.get_logger().warn(
                        f"START ({start_snap[0]:.2f},{start_snap[1]:.2f},"
                        f"{start_snap[2]:.2f}) is INSIDE safety zone "
                        f"(clearance={d_start:.2f}m) and could not project an escape.")
            plan_start = escape if escape is not None else start_snap

            # ★ 목표가 장애물 안전반경 안이면 도달 가능한 안전점으로 투영.
            #   (도달 불가 목표로 인한 무한 재계획 방지 — 경로 끝점이 안전점이
            #    되어 NMPC 가 거기서 "도착" 처리)
            plan_goal, projected = self._project_point_to_safe(goal_snap)
            if projected:
                self.get_logger().warn(
                    f"GOAL ({goal_snap[0]:.2f},{goal_snap[1]:.2f},{goal_snap[2]:.2f}) "
                    f"is inside obstacle safety zone (clearance={d_goal:.2f}m). "
                    f"Planning to nearest safe point "
                    f"({plan_goal[0]:.2f},{plan_goal[1]:.2f},{plan_goal[2]:.2f}) "
                    f"and reporting arrival there.")

            self.get_logger().info(
                f"Planning RRT*: "
                f"start=({plan_start[0]:.2f},{plan_start[1]:.2f},{plan_start[2]:.2f}) "
                f"-> goal=({plan_goal[0]:.2f},{plan_goal[1]:.2f},{plan_goal[2]:.2f})")
            # mapless 면 start/goal 주변으로 계획영역을 좁혀 샘플링 집중
            bounds = self.bounds if self.use_prior_map \
                else self._mapless_bounds(plan_start, plan_goal)

            t0 = time.time()
            rrt = RRTStar3D(
                start=plan_start, goal=plan_goal,
                kdtree=self.kdt, bounds=bounds,
                step_size=self.step_size, max_iter=self.max_iter,
                goal_threshold=self.goal_threshold,
                search_radius=self.search_radius,
                safety_dist=self.safety_dist,
                kdtree2=self.fused_kdt,   # ★ 발견 장애물(융합맵) 포함
            )
            path = rrt.plan()
            dt = time.time() - t0

            if path is None:
                self.get_logger().warn(
                    f"RRT* failed (took {dt:.2f}s). Retry on next trigger.")
                return

            # 탈출점에서 계획했으면 실제 시작점을 앞에 붙여 (start→escape 구간)
            # 드론이 먼저 안전반경 밖으로 나오게 한다.
            if escape is not None:
                path = [start_snap] + list(path)

            path = interpolate_path(path, self.interp_step)
            self.get_logger().info(
                f"RRT* found path: {len(path)} waypoints in {dt:.2f}s")

            msg = Path()
            msg.header.frame_id = 'map'
            msg.header.stamp = self.get_clock().now().to_msg()
            for p in path:
                ps = PoseStamped()
                ps.header = msg.header
                ps.pose.position.x = float(p[0])
                ps.pose.position.y = float(p[1])
                ps.pose.position.z = float(p[2])
                ps.pose.orientation.w = 1.0
                msg.poses.append(ps)

            if np.allclose(goal_snap, self.goal, atol=self.replan_dist_thr):
                self.path_msg = msg
                self.path_pub.publish(msg)
            else:
                self.get_logger().info(
                    "Goal changed during planning — discarding result.")
        finally:
            self._planning_lock.release()


def main(args=None):
    rclpy.init(args=args)
    node = RRTStarPlannerNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()