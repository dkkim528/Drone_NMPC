"""
nmpc_launch.py

  ★ 패치 (Local Planner 통합) :
   - 새 노드: local_planner_node
     · /global_planner/path 받음 (RRT*)
     · ESDF gradient descent 로 실시간 회피 reference 생성
     · /local_path 발행 (5 Hz)
   - 기존 trajectory_optimizer_node 비활성화
     · 코드는 유지하되 launch 에서 빼고 baseline 으로 사용 가능
   - NMPC: /local_path 를 새 reference 토픽으로 받음
     · global_path_topic 을 /local_path 로 변경
     · n_horizon 30 으로 강화
     · q_apf, d_safe, r_du 조정 (Coupled NMPC 안전망)

  아키텍처 :
       RRT* ──/global_planner/path──→ Local Planner ──/local_path──→ NMPC
                                       (5 Hz replan,
                                        ESDF gradient
                                        descent)
"""

from launch import LaunchDescription
from launch_ros.actions import Node, SetParameter
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration


def generate_launch_description():

    # ── Launch Arguments ──────────────────────────────────────────────
    # NMPC
    q_pos_arg     = DeclareLaunchArgument("q_pos",     default_value="10.0")
    r_vel_arg     = DeclareLaunchArgument("r_vel",     default_value="1.0")
    n_horizon_arg = DeclareLaunchArgument("n_horizon", default_value="30")
    dt_arg        = DeclareLaunchArgument("dt",        default_value="0.1")

    # 플래너 고도 상한 — 기본 5.0 (기존 동작 그대로). mapless 에서 벽 위로
    # 타고 넘어가는 걸 막으려면 벽 top 아래(예: 3.0)로 낮춰 강제 우회.
    z_max_arg     = DeclareLaunchArgument("z_max",     default_value="5.0")

    # Goal
    goal_x_arg = DeclareLaunchArgument("goal_x", default_value="5.0")
    goal_y_arg = DeclareLaunchArgument("goal_y", default_value="5.0")
    goal_z_arg = DeclareLaunchArgument("goal_z", default_value="2.0")

    # ESDF
    esdf_topic_arg = DeclareLaunchArgument(
        "esdf_topic", default_value="/nvblox_node/static_esdf_pointcloud")
    voxel_size_arg = DeclareLaunchArgument("voxel_size", default_value="0.05")

    # Local Planner
    horizon_dist_arg  = DeclareLaunchArgument("horizon_dist",   default_value="8.0")
    n_ctrl_arg        = DeclareLaunchArgument("n_ctrl_points",  default_value="15")
    interp_step_arg   = DeclareLaunchArgument("interp_step",    default_value="0.1")
    v_avg_arg         = DeclareLaunchArgument("v_avg",          default_value="0.6")
    n_iter_arg        = DeclareLaunchArgument("n_iter",         default_value="50")
    replan_rate_arg   = DeclareLaunchArgument("replan_rate_hz", default_value="10.0")

    # auto_offboard
    auto_offboard_arg = DeclareLaunchArgument(
        "auto_offboard", default_value="false",
        description="true: 자동 ARM+OFFBOARD. false: GUI Takeoff 대기.")

    # ── 1. PX4 Bridge ─────────────────────────────────────────────────
    px4_bridge_node = Node(
        package="drone_nmpc",
        executable="px4_bridge_node",
        name="px4_bridge_node",
        output="screen",
        emulate_tty=True,
        parameters=[{
            "auto_offboard": LaunchConfiguration("auto_offboard"),
        }],
    )

    # ── 2. NMPC Node ──────────────────────────────────────────────────
    # 이제 /local_path 를 reference 로 받음 (이전 /optimized_trajectory 대신)
    mpc_node = Node(
        package="drone_nmpc",
        executable="nmpc_node",
        name="mpc_node",
        output="screen",
        emulate_tty=True,
        parameters=[{
            "q_pos":             LaunchConfiguration("q_pos"),
            "r_vel":             LaunchConfiguration("r_vel"),
            "n_horizon":         LaunchConfiguration("n_horizon"),
            "dt":                LaunchConfiguration("dt"),
            "max_vel":           1.5,
            # ESDF avoidance (안전망 — Local Planner 가 주 회피)
            "q_apf":             5.0,
            "alpha_apf":         3.0,
            "d_safe":            0.45,   # APF 활성거리 ≤ 지역 inflation(0.55), 드론반경+여유 (게이팅됨)
            "esdf_topic":        LaunchConfiguration("esdf_topic"),
            "voxel_size":        LaunchConfiguration("voxel_size"),
            "v_ref":             1.0,
            "decel_dist":        1.5,
            "goal_tol":          0.30,
            "r_du":              3.0,    # 부드러운 제어 (중간 강화)
            "q_term_vel":        5.0,
            # ★ Reference 토픽 변경: TO 출력 → Local Planner 출력
            "global_path_topic": "/local_path",
            # Position-aligned lookup
            "ref_back_lim":      0.5,
            "ref_fwd_lim":       0.5,
            "ref_search_step":   0.02,
        }],
    )

    # ── 3. RRT* Global Planner ─────────────────────────────────────────
    rrt_planner_node = Node(
        package="drone_nmpc",
        executable="rrt_star_global_planner",
        name="rrt_star_global_planner",
        output="screen",
        emulate_tty=True,
        parameters=[{
            "map_pkg":          "drone_nmpc",
            "map_file":         "global_map.ply",
            "goal_x":           LaunchConfiguration("goal_x"),
            "goal_y":           LaunchConfiguration("goal_y"),
            "goal_z":           LaunchConfiguration("goal_z"),
            "safety_dist":      0.8,   # > 지역 inflation 실효(~0.74) → known-obstacle 헛-avoid 방지
            "step_size":        0.6,
            "max_iter":         3000,
            "search_radius":    1.5,
            "goal_threshold":   0.5,
            "interp_step":      0.15,
            "z_min":            0.3,
            "z_max":            LaunchConfiguration("z_max"),
            "xy_margin":        2.0,
            "republish_period": 1.0,
            "publish_map":      True,
        }],
    )

    # ── 4. ★ Local Planner Node (3D A*) ───────────────────────────────
    #   Receives: /global_planner/path (RRT* carrot 소스)
    #             /fused_map/occupied_voxels (증거기반 점유격자, 동적/시야밖)
    #             /global_planner/map (사전 .ply, 1회 복셀화)
    #             /bridge/odom
    #   Publishes: /local_path, /cmd/force_replan(막힘 시)
    local_planner_node = Node(
        package="drone_nmpc",
        executable="local_planner_node",
        name="local_planner_node",
        output="screen",
        emulate_tty=True,
        parameters=[{
            "global_path_topic":    "/global_planner/path",
            "fused_map_topic":      "/fused_map/occupied_voxels",
            "prior_map_topic":      "/global_planner/map",
            "odom_topic":           "/bridge/odom",
            "output_path_topic":    "/local_path",
            "replan_trigger_topic": "/cmd/force_replan",
            "frame_id":             "map",
            # A* / 점유격자
            "astar_res":            0.20,
            "inflation_radius":     0.55,   # 드론반경(~0.32)+여유. 전역 safety_dist(0.8)>지역실효 → 헛-avoid 없음
            "horizon_dist":         LaunchConfiguration("horizon_dist"),
            "window_margin":        2.5,
            "z_min":                0.3,
            "z_max":                LaunchConfiguration("z_max"),
            "floor_z":              0.15,
            "max_expansions":       200000,
            # 출력
            "interp_step":          LaunchConfiguration("interp_step"),
            "v_avg":                LaunchConfiguration("v_avg"),
            "tick_rate_hz":         LaunchConfiguration("replan_rate_hz"),
            "min_global_path_len":  3,
            "replan_cooldown_s":    2.0,
        }],
    )

    # ── 4b. ★ Fused Map Node (NEW) ───────────────────────────────────
    #   증거 기반 3D 점유격자 (자체 depth 레이캐스팅)
    #   nvblox ESDF 의 "시야 밖 망각" 을 보완 — 발견 장애물 영구 유지.
    #   발행: /fused_map/occupied_voxels  → RRT*/로컬 플래너가 사용.
    fused_map_node = Node(
        package="drone_nmpc",
        executable="fused_map_node",
        name="fused_map_node",
        output="screen",
        emulate_tty=True,
        parameters=[{
            "depth_topic":       "/depth_camera/image_optical",
            "camera_info_topic": "/depth_camera/camera_info_optical",
            "output_topic":      "/fused_map/occupied_voxels",
            "map_frame":         "map",
            # fused 전용 복셀 0.1 (nvblox 공유 voxel_size 0.05 와 분리).
            # 정합 지터가 더 큰 복셀로 병합 → 껍질·점수 대폭↓. 플래너는 0.2 라 손실 없음.
            "voxel_size":        0.1,
            "max_range":         7.0,
            "min_range":         0.3,
            "pixel_stride":      4,
            "publish_rate_hz":   5.0,
            "z_pub_min":         0.05,
            "z_pub_max":         5.0,
            # ── 노이즈 누적 억제 (장애물 껍질 부풀음 완화) ──
            #   hit 는 l_max 까지만 쌓이고, free 는 관통 광선이 닿는 셀만 깎음.
            #   상한↓ + free강화 + 발행임계↑ 로 일시·껍질 노이즈를 줄인다.
            "l_max":             2.0,    # 점유 상한 3.5→2.0 (덜 끈끈 → 재관측 free 로 빨리 깎임)
            "l_free":            -0.65,  # free 갱신 -0.40→-0.65 (재관측 시 1번에 발행 임계 아래로)
            "occ_thresh":        1.8,    # 발행 임계 0.85→1.8 (hit 3회↑ 이어야 점유 발행, 일시 노이즈 차단)
            "min_neighbors":     3,      # ROR: 26-이웃 중 점유 <3 이면 고립 노이즈로 제거 (0=off)
        }],
    )

    # ── 5. (DISABLED) trajectory_optimizer_node ──────────────────────────
    # Local Planner 가 그 역할 흡수. 비교 baseline 으로 활성화 시 주석 해제.
    # trajectory_optimizer_node = Node(...) 

    # ── 6. Local Map Visualizer ──────────────────────────────────────
    local_map_viz_node = Node(
        package="drone_nmpc",
        executable="local_map_visualizer",
        name="local_map_visualizer",
        output="screen",
        emulate_tty=True,
        parameters=[{
            "esdf_topic":         LaunchConfiguration("esdf_topic"),
            "odom_topic":         "/bridge/odom",
            "out_topic":          "/local_map/esdf",
            "frame_id":           "map",
            "local_radius":       5.0,
            "z_below":            1.0,
            "z_above":            2.0,
            "max_distance":       1.5,
            "republish_rate_hz":  5.0,
        }],
    )

    # ── 7. TF & Bridge ─────────────────────────────────────────────────
    camera_tf_node = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='camera_static_tf',
        arguments=[
            '--x', '0.12', '--y', '0.03', '--z', '0.242',
            '--roll', '3.1416', '--pitch', '0.0', '--yaw', '0.0',
            '--frame-id', 'base_link',
            '--child-frame-id', 'camera_link'
        ],
        output='screen'
    )

    camera_optical_tf_node = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='camera_optical_tf',
        arguments=[
            '--x', '0.0', '--y', '0.0', '--z', '0.0',
            '--roll', '-1.5708', '--pitch', '0.0', '--yaw', '-1.5708',
            '--frame-id', 'camera_link',
            '--child-frame-id', 'camera_optical_link'
        ],
        output='screen'
    )

    gz_bridge_node = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='gz_bridge_depth_camera',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/depth_camera@sensor_msgs/msg/Image[gz.msgs.Image',
            '/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
            '/depth_camera/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked',
            '/world/default/model/x500_depth_0/link/camera_link/sensor/IMX214/image@sensor_msgs/msg/Image[gz.msgs.Image',
            '/world/default/model/x500_depth_0/link/camera_link/sensor/IMX214/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
        ],
        output='screen'
    )

    depth_image_relay_node = Node(
        package='topic_tools',
        executable='relay',
        name='depth_image_relay',
        arguments=['/depth_camera', '/depth_camera/image'],
        output='screen'
    )

    depth_info_relay_node = Node(
        package='topic_tools',
        executable='relay',
        name='depth_info_relay',
        arguments=['/camera_info', '/depth_camera/camera_info'],
        output='screen'
    )

    depth_republisher_node = Node(
        package='drone_nmpc',
        executable='depth_frame_republisher',
        name='depth_frame_republisher',
        output='screen',
    )

    # ── 8. nvblox 매핑 노드 ────────────────────────────────────────────
    nvblox_node = Node(
        package='nvblox_ros',
        executable='nvblox_node',
        name='nvblox_node',
        output='screen',
        emulate_tty=True,
        arguments=['--ros-args', '--log-level', 'nvblox_node:=info'],
        parameters=[{
            'mapping_type':         'static_tsdf',
            'global_frame':         'map',
            'voxel_size':           LaunchConfiguration("voxel_size"),
            'esdf_mode':            '2d',
            'use_depth':            True,
            'use_color':            False,
            'use_lidar':            False,
            'use_tf_transforms':    True,
            'use_topic_transforms': False,
            'update_esdf_rate_hz':            10.0,
            'publish_esdf_distance_slice':    True,
            'publish_layer_rate_hz':          5.0,
            'print_rates_to_console':         True,
            # ── 정적 맵 유지: 시야 밖 장애물이 ESDF 에서 사라지는 문제 방지 ──
            #    (진단 결과 — TSDF decay + map clearing 이 정적 장애물을 지움)
            'decay_tsdf_rate_hz':                            0.0,
            'clear_map_outside_radius_rate_hz':              0.0,
            'static_mapper.exclude_last_view_from_decay':    True,
            'static_mapper.workspace_bounds_type':           'unbounded',
            'static_mapper.esdf_slice_min_height':           0.3,
            'static_mapper.esdf_slice_max_height':           3.0,
            'static_mapper.esdf_slice_height':               1.5,
            'static_mapper.esdf_integrator_max_distance_m':  4.0,  # 2.0 → 4.0
            'integrate_depth_rate_hz':        15.0,
            'update_mesh_rate_hz':            5.0,
            'qos_overrides./clock.subscription.depth':       100,
            'qos_overrides./clock.subscription.reliability': 'reliable',
            'qos_overrides./clock.subscription.history':     'keep_last',
        }],
        remappings=[
            ('camera_0/depth/image',       '/depth_camera/image_optical'),
            ('camera_0/depth/camera_info', '/depth_camera/camera_info_optical'),
        ]
    )

    # ── 9. Drone Control Panel GUI ────────────────────────────────────
    control_panel_node = Node(
        package='drone_nmpc',
        executable='drone_control_panel',
        name='drone_control_panel',
        output='screen',
    )

    return LaunchDescription([
        SetParameter(name='use_sim_time', value=True),
        # args
        q_pos_arg, r_vel_arg, n_horizon_arg, dt_arg, z_max_arg,
        goal_x_arg, goal_y_arg, goal_z_arg,
        esdf_topic_arg, voxel_size_arg,
        horizon_dist_arg, n_ctrl_arg, interp_step_arg, v_avg_arg,
        n_iter_arg, replan_rate_arg,
        auto_offboard_arg,
        # nodes
        px4_bridge_node,
        mpc_node,
        rrt_planner_node,
        local_planner_node,        # ← NEW
        fused_map_node,            # ← NEW (3D 점유격자)
        local_map_viz_node,
        camera_tf_node,
        camera_optical_tf_node,
        gz_bridge_node,
        depth_image_relay_node,
        depth_info_relay_node,
        depth_republisher_node,
        nvblox_node,
        control_panel_node,
    ])