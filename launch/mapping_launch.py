"""
nvblox_global_mapping_launch.py

nvblox 기반 Global 3D Mapping 전용 launch 파일

구성 노드:
  1. px4_bridge_node      : PX4(NED) ↔ ROS(ENU), odometry + TF 공급
  2. camera_tf            : base_link → camera_link
  3. camera_optical_tf    : camera_link → camera_optical_link
  4. gz_bridge            : Gazebo 토픽 브릿지 (depth, camera_info, pointcloud)
  5. depth_image_relay    : /depth_camera → /depth_camera/image
  6. depth_info_relay     : /camera_info  → /depth_camera/camera_info
  7. depth_republisher    : optical frame 변환 republisher
  8. nvblox_node          : 실시간 3D Mapping + ESDF (global mapping 설정)
  9. map_saver_timer      : 일정 주기로 mesh / ESDF map 저장 (optional)
"""

from launch import LaunchDescription
from launch_ros.actions import Node, SetParameter
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.substitutions import LaunchConfiguration


def generate_launch_description():

    # ── Launch Arguments ──────────────────────────────────────────────
    voxel_size_arg = DeclareLaunchArgument(
        "voxel_size",
        default_value="0.05",
        description="nvblox voxel 해상도 (m). 작을수록 정밀, 클수록 빠름"
    )
    max_tsdf_distance_arg = DeclareLaunchArgument(
        "max_tsdf_distance",
        default_value="4.0",
        description="TSDF 최대 통합 거리 (m)"
    )
    max_esdf_distance_arg = DeclareLaunchArgument(
        "max_esdf_distance",
        default_value="4.0",
        description="ESDF 최대 계산 거리 (m)"
    )
    esdf_mode_arg = DeclareLaunchArgument(
        "esdf_mode",
        default_value="3d",
        description="ESDF 모드: '3d' 또는 '2d'"
    )
    compute_2d_grid_arg = DeclareLaunchArgument(
        "compute_2d_grid",
        default_value="False",
        description="2D costmap 생성 여부"
    )
    output_dir_arg = DeclareLaunchArgument(
        "output_dir",
        default_value="/tmp/nvblox_map",
        description="Mesh / ESDF 저장 경로"
    )
    map_save_interval_arg = DeclareLaunchArgument(
        "map_save_interval_s",
        default_value="30.0",
        description="Map 자동 저장 주기 (초). 0 이하이면 비활성화"
    )

    # ── 1. PX4 Bridge (odometry + TF 공급) ────────────────────────────
    px4_bridge_node = Node(
        package="drone_nmpc",
        executable="px4_bridge_node",
        name="px4_bridge_node",
        output="screen",
        emulate_tty=True,
        parameters=[{
            "auto_offboard": False,  # 수동 Position 모드 유지, Arm/Offboard 시도 안 함
        }],
    )

    # ── 2. 정적 TF: base_link → camera_link ──────────────────────────
    camera_tf_node = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="camera_static_tf",
        arguments=[
            "--x",     "0.12",
            "--y",     "0.03",
            "--z",     "0.242",
            "--roll",  "3.1416",
            "--pitch", "0.0",
            "--yaw",   "0.0",
            "--frame-id",       "base_link",
            "--child-frame-id", "camera_link",
        ],
        output="screen",
    )

    # ── 3. 정적 TF: camera_link → camera_optical_link ────────────────
    camera_optical_tf_node = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="camera_optical_tf",
        arguments=[
            "--x",     "0.0",
            "--y",     "0.0",
            "--z",     "0.0",
            "--roll",  "-1.5708",
            "--pitch", "0.0",
            "--yaw",   "-1.5708",
            "--frame-id",       "camera_link",
            "--child-frame-id", "camera_optical_link",
        ],
        output="screen",
    )

    # ── 4. ROS-Gazebo 토픽 브릿지 ─────────────────────────────────────
    gz_bridge_node = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="gz_bridge_depth_camera",
        arguments=[
            "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
            "/depth_camera@sensor_msgs/msg/Image[gz.msgs.Image",
            "/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
            "/depth_camera/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked",
            "/world/default/model/x500_depth_0/link/camera_link/sensor/IMX214/image"
            "@sensor_msgs/msg/Image[gz.msgs.Image",
            "/world/default/model/x500_depth_0/link/camera_link/sensor/IMX214/camera_info"
            "@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
        ],
        output="screen",
    )

    # ── 5. Relay: /depth_camera → /depth_camera/image ────────────────
    depth_image_relay_node = Node(
        package="topic_tools",
        executable="relay",
        name="depth_image_relay",
        arguments=["/depth_camera", "/depth_camera/image"],
        output="screen",
    )

    # ── 6. Relay: /camera_info → /depth_camera/camera_info ───────────
    depth_info_relay_node = Node(
        package="topic_tools",
        executable="relay",
        name="depth_info_relay",
        arguments=["/camera_info", "/depth_camera/camera_info"],
        output="screen",
    )

    # ── 7. Depth Frame Republisher (optical frame 변환) ────────────────
    depth_republisher_node = Node(
        package="drone_nmpc",
        executable="depth_frame_republisher",
        name="depth_frame_republisher",
        output="screen",
    )

    # ── 8. nvblox Global Mapping 노드 ─────────────────────────────────
    #
    #  Global mapping 핵심 파라미터 설명:
    #    - max_tsdf_distance    : 센서로부터 통합할 최대 거리. 크게 설정할수록
    #                             넓은 공간 매핑 가능 (default 4 m)
    #    - max_esdf_distance    : ESDF를 계산할 최대 거리. 장애물 회피 마진
    #                             설정에 영향 (default 4 m)
    #    - voxel_size           : 맵 해상도. global map은 0.05~0.1 m 권장
    #    - esdf_slice_height    : esdf_mode=2d 일 때 슬라이스 높이
    #    - num_cameras          : 동시에 통합할 카메라 수 (현재 1개)
    #    - use_tf_transforms    : odom→base_link TF를 사용하여 pose 추정
    #    - save_esdf_map_to_file: 종료 시 ESDF 맵 자동 저장
    #    - save_mesh_to_file    : 종료 시 Mesh 자동 저장
    # ──────────────────────────────────────────────────────────────────
    nvblox_node = Node(
        package="nvblox_ros",
        executable="nvblox_node",
        name="nvblox_node",
        output="screen",
        parameters=[{
            # 좌표계
            "global_frame":           "map",

            # 해상도
            "voxel_size":             LaunchConfiguration("voxel_size"),
            
            # 거리 설정 (업데이트됨: static_mapper 네임스페이스 사용)
            "static_mapper.projective_integrator_max_integration_distance_m": LaunchConfiguration("max_tsdf_distance"),
            "static_mapper.esdf_integrator_max_distance_m": LaunchConfiguration("max_esdf_distance"),

            # map clear
            "map_clearing_radius_m":  0.0,
            "decay_tsdf_rate_hz":     0.0,

            # 센서 입력
            "use_depth":              True,
            "use_color":              False,
            "use_lidar":              False,
            "num_cameras":            1,

            # ESDF 설정
            "esdf_mode":              "3d",
            "compute_esdf":           True,
            "compute_2d_esdf":        False,
            "update_esdf_rate_hz":    2.0,
            
            # Publish 설정 (업데이트됨)
            "publish_esdf_distance_slice": False,
            "publish_layer_rate_hz":  2.0, # (추가됨) 기존 publish_esdf를 대체/보완하여 레이어를 퍼블리시하는 주기
            "static_mapper.esdf_slice_height": 1.0,

            # TF / Pose
            "use_tf_transforms":      True,
            "use_topic_transforms":   False,

            # Global mapping 성능 튜닝 (업데이트됨: static_mapper 적용)
            "static_mapper.projective_integrator_max_weight": 100.0, # 누적 관측 신뢰도 상한
            "static_mapper.mesh_integrator_min_weight":       1e-4,  # Mesh 생성 최소 가중치
            "static_mapper.esdf_integrator_min_weight":       1e-4,

            # Map 저장 경로
            "save_esdf_map_to_file":  LaunchConfiguration("output_dir"),
            "save_mesh_to_file":      LaunchConfiguration("output_dir"),
            "map_save_interval_s":    LaunchConfiguration("map_save_interval_s"),
        }],
        remappings=[
            ("camera_0/depth/image",       "/depth_camera/image_optical"),
            ("camera_0/depth/camera_info", "/depth_camera/camera_info_optical"),
        ],
    )

    return LaunchDescription([
        SetParameter(name="use_sim_time", value=True),

        # Arguments
        voxel_size_arg,
        max_tsdf_distance_arg,
        max_esdf_distance_arg,
        esdf_mode_arg,
        compute_2d_grid_arg,
        output_dir_arg,
        map_save_interval_arg,

        LogInfo(msg="[nvblox_global_mapping] Starting sensor bridge & TF nodes..."),

        # Nodes
        px4_bridge_node,
        camera_tf_node,
        camera_optical_tf_node,
        gz_bridge_node,
        depth_image_relay_node,
        depth_info_relay_node,
        depth_republisher_node,
        nvblox_node,
    ])