"""
nmpc_launch.py

  1. px4_bridge_node          : PX4(NED) ↔ ROS(ENU) 변환, TF, Arming/Offboard
  2. mpc_node                 : NMPC 제어기 (ESDF 연동)
  3. simple_path_publisher    : 직선 왕복 경로 퍼블리셔 (A→B→A)
  4. camera_tf                : base_link → camera_link (SDF 그대로, roll=180)
  4.5 camera_optical_tf      : camera_link → camera_optical_link (ROS optical)
  5. gz_bridge                : Gazebo 토픽 브릿지
  5.5 relay + republisher    : 토픽 변환
  6. nvblox_node              : 실시간 3D 매핑 + ESDF (optical frame 사용)
"""

from launch import LaunchDescription
from launch_ros.actions import Node, SetParameter
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration

def generate_launch_description():

    # ── Launch Arguments ──────────────────────────────────────────────
    q_pos_arg     = DeclareLaunchArgument("q_pos",     default_value="10.0")
    r_acc_arg     = DeclareLaunchArgument("r_acc",     default_value="1.0")
    n_horizon_arg = DeclareLaunchArgument("n_horizon", default_value="20")
    dt_arg        = DeclareLaunchArgument("dt",        default_value="0.05")

    # ── 1. PX4 Bridge ─────────────────────────────────────────────────
    px4_bridge_node = Node(
        package="drone_nmpc",
        executable="px4_bridge_node",
        name="px4_bridge_node",
        output="screen",
        emulate_tty=True,
    )

    # ── 2. MPC Node ───────────────────────────────────────────────────
    mpc_node = Node(
        package="drone_nmpc",
        executable="nmpc_node",
        name="mpc_node",
        output="screen",
        emulate_tty=True,
        parameters=[{
            "q_pos":     LaunchConfiguration("q_pos"),
            "r_acc":     LaunchConfiguration("r_acc"),
            "n_horizon": LaunchConfiguration("n_horizon"),
            "dt":        LaunchConfiguration("dt"),
        }],
    )

    # ── 3. 직선 왕복 경로 퍼블리셔 ───────────────────────────────────
    path_publisher_node = Node(
        package="drone_nmpc",
        executable="simple_path_publisher",
        name="simple_path_publisher",
        output="screen",
        emulate_tty=True,
        parameters=[{
            "waypoint_b_x":   10.0,
            "waypoint_b_y":    0.0,
            "flight_height":   2.0,
            "path_resolution": 0.5,
            "publish_rate":    1.0,
        }],
    )

    # ── 4. 정적 TF: base_link → camera_link ──────────────────────────
    # SDF 기준 그대로: roll=180 (Gazebo pointcloud와 일치)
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

    # ── 4.5 정적 TF: camera_link → camera_optical_link ───────────────
    # Gazebo camera frame → ROS optical frame 변환
    # (z=전방, x=오른쪽, y=아래)
    # nvblox가 이 frame을 사용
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

    # ── 5. ROS-Gazebo 토픽 브릿지 ─────────────────────────────────────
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

    # ── 5.5 Relay + Republisher ───────────────────────────────────────
    # /depth_camera → /depth_camera/image (relay)
    depth_image_relay_node = Node(
        package='topic_tools',
        executable='relay',
        name='depth_image_relay',
        arguments=['/depth_camera', '/depth_camera/image'],
        output='screen'
    )

    # /camera_info → /depth_camera/camera_info (relay)
    depth_info_relay_node = Node(
        package='topic_tools',
        executable='relay',
        name='depth_info_relay',
        arguments=['/camera_info', '/depth_camera/camera_info'],
        output='screen'
    )

    # frame_id 변환: camera_link → camera_optical_link
    # nvblox용 optical frame 토픽 생성
    depth_republisher_node = Node(
        package='drone_nmpc',
        executable='depth_frame_republisher',
        name='depth_frame_republisher',
        output='screen',
    )

    # ── 6. nvblox 매핑 노드 ───────────────────────────────────────────
    # optical frame 토픽 사용
    nvblox_node = Node(
        package='nvblox_ros',
        executable='nvblox_node',
        name='nvblox_node',
        output='screen',
        parameters=[{
            'global_frame':         'map',
            'voxel_size':           0.05,
            'compute_2d_grid':      True,
            'use_depth':            True,
            'use_color':            False,
            'use_lidar':            False,
            'use_tf_transforms':    True,
            'use_topic_transforms': False,
        }],
        remappings=[
            # optical frame 토픽으로 remap
            ('camera_0/depth/image',       '/depth_camera/image_optical'),
            ('camera_0/depth/camera_info', '/depth_camera/camera_info_optical'),
        ]
    )

    return LaunchDescription([
        SetParameter(name='use_sim_time', value=True),
        q_pos_arg,
        r_acc_arg,
        n_horizon_arg,
        dt_arg,
        px4_bridge_node,
        mpc_node,
        path_publisher_node,
        camera_tf_node,
        camera_optical_tf_node,
        gz_bridge_node,
        depth_image_relay_node,
        depth_info_relay_node,
        depth_republisher_node,
        nvblox_node,
    ])
