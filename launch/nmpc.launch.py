"""
nmpc.launch.py

두 노드를 함께 실행:
  1. px4_bridge_node : PX4(NED) ↔ ROS(ENU) 변환, TF, Arming/Offboard
  2. mpc_node        : 순수 NMPC 제어기

토픽 흐름:
  PX4(NED) → px4_bridge_node → /bridge/odom (ENU) → mpc_node
                                     ↓ TF: map→odom→base_link
  mpc_node → /nmpc/cmd_accel (ENU) → px4_bridge_node → PX4(NED)
"""

from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration


def generate_launch_description():

    # ── Launch Arguments (런타임 오버라이드 가능) ─────────────────────
    q_pos_arg = DeclareLaunchArgument(
        "q_pos", default_value="10.0",
        description="MPC position tracking weight")

    r_acc_arg = DeclareLaunchArgument(
        "r_acc", default_value="1.0",
        description="MPC acceleration input weight")

    n_horizon_arg = DeclareLaunchArgument(
        "n_horizon", default_value="20",
        description="MPC prediction horizon steps")

    dt_arg = DeclareLaunchArgument(
        "dt", default_value="0.05",
        description="MPC control timestep [s]")

    # ── Nodes ─────────────────────────────────────────────────────────

    # 1. PX4 Bridge: 이 노드만 NED/PX4를 알고 있음
    px4_bridge_node = Node(
        package="drone_nmpc",
        executable="px4_bridge_node",
        name="px4_bridge_node",
        output="screen",
        emulate_tty=True,
    )

    # 2. MPC: 완전히 플랫폼 독립, ENU만 사용
    mpc_node = Node(
        package="drone_nmpc",
        executable="nmpc_node",
        name="nmpc_node",
        output="screen",
        emulate_tty=True,
        parameters=[{
            "q_pos":    LaunchConfiguration("q_pos"),
            "r_acc":    LaunchConfiguration("r_acc"),
            "n_horizon": LaunchConfiguration("n_horizon"),
            "dt":       LaunchConfiguration("dt"),
        }],
    )

    return LaunchDescription([
        q_pos_arg,
        r_acc_arg,
        n_horizon_arg,
        dt_arg,
        px4_bridge_node,
        mpc_node,
    ])