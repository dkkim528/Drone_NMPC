"""
nmpc_mapless_launch.py

  ★ Mapless 테스트용 thin wrapper.

    기존 nmpc_launch.py 를 그대로 IncludeLaunchDescription 으로 포함하고,
    use_prior_map 파라미터만 false 로 전역 오버라이드해서
    "사전 .ply 맵 없이 목표점만 찍으면 매핑하며 비행"을 켠다.

    nmpc_launch.py 는 전혀 수정하지 않음 → 맵 있는 기존 동작은 그대로 보존.
    (use_prior_map 기본값 true, 이 wrapper 로 띄울 때만 false)

  mapless 동작 차이:
    · 글로벌 RRT* : 사전 .ply 미로드 → 융합맵만으로 계획.
      목표 확정 직후엔 미지영역=자유공간으로 보고 거의 직선 경로.
    · 로컬 플래너 : 사전맵 무시. 글로벌 경로가 새 장애물에 침범당하면
      (corridor 막힘) 로컬 A* 우회 없이 즉시 정지(hover) + 글로벌 재계획.
      융합맵으로 다시 짠 우회 경로가 오면 추종 재개.
      → "침범 시 재계획, 그동안 정지" (글로벌 plan 지연 대비).

  사용:
    ros2 launch drone_nmpc nmpc_mapless_launch.py
    (goal_x/y/z 등 기존 인자 그대로 전달 가능. 예:
     ros2 launch drone_nmpc nmpc_mapless_launch.py goal_x:=8.0 goal_y:=0.0)

  주: SetParameter 는 nmpc_launch.py 의 use_sim_time 처리와 동일한 방식으로
      포함된 launch 의 노드들에까지 전파된다. use_prior_map 을 선언하지 않은
      다른 노드들은 이 오버라이드를 무시하므로 무해하다.
"""

import os

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import SetParameter
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    base_launch = os.path.join(
        get_package_share_directory('drone_nmpc'),
        'launch', 'nmpc_launch.py')

    # 플래너 고도 상한 — 기본 5.0 (nmpc_launch 와 동일).
    # mapless 에서 드론이 벽 위(미관측 공간)로 타고 넘어가는 걸 막으려면
    # 벽 top 아래로 낮춰 강제 우회. hard 월드 테스트: z_max:=3.0
    z_max_arg = DeclareLaunchArgument("z_max", default_value="5.0")

    return LaunchDescription([
        z_max_arg,

        # ★ rrt_star_global_planner / local_planner_node 가 선언한
        #   use_prior_map 파라미터를 false 로 전역 오버라이드.
        SetParameter(name='use_prior_map', value=False),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(base_launch),
            launch_arguments={'z_max': LaunchConfiguration('z_max')}.items(),
        ),
    ])
