cmake_minimum_required(VERSION 3.8)
project(drone_nmpc)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -O2)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(px4_msgs REQUIRED)
find_package(casadi REQUIRED)

# ── px4_bridge_node ───────────────────────────────────────────────────
add_executable(px4_bridge_node src/px4_bridge_node.cpp)
ament_target_dependencies(px4_bridge_node
  rclcpp std_msgs nav_msgs geometry_msgs tf2 tf2_ros tf2_geometry_msgs px4_msgs)

# ── nmpc_node ──────────────────────────────────────────────────────────
add_executable(nmpc_node src/nmpc_node.cpp)
ament_target_dependencies(nmpc_node
  rclcpp std_msgs nav_msgs geometry_msgs sensor_msgs)
target_link_libraries(nmpc_node casadi)

# ── trajectory_optimizer_node (DISABLED in launch but built) ──────────
# Local Planner 가 그 역할 흡수했으나, 비교 baseline 또는 fallback 용으로
# 빌드는 유지. launch 파일에서 활성화 시 사용 가능.
add_executable(trajectory_optimizer_node src/trajectory_optimizer_node.cpp)
ament_target_dependencies(trajectory_optimizer_node
  rclcpp std_msgs nav_msgs geometry_msgs)
target_link_libraries(trajectory_optimizer_node casadi)

# ── ★ local_planner_node (NEW) ────────────────────────────────────────
#   ESDF gradient-based local trajectory planner (Fast-Planner-style)
add_executable(local_planner_node src/local_planner_node.cpp)
ament_target_dependencies(local_planner_node
  rclcpp std_msgs nav_msgs geometry_msgs sensor_msgs)

#   증거 기반 3D 점유격자 (자체 depth 레이캐스팅)
add_executable(fused_map_node src/fused_map_node.cpp)
ament_target_dependencies(fused_map_node
  rclcpp sensor_msgs geometry_msgs tf2 tf2_ros)

# ── 설치 ─────────────────────────────────────────────────────────────
install(TARGETS
  px4_bridge_node
  nmpc_node
  trajectory_optimizer_node
  local_planner_node
  fused_map_node
  DESTINATION lib/${PROJECT_NAME})

# Python 스크립트
install(PROGRAMS
  scripts/apf_planner.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME apf_planner
)

install(PROGRAMS
  scripts/depth_frame_republisher.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME depth_frame_republisher
)

install(PROGRAMS
  scripts/rrt_star_global_planner.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME rrt_star_global_planner
)

install(PROGRAMS
  scripts/local_map_visualizer.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME local_map_visualizer
)

install(PROGRAMS
  scripts/drone_control_panel.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME drone_control_panel
)

install(DIRECTORY 
  launch
  maps
  DESTINATION share/${PROJECT_NAME}
  )

ament_package()