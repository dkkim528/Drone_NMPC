cmake_minimum_required(VERSION 3.8)
project(drone_nmpc)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -O2)
endif()

# ── 의존성 찾기 ───────────────────────────────────────────────────────
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)

# ROS 표준 메시지
find_package(std_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

# TF2
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)

# PX4 msgs (DDS 통신용)
find_package(px4_msgs REQUIRED)

# CasADi (IPOPT 솔버 포함)
find_package(casadi REQUIRED)

# ── px4_bridge_node ───────────────────────────────────────────────────
# 역할: NED↔ENU 변환, TF 브로드캐스트, Offboard/Arming 관리
# 의존: px4_msgs, tf2, geometry_msgs, nav_msgs
add_executable(px4_bridge_node
  src/px4_bridge_node.cpp
)
ament_target_dependencies(px4_bridge_node
  rclcpp
  nav_msgs
  geometry_msgs
  tf2
  tf2_ros
  tf2_geometry_msgs
  px4_msgs
)

# ── nmpc_node ──────────────────────────────────────────────────────────
# 역할: 순수 NMPC 제어 (ENU만, PX4 의존성 없음)
# 의존: nav_msgs, geometry_msgs, casadi
add_executable(nmpc_node
  src/nmpc_node.cpp
)
ament_target_dependencies(nmpc_node
  rclcpp
  nav_msgs
  geometry_msgs
)
target_link_libraries(nmpc_node
  casadi  # CasADi + IPOPT
)

# ── 설치 ─────────────────────────────────────────────────────────────
install(TARGETS
  px4_bridge_node
  nmpc_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY
  launch
  DESTINATION share/${PROJECT_NAME}
)

ament_package()