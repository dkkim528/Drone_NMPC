cmake_minimum_required(VERSION 3.8)
project(drone_nmpc)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -O2)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(px4_msgs REQUIRED)
find_package(casadi REQUIRED)
find_package(nvblox_msgs REQUIRED)

# ── px4_bridge_node ───────────────────────────────────────────────────
add_executable(px4_bridge_node src/px4_bridge_node.cpp)
ament_target_dependencies(px4_bridge_node
  rclcpp nav_msgs geometry_msgs tf2 tf2_ros tf2_geometry_msgs px4_msgs)

# ── nmpc_node ──────────────────────────────────────────────────────────
add_executable(nmpc_node src/nmpc_node.cpp)
ament_target_dependencies(nmpc_node
  rclcpp nav_msgs geometry_msgs nvblox_msgs)
target_link_libraries(nmpc_node casadi)

# ── 설치 ─────────────────────────────────────────────────────────────
install(TARGETS px4_bridge_node nmpc_node
  DESTINATION lib/${PROJECT_NAME})

# Python 스크립트
install(PROGRAMS
  scripts/simple_path_publisher.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME simple_path_publisher
)

install(PROGRAMS
  scripts/depth_frame_republisher.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME depth_frame_republisher
)

install(DIRECTORY launch
  DESTINATION share/${PROJECT_NAME})

ament_package()
