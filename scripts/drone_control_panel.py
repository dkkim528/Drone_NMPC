#!/usr/bin/env python3
"""
drone_control_panel.py

  PyQt5 기반 드론 제어 패널.
   - Takeoff 버튼 + 고도 입력 → /cmd/takeoff (Float64) 발행
   - Set Goal 버튼 → /cmd/set_goal_trigger (Empty) 발행
       (RViz InteractiveMarker 로 위치 미리 설정 후 이 버튼 클릭)
   - Land 버튼 → /cmd/land (Empty) 발행
   - 드론 상태 표시 (현재 위치, ARM 상태, OFFBOARD 모드)
   - RRT* goal marker 의 현재 위치 표시 (마지막 POSE_UPDATE 기준)

  사용 :
    터미널 1 :  ros2 launch drone_nmpc nmpc_launch.py
    터미널 2 :  ros2 run drone_nmpc drone_control_panel
"""
import sys
import threading

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

from std_msgs.msg import Empty, Float64
from nav_msgs.msg import Odometry
from px4_msgs.msg import VehicleStatus
from visualization_msgs.msg import InteractiveMarkerFeedback

from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QDoubleSpinBox, QGroupBox,
    QFrame, QSizePolicy, QGridLayout,
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QObject
from PyQt5.QtGui import QFont, QPalette, QColor


# ──────────────────────────────────────────────────────────────────────
#  ROS Node : 토픽 구독/발행 담당
# ──────────────────────────────────────────────────────────────────────
class ControlBridge(Node):
    """
    Qt GUI 와 ROS 사이 다리 역할. 별도 스레드에서 spin.

    구독 :
      /bridge/odom                      : 드론 위치
      /fmu/out/vehicle_status_v1        : ARM / nav state
      /goal_interactive_marker/feedback : InteractiveMarker 위치

    발행 :
      /cmd/takeoff           (Float64)  : 이륙 고도 m
      /cmd/land              (Empty)    : 착륙
      /cmd/set_goal_trigger  (Empty)    : 마커 위치 → RRT* goal
    """
    def __init__(self, qt_signals):
        super().__init__('drone_control_panel')
        self.signals = qt_signals

        # 발행자 ────────────────────────────────────────────────────────
        self.takeoff_pub  = self.create_publisher(Float64, '/cmd/takeoff', 10)
        self.land_pub     = self.create_publisher(Empty,   '/cmd/land',    10)
        self.goal_trigger_pub = self.create_publisher(Empty, '/cmd/set_goal_trigger', 10)

        # 구독자 ────────────────────────────────────────────────────────
        self.create_subscription(
            Odometry, '/bridge/odom', self._odom_cb, 10)

        # PX4 status QoS 는 BEST_EFFORT
        px4_qos = QoSProfile(depth=5)
        px4_qos.reliability = ReliabilityPolicy.BEST_EFFORT
        self.create_subscription(
            VehicleStatus, '/fmu/out/vehicle_status_v1',
            self._status_cb, px4_qos)

        # InteractiveMarker feedback QoS
        self.create_subscription(
            InteractiveMarkerFeedback,
            '/goal_interactive_marker/feedback',
            self._im_cb, 10)

        self.get_logger().info("Control panel ROS bridge ready.")

    # ── callbacks ────────────────────────────────────────────────────
    def _odom_cb(self, msg: Odometry):
        p = msg.pose.pose.position
        self.signals.odom_changed.emit(p.x, p.y, p.z)

    def _status_cb(self, msg: VehicleStatus):
        # arming_state: 1=DISARMED, 2=ARMED
        # nav_state:    14=OFFBOARD
        armed   = (msg.arming_state == 2)
        offboard = (msg.nav_state == 14)
        self.signals.status_changed.emit(armed, offboard)

    def _im_cb(self, msg: InteractiveMarkerFeedback):
        # POSE_UPDATE / MOUSE_UP 둘 다 받아서 GUI 표시는 항상 최신
        p = msg.pose.position
        self.signals.marker_changed.emit(p.x, p.y, p.z)

    # ── publishers ───────────────────────────────────────────────────
    def send_takeoff(self, altitude: float):
        msg = Float64()
        msg.data = float(altitude)
        self.takeoff_pub.publish(msg)
        self.get_logger().info(f"[CMD] takeoff to {altitude:.2f}m")

    def send_land(self):
        self.land_pub.publish(Empty())
        self.get_logger().info("[CMD] land")

    def send_goal_trigger(self):
        self.goal_trigger_pub.publish(Empty())
        self.get_logger().info("[CMD] set_goal_trigger (commit marker as RRT* goal)")


# ──────────────────────────────────────────────────────────────────────
#  Qt 시그널 객체 : ROS 콜백 스레드 → Qt 메인 스레드 안전 통신
# ──────────────────────────────────────────────────────────────────────
class QtSignals(QObject):
    odom_changed   = pyqtSignal(float, float, float)
    status_changed = pyqtSignal(bool, bool)            # armed, offboard
    marker_changed = pyqtSignal(float, float, float)


# ──────────────────────────────────────────────────────────────────────
#  GUI
# ──────────────────────────────────────────────────────────────────────
class ControlPanel(QWidget):
    def __init__(self, ros_bridge: ControlBridge):
        super().__init__()
        self.ros = ros_bridge
        self._marker_xyz = (0.0, 0.0, 2.0)     # 마지막으로 받은 마커 위치
        self._drone_xyz  = (0.0, 0.0, 0.0)
        self._armed      = False
        self._offboard   = False

        self._build_ui()

        # ROS callback 시그널 연결
        self.ros.signals.odom_changed.connect(self._on_odom)
        self.ros.signals.status_changed.connect(self._on_status)
        self.ros.signals.marker_changed.connect(self._on_marker)

    # ─────────────────────────────────────────────────────────────────
    def _build_ui(self):
        self.setWindowTitle("Drone NMPC Control Panel")
        self.setMinimumWidth(400)

        layout = QVBoxLayout()
        layout.setSpacing(10)

        # ── 1. 드론 상태 group ────────────────────────────────────
        state_group = QGroupBox("Drone State")
        state_layout = QGridLayout()

        self.lbl_pos = QLabel("position: (—, —, —)")
        self.lbl_arm = QLabel("ARM:       UNKNOWN")
        self.lbl_mode = QLabel("MODE:     UNKNOWN")

        for w in (self.lbl_pos, self.lbl_arm, self.lbl_mode):
            f = w.font()
            f.setFamily("monospace")
            w.setFont(f)

        state_layout.addWidget(self.lbl_pos,  0, 0)
        state_layout.addWidget(self.lbl_arm,  1, 0)
        state_layout.addWidget(self.lbl_mode, 2, 0)
        state_group.setLayout(state_layout)
        layout.addWidget(state_group)

        # ── 2. Takeoff group ──────────────────────────────────────
        takeoff_group = QGroupBox("Takeoff")
        tl = QHBoxLayout()

        tl.addWidget(QLabel("Altitude (m):"))
        self.alt_input = QDoubleSpinBox()
        self.alt_input.setRange(0.5, 10.0)
        self.alt_input.setSingleStep(0.5)
        self.alt_input.setValue(2.0)
        self.alt_input.setDecimals(2)
        tl.addWidget(self.alt_input)

        self.btn_takeoff = QPushButton("Takeoff")
        self.btn_takeoff.setMinimumHeight(40)
        self.btn_takeoff.clicked.connect(self._on_takeoff_click)
        self._style_button(self.btn_takeoff, "#2e7d32")    # green
        tl.addWidget(self.btn_takeoff)

        takeoff_group.setLayout(tl)
        layout.addWidget(takeoff_group)

        # ── 3. Goal group ─────────────────────────────────────────
        goal_group = QGroupBox("Goal")
        gl = QVBoxLayout()

        self.lbl_marker = QLabel("Marker pos: (—, —, —)")
        f = self.lbl_marker.font()
        f.setFamily("monospace")
        self.lbl_marker.setFont(f)
        gl.addWidget(self.lbl_marker)

        instruction = QLabel(
            "1. Drag marker in RViz to desired goal\n"
            "2. Click 'Set Goal' to trigger RRT* replan")
        instruction.setStyleSheet("color: gray; font-size: 11px;")
        gl.addWidget(instruction)

        self.btn_goal = QPushButton("Set Goal")
        self.btn_goal.setMinimumHeight(40)
        self.btn_goal.clicked.connect(self._on_goal_click)
        self._style_button(self.btn_goal, "#1565c0")        # blue
        gl.addWidget(self.btn_goal)

        goal_group.setLayout(gl)
        layout.addWidget(goal_group)

        # ── 4. Land group ─────────────────────────────────────────
        land_group = QGroupBox("Land")
        ll = QHBoxLayout()
        self.btn_land = QPushButton("Land")
        self.btn_land.setMinimumHeight(40)
        self.btn_land.clicked.connect(self._on_land_click)
        self._style_button(self.btn_land, "#c62828")        # red
        ll.addWidget(self.btn_land)
        land_group.setLayout(ll)
        layout.addWidget(land_group)

        layout.addStretch()
        self.setLayout(layout)

    @staticmethod
    def _style_button(btn: QPushButton, color: str):
        btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {color};
                color: white;
                font-weight: bold;
                font-size: 14px;
                border-radius: 4px;
                padding: 6px;
            }}
            QPushButton:hover {{
                background-color: {color};
                opacity: 0.85;
            }}
            QPushButton:pressed {{
                padding-top: 8px;
            }}
        """)

    # ─────────────────────────────────────────────────────────────────
    #  Slots (ROS → GUI)
    # ─────────────────────────────────────────────────────────────────
    def _on_odom(self, x, y, z):
        self._drone_xyz = (x, y, z)
        self.lbl_pos.setText(
            f"position: ({x:+6.2f}, {y:+6.2f}, {z:+6.2f})")

    def _on_status(self, armed, offboard):
        self._armed    = armed
        self._offboard = offboard
        arm_text  = "ARMED  " if armed    else "DISARMED"
        mode_text = "OFFBOARD" if offboard else "OTHER   "
        arm_color  = "#2e7d32" if armed    else "#c62828"
        mode_color = "#2e7d32" if offboard else "#c62828"
        self.lbl_arm.setText(f"ARM:       {arm_text}")
        self.lbl_arm.setStyleSheet(f"color: {arm_color}; font-weight: bold;")
        self.lbl_mode.setText(f"MODE:     {mode_text}")
        self.lbl_mode.setStyleSheet(f"color: {mode_color}; font-weight: bold;")

    def _on_marker(self, x, y, z):
        self._marker_xyz = (x, y, z)
        self.lbl_marker.setText(
            f"Marker pos: ({x:+6.2f}, {y:+6.2f}, {z:+6.2f})")

    # ─────────────────────────────────────────────────────────────────
    #  Slots (GUI → ROS)
    # ─────────────────────────────────────────────────────────────────
    def _on_takeoff_click(self):
        alt = self.alt_input.value()
        self.ros.send_takeoff(alt)

    def _on_goal_click(self):
        self.ros.send_goal_trigger()

    def _on_land_click(self):
        self.ros.send_land()


# ──────────────────────────────────────────────────────────────────────
#  ROS spin 스레드
# ──────────────────────────────────────────────────────────────────────
def ros_spin_thread(node):
    rclpy.spin(node)


def main(args=None):
    # ── ROS init ────────────────────────────────────────────────────
    rclpy.init(args=args)

    # Qt 시그널 객체 (스레드 안전 ROS→Qt 통신)
    signals = QtSignals()

    # ROS 노드 생성
    bridge = ControlBridge(signals)

    # ROS spin 을 별도 스레드에서 (Qt 이벤트 루프와 분리)
    spin_thr = threading.Thread(target=ros_spin_thread, args=(bridge,), daemon=True)
    spin_thr.start()

    # Qt 앱
    app = QApplication(sys.argv)
    panel = ControlPanel(bridge)
    panel.show()

    # Qt 종료 시 ROS 도 정리
    exit_code = app.exec_()

    bridge.destroy_node()
    rclpy.shutdown()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()