/**
 * px4_bridge_node.cpp
 *
 * 역할:
 * 1. PX4(NED) → ROS(ENU) 좌표 변환 및 표준 토픽 퍼블리시
 * 2. TF 브로드캐스트 (map → odom → base_link)
 * 3. Offboard 모드 전환 및 Arming 관리 (수정됨: Arming 먼저 수행)
 * 4. MPC 가속도 명령(ENU) → PX4(NED) 변환 후 전송
 *
 * 이 노드만 px4_msgs를 알고 있음. mpc_node는 완전히 플랫폼 독립적.
 *
 * 좌표계:
 * PX4 VehicleOdometry : NED  (x=North, y=East,  z=Down)
 * ROS map / nav_msgs  : ENU  (x=East,  y=North,  z=Up)
 *
 * NED → ENU : [xe, ye, ze] = [ yn,  xn, -zn]
 * ENU → NED : [xn, yn, zn] = [ ye,  xe, -ze]
 *
 * 구독:
 * /fmu/out/vehicle_odometry   (px4_msgs/VehicleOdometry,  NED)
 * /fmu/out/vehicle_status_v1     (px4_msgs/VehicleStatus)
 * /nmpc/cmd_accel             (geometry_msgs/Vector3Stamped, ENU)
 *
 * 퍼블리시:
 * /bridge/odom                (nav_msgs/Odometry,           ENU)
 * /fmu/in/trajectory_setpoint (px4_msgs/TrajectorySetpoint, NED)
 * /fmu/in/offboard_control_mode
 * /fmu/in/vehicle_command
 * TF: map → odom (static), odom → base_link (dynamic)
 */

#include <rclcpp/rclcpp.hpp>

// PX4 msgs (DDS)
#include <px4_msgs/msg/vehicle_odometry.hpp>
#include <px4_msgs/msg/vehicle_status.hpp>
#include <px4_msgs/msg/trajectory_setpoint.hpp>
#include <px4_msgs/msg/vehicle_command.hpp>
#include <px4_msgs/msg/offboard_control_mode.hpp>

// ROS 표준 msgs
#include <nav_msgs/msg/odometry.hpp>
#include <geometry_msgs/msg/vector3_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>

// TF2
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>

#include <cmath>
#include <limits>

using namespace std::chrono_literals;

// ====================================================================
// 좌표계 변환 유틸리티
// ====================================================================
namespace ned_enu {

// NED → ENU  (위치, 속도 동일하게 적용)
inline void to_enu(double xn, double yn, double zn,
                   double &xe, double &ye, double &ze)
{
    xe =  yn;
    ye =  xn;
    ze = -zn;
}

// ENU → NED  (가속도 명령 역변환)
inline void to_ned(double xe, double ye, double ze,
                   double &xn, double &yn, double &zn)
{
    xn =  ye;
    yn =  xe;
    zn = -ze;
}

/**
 * PX4 NED 쿼터니언 → ROS ENU 쿼터니언
 *
 * PX4: q = [w, x, y, z], 기준계 NED
 * 변환: q_enu = q_rot * q_ned
 * q_rot = NED→ENU 기준계 회전 (Rx(π) · Rz(π/2))
 */
inline tf2::Quaternion to_enu_quat(float qw, float qx, float qy, float qz)
{
    // NED body → NED world 쿼터니언
    tf2::Quaternion q_ned(qx, qy, qz, qw);

    // NED world → ENU world 보정 회전
    tf2::Quaternion q_rot;
    q_rot.setRPY(M_PI, 0.0, M_PI_2); // Rx(180°) · Rz(90°)

    return (q_rot * q_ned).normalized();
}

} // namespace ned_enu

// ====================================================================
class Px4BridgeNode : public rclcpp::Node
{
public:
    Px4BridgeNode() : Node("px4_bridge_node")
    {
        // PX4 DDS QoS (sensor_data 프로파일)
        rmw_qos_profile_t qos_profile = rmw_qos_profile_sensor_data;
        auto px4_qos = rclcpp::QoS(
            rclcpp::QoSInitialization(qos_profile.history, 5), qos_profile);

        // ── Subscribers ──────────────────────────────────────────────
        odom_sub_ = this->create_subscription<px4_msgs::msg::VehicleOdometry>(
            "/fmu/out/vehicle_odometry", px4_qos,
            std::bind(&Px4BridgeNode::odom_callback, this, std::placeholders::_1));

        status_sub_ = this->create_subscription<px4_msgs::msg::VehicleStatus>(
            "/fmu/out/vehicle_status_v1", px4_qos,
            std::bind(&Px4BridgeNode::status_callback, this, std::placeholders::_1));

        // MPC 가속도 명령 수신 (ENU)
        cmd_accel_sub_ = this->create_subscription<geometry_msgs::msg::Vector3Stamped>(
            "/nmpc/cmd_accel", 10,
            std::bind(&Px4BridgeNode::cmd_accel_callback, this, std::placeholders::_1));

        // ── Publishers ───────────────────────────────────────────────
        // ROS 표준 odometry (ENU) → mpc_node가 구독
        odom_pub_ = this->create_publisher<nav_msgs::msg::Odometry>(
            "/bridge/odom", 10);

        // PX4 제어 토픽 (NED)
        setpoint_pub_ = this->create_publisher<px4_msgs::msg::TrajectorySetpoint>(
            "/fmu/in/trajectory_setpoint", px4_qos);
        offboard_pub_ = this->create_publisher<px4_msgs::msg::OffboardControlMode>(
            "/fmu/in/offboard_control_mode", px4_qos);
        command_pub_ = this->create_publisher<px4_msgs::msg::VehicleCommand>(
            "/fmu/in/vehicle_command", px4_qos);

        // ── TF ───────────────────────────────────────────────────────
        tf_broadcaster_        = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
        static_tf_broadcaster_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(*this);
        publish_static_map_to_odom(); // map → odom 항등 변환 (1회)

        last_request_time_ = this->get_clock()->now();

        // Offboard heartbeat 타이머 (20Hz, PX4 요구사항: 최소 2Hz)
        offboard_timer_ = this->create_wall_timer(
            50ms, std::bind(&Px4BridgeNode::offboard_heartbeat, this));

        RCLCPP_INFO(this->get_logger(),
            "✅ PX4 Bridge Node started. (NED↔ENU, TF, Arming/Offboard)");
    }

private:
    // ── 상태 ────────────────────────────────────────────────────────
    bool is_armed_    = false;
    bool is_offboard_ = false;
    rclcpp::Time last_request_time_;
    static constexpr uint8_t NAV_STATE_OFFBOARD = 14;

    // 마지막으로 받은 가속도 명령 (ENU), 초기값은 hover(NaN 세팅)
    double last_ax_enu_ = 0.0;
    double last_ay_enu_ = 0.0;
    double last_az_enu_ = 0.0;
    bool   has_cmd_     = false;

    // ── ROS 핸들 ────────────────────────────────────────────────────
    rclcpp::Subscription<px4_msgs::msg::VehicleOdometry>::SharedPtr  odom_sub_;
    rclcpp::Subscription<px4_msgs::msg::VehicleStatus>::SharedPtr    status_sub_;
    rclcpp::Subscription<geometry_msgs::msg::Vector3Stamped>::SharedPtr cmd_accel_sub_;

    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr              odom_pub_;
    rclcpp::Publisher<px4_msgs::msg::TrajectorySetpoint>::SharedPtr    setpoint_pub_;
    rclcpp::Publisher<px4_msgs::msg::OffboardControlMode>::SharedPtr   offboard_pub_;
    rclcpp::Publisher<px4_msgs::msg::VehicleCommand>::SharedPtr        command_pub_;

    rclcpp::TimerBase::SharedPtr offboard_timer_;

    std::unique_ptr<tf2_ros::TransformBroadcaster>       tf_broadcaster_;
    std::unique_ptr<tf2_ros::StaticTransformBroadcaster> static_tf_broadcaster_;

    // ================================================================
    // TF: map → odom (정적 항등 변환, 1회)
    // ================================================================
    void publish_static_map_to_odom()
    {
        geometry_msgs::msg::TransformStamped t;
        t.header.stamp    = this->get_clock()->now();
        t.header.frame_id = "map";
        t.child_frame_id  = "odom";
        // 항등 변환
        t.transform.translation.x = 0.0;
        t.transform.translation.y = 0.0;
        t.transform.translation.z = 0.0;
        t.transform.rotation.w    = 1.0;
        static_tf_broadcaster_->sendTransform(t);
    }

    // ================================================================
    // TF: odom → base_link (동적, ENU 위치/자세)
    // ================================================================
    void publish_dynamic_odom_to_baselink(
        const rclcpp::Time &stamp,
        double xe, double ye, double ze,
        const tf2::Quaternion &q_enu)
    {
        geometry_msgs::msg::TransformStamped t;
        t.header.stamp    = stamp;
        t.header.frame_id = "odom";
        t.child_frame_id  = "base_link";
        t.transform.translation.x = xe;
        t.transform.translation.y = ye;
        t.transform.translation.z = ze;
        t.transform.rotation      = tf2::toMsg(q_enu);
        tf_broadcaster_->sendTransform(t);
    }

    // ================================================================
    // VehicleStatus 콜백: arming / nav_state 갱신
    // ================================================================
    void status_callback(const px4_msgs::msg::VehicleStatus::SharedPtr msg)
    {
        // 1초에 한 번씩 현재 수신되는 드론 상태를 터미널에 출력해 봅니다.
        RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
            "📡 [Status Check] arming_state: %d (Armed=2), nav_state: %d (Offboard=14)",
            msg->arming_state, msg->nav_state);

        // 매크로 대신 확실한 숫자(2, 14)로 직접 비교합니다.
        is_armed_    = (msg->arming_state == 2);
        is_offboard_ = (msg->nav_state == 14);
    }

    // ================================================================
    // VehicleOdometry 콜백: NED → ENU 변환, 퍼블리시, TF 브로드캐스트
    // ================================================================
    void odom_callback(const px4_msgs::msg::VehicleOdometry::SharedPtr msg)
    {
        auto now = this->get_clock()->now();

        // ① 위치 NED → ENU
        double pe[3];
        ned_enu::to_enu(msg->position[0], msg->position[1], msg->position[2],
                        pe[0], pe[1], pe[2]);

        // ② 속도 NED → ENU
        double ve[3];
        ned_enu::to_enu(msg->velocity[0], msg->velocity[1], msg->velocity[2],
                        ve[0], ve[1], ve[2]);

        // ③ 쿼터니언 NED → ENU  (PX4: q=[w,x,y,z])
        tf2::Quaternion q_enu =
            ned_enu::to_enu_quat(msg->q[0], msg->q[1], msg->q[2], msg->q[3]);

        // ④ nav_msgs/Odometry 퍼블리시 (ENU, mpc_node용)
        nav_msgs::msg::Odometry odom_msg;
        odom_msg.header.stamp    = now;
        odom_msg.header.frame_id = "odom";
        odom_msg.child_frame_id  = "base_link";

        odom_msg.pose.pose.position.x = pe[0];
        odom_msg.pose.pose.position.y = pe[1];
        odom_msg.pose.pose.position.z = pe[2];
        odom_msg.pose.pose.orientation = tf2::toMsg(q_enu);

        odom_msg.twist.twist.linear.x = ve[0];
        odom_msg.twist.twist.linear.y = ve[1];
        odom_msg.twist.twist.linear.z = ve[2];

        odom_pub_->publish(odom_msg);

        // ⑤ TF 브로드캐스트: odom → base_link
        publish_dynamic_odom_to_baselink(now, pe[0], pe[1], pe[2], q_enu);
    }

    // ================================================================
    // MPC 가속도 명령 콜백 (ENU) → NED 변환 후 PX4 TrajectorySetpoint 전송
    // ================================================================
    void cmd_accel_callback(const geometry_msgs::msg::Vector3Stamped::SharedPtr msg)
    {
        last_ax_enu_ = msg->vector.x;
        last_ay_enu_ = msg->vector.y;
        last_az_enu_ = msg->vector.z;
        has_cmd_     = true;

        double ax_ned, ay_ned, az_ned;
        ned_enu::to_ned(last_ax_enu_, last_ay_enu_, last_az_enu_,
                        ax_ned, ay_ned, az_ned);

        px4_msgs::msg::TrajectorySetpoint sp;
        sp.timestamp         = this->get_clock()->now().nanoseconds() / 1000;
        sp.acceleration[0]   = static_cast<float>(ax_ned);
        sp.acceleration[1]   = static_cast<float>(ay_ned);
        sp.acceleration[2]   = static_cast<float>(az_ned);
        // 위치/속도는 NaN → 가속도 제어 모드
        sp.position[0]       = std::numeric_limits<float>::quiet_NaN();
        sp.position[1]       = std::numeric_limits<float>::quiet_NaN();
        sp.position[2]       = std::numeric_limits<float>::quiet_NaN();
        sp.velocity[0]       = std::numeric_limits<float>::quiet_NaN();
        sp.velocity[1]       = std::numeric_limits<float>::quiet_NaN();
        sp.velocity[2]       = std::numeric_limits<float>::quiet_NaN();
        sp.yaw               = std::numeric_limits<float>::quiet_NaN();
        sp.yawspeed          = std::numeric_limits<float>::quiet_NaN();
        setpoint_pub_->publish(sp);
    }

    // ================================================================
    // OffboardControlMode heartbeat + Offboard/Arming 관리 (20Hz 타이머)
    //
    // PX4 요구사항:
    //   - OffboardControlMode를 setpoint보다 먼저, 꾸준히 전송해야 함
    //   - Offboard 진입 전에 충분한 횟수(~2초)의 setpoint 스트림이 필요
    // ================================================================
    void offboard_heartbeat()
    {
        // ① OffboardControlMode 항상 전송 (가속도 제어 선언)
        px4_msgs::msg::OffboardControlMode ocm;
        ocm.timestamp    = this->get_clock()->now().nanoseconds() / 1000;
        ocm.position     = false;
        ocm.velocity     = false;
        ocm.acceleration = true;  // 가속도 제어 모드
        ocm.attitude     = false;
        ocm.body_rate    = false;
        offboard_pub_->publish(ocm);

        // ② MPC 명령이 없을 때는 호버링 setpoint 유지 (0 가속도, NED)
        if (!has_cmd_) {
            px4_msgs::msg::TrajectorySetpoint sp;
            sp.timestamp       = this->get_clock()->now().nanoseconds() / 1000;
            sp.acceleration[0] = 0.0f;
            sp.acceleration[1] = 0.0f;
            sp.acceleration[2] = 0.0f;
            sp.position[0]     = std::numeric_limits<float>::quiet_NaN();
            sp.position[1]     = std::numeric_limits<float>::quiet_NaN();
            sp.position[2]     = std::numeric_limits<float>::quiet_NaN();
            sp.velocity[0]     = std::numeric_limits<float>::quiet_NaN();
            sp.velocity[1]     = std::numeric_limits<float>::quiet_NaN();
            sp.velocity[2]     = std::numeric_limits<float>::quiet_NaN();
            sp.yaw             = std::numeric_limits<float>::quiet_NaN();
            sp.yawspeed        = std::numeric_limits<float>::quiet_NaN();
            setpoint_pub_->publish(sp);
        }

        // ③ Offboard 전환 → Arming (5초 쿨다운)
        manage_offboard_and_arming();
    }

    // ================================================================
    // VehicleCommand 전송 헬퍼
    // ================================================================
    void send_vehicle_command(uint16_t command,
                              float param1 = 0.0f,
                              float param2 = 0.0f)
    {
        px4_msgs::msg::VehicleCommand cmd;
        cmd.timestamp        = this->get_clock()->now().nanoseconds() / 1000;
        cmd.command          = command;
        cmd.param1           = param1;
        cmd.param2           = param2;
        cmd.target_system    = 1;
        cmd.target_component = 1;
        cmd.source_system    = 1;
        cmd.source_component = 1;
        cmd.from_external    = true;
        command_pub_->publish(cmd);
    }

    // ================================================================
    // Offboard 전환 및 Arming 순차 처리
    // ================================================================
    void manage_offboard_and_arming()
    {
        auto now = this->get_clock()->now();
        if (now - last_request_time_ < rclcpp::Duration::from_seconds(5.0)) return;

        // 1. 시동(Arm)이 안 걸려있으면 시동부터 걸기!
        if (!is_armed_) {
            send_vehicle_command(
                px4_msgs::msg::VehicleCommand::VEHICLE_CMD_COMPONENT_ARM_DISARM,
                1.0f);
            RCLCPP_INFO(this->get_logger(), "🔧 Requesting Arming...");
            last_request_time_ = now;
        } 
        // 2. 시동은 걸렸는데 Offboard가 아니면 Offboard 모드 요청!
        else if (!is_offboard_) {
            // MAV_CMD_DO_SET_MODE: base_mode=1(CUSTOM), custom_mode=6(OFFBOARD)
            send_vehicle_command(
                px4_msgs::msg::VehicleCommand::VEHICLE_CMD_DO_SET_MODE,
                1.0f, 6.0f);
            RCLCPP_INFO(this->get_logger(), "🔧 Requesting Offboard mode...");
            last_request_time_ = now;
        }
    }
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<Px4BridgeNode>());
    rclcpp::shutdown();
    return 0;
}