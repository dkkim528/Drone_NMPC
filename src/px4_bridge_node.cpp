/**
 * px4_bridge_node.cpp
 *
 *  ★ 패치 (인터페이스 통합) :
 *    - /cmd/takeoff (Float64) 구독: 입력 고도로 이륙 path 발행
 *    - /cmd/land    (Empty)   구독: 현재 xy 에서 z=0.1 까지 천천히 하강
 *    - auto_offboard 의 의미 변경: takeoff 명령을 받기 전엔 ARM/OFFBOARD
 *      자동 진입 안 함. takeoff 받는 순간 ARM + OFFBOARD 시작.
 *
 *  takeoff 처리 :
 *    이륙은 별도 제어가 아니라 RRT* 가 받을 수 있는 "직선 path" 를
 *    /global_planner/path 로 직접 발행해서 기존 NMPC 가 추종.
 *    시작점 = 현재 드론 xy + z=현재고도, 끝점 = 현재 xy + z=요청고도.
 *
 *  land 처리 :
 *    같은 방식으로 끝점을 z=0.1 로 하는 path 발행.
 */

#include <rclcpp/rclcpp.hpp>
#include <px4_msgs/msg/vehicle_odometry.hpp>
#include <px4_msgs/msg/vehicle_status.hpp>
#include <px4_msgs/msg/trajectory_setpoint.hpp>
#include <px4_msgs/msg/vehicle_command.hpp>
#include <px4_msgs/msg/offboard_control_mode.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <geometry_msgs/msg/vector3_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <std_msgs/msg/empty.hpp>
#include <std_msgs/msg/float64.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <cmath>
#include <limits>

using namespace std::chrono_literals;

inline void ned_to_enu(double xn, double yn, double zn,
                       double &xe, double &ye, double &ze)
{ xe = yn; ye = xn; ze = -zn; }

inline void enu_to_ned(double xe, double ye, double ze,
                       double &xn, double &yn, double &zn)
{ xn = ye; yn = xe; zn = -ze; }

inline tf2::Quaternion ned_quat_to_enu(float qw, float qx, float qy, float qz)
{
    tf2::Quaternion q_ned(qx, qy, qz, qw);
    tf2::Quaternion q_rot;
    q_rot.setRPY(M_PI, 0.0, M_PI_2);
    return (q_rot * q_ned).normalized();
}

inline float enu_yaw_to_ned(double yaw_enu)
{
    double y = M_PI_2 - yaw_enu;
    while (y >  M_PI) y -= 2.0 * M_PI;
    while (y < -M_PI) y += 2.0 * M_PI;
    return static_cast<float>(y);
}

inline float yaw_diff(float a, float b)
{
    float d = a - b;
    while (d >  M_PI) d -= 2.0f * M_PI;
    while (d < -M_PI) d += 2.0f * M_PI;
    return d;
}

class Px4BridgeNode : public rclcpp::Node
{
public:
    Px4BridgeNode() : Node("px4_bridge_node")
    {
        declare_parameter("yaw_lock_dist",  1.0);
        declare_parameter("yaw_rate_max",   0.5);
        // ★ 의미 변경 :
        //   true  : takeoff 명령 받기 전부터 자동 ARM+OFFBOARD (이전 동작)
        //   false : takeoff 명령 받은 순간 ARM+OFFBOARD 시작 (GUI 모드)
        declare_parameter("auto_offboard",  false);

        yaw_lock_dist_  = get_parameter("yaw_lock_dist").as_double();
        yaw_rate_max_   = get_parameter("yaw_rate_max").as_double();
        auto_offboard_  = get_parameter("auto_offboard").as_bool();

        rmw_qos_profile_t qos = rmw_qos_profile_sensor_data;
        auto px4_qos = rclcpp::QoS(rclcpp::QoSInitialization(qos.history, 5), qos);

        // ── PX4 I/O ─────────────────────────────────────────────────
        odom_sub_ = create_subscription<px4_msgs::msg::VehicleOdometry>(
            "/fmu/out/vehicle_odometry", px4_qos,
            std::bind(&Px4BridgeNode::odom_callback, this, std::placeholders::_1));
        status_sub_ = create_subscription<px4_msgs::msg::VehicleStatus>(
            "/fmu/out/vehicle_status_v1", px4_qos,
            std::bind(&Px4BridgeNode::status_callback, this, std::placeholders::_1));
        cmd_vel_sub_ = create_subscription<geometry_msgs::msg::Vector3Stamped>(
            "/nmpc/cmd_vel", 10,
            std::bind(&Px4BridgeNode::cmd_vel_callback, this, std::placeholders::_1));

        odom_pub_     = create_publisher<nav_msgs::msg::Odometry>("/bridge/odom", 10);
        setpoint_pub_ = create_publisher<px4_msgs::msg::TrajectorySetpoint>(
            "/fmu/in/trajectory_setpoint", px4_qos);
        offboard_pub_ = create_publisher<px4_msgs::msg::OffboardControlMode>(
            "/fmu/in/offboard_control_mode", px4_qos);
        command_pub_  = create_publisher<px4_msgs::msg::VehicleCommand>(
            "/fmu/in/vehicle_command", px4_qos);

        // ── ★ GUI 명령 구독 ─────────────────────────────────────────
        takeoff_sub_ = create_subscription<std_msgs::msg::Float64>(
            "/cmd/takeoff", 10,
            std::bind(&Px4BridgeNode::takeoff_callback, this, std::placeholders::_1));
        land_sub_ = create_subscription<std_msgs::msg::Empty>(
            "/cmd/land", 10,
            std::bind(&Px4BridgeNode::land_callback, this, std::placeholders::_1));

        // ── ★ takeoff/land path 발행 ──────────────────────────────────
        // RRT* 가 /cmd/takeoff_path 를 구독해서 자기 path 로 등록 → 기존
        // /global_planner/path republish 흐름에 자연스럽게 합류. 토픽 충돌
        // 없음.
        rclcpp::QoS path_qos(rclcpp::KeepLast(1));
        path_qos.transient_local();
        path_qos.reliable();
        takeoff_path_pub_ = create_publisher<nav_msgs::msg::Path>(
            "/cmd/takeoff_path", path_qos);

        tf_broadcaster_        = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
        static_tf_broadcaster_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(*this);
        publish_static_map_to_odom();

        last_request_time_ = (*get_clock()).now();
        last_cmd_time_     = (*get_clock()).now();
        current_yaw_ned_   = 0.0f;
        target_yaw_ned_    = 0.0f;
        yaw_initialized_   = false;

        offboard_timer_ = create_wall_timer(
            50ms, std::bind(&Px4BridgeNode::offboard_heartbeat, this));

        if (auto_offboard_)
            RCLCPP_INFO(get_logger(),
                "PX4 Bridge Node started. [auto_offboard: ENABLED — auto ARM/OFFBOARD]");
        else
            RCLCPP_INFO(get_logger(),
                "PX4 Bridge Node started. [auto_offboard: DISABLED — wait for /cmd/takeoff]");
    }

private:
    bool  is_armed_      = false;
    bool  is_offboard_   = false;
    bool  yaw_initialized_ = false;
    rclcpp::Time last_request_time_;
    rclcpp::Time last_cmd_time_;
    static constexpr double CMD_TIMEOUT_SEC = 0.5;

    double last_vx_enu_ = 0.0;
    double last_vy_enu_ = 0.0;
    double last_vz_enu_ = 0.0;
    bool   has_cmd_     = false;

    float  current_yaw_ned_ = 0.0f;
    float  target_yaw_ned_  = 0.0f;
    bool   yaw_locked_      = false;
    double yaw_lock_dist_   = 1.0;
    double yaw_rate_max_    = 0.5;
    bool   auto_offboard_   = false;

    // ★ takeoff 명령 수신 후 ARM+OFFBOARD 진입 가능
    bool   takeoff_requested_ = false;

    // 현재 드론 위치 (ENU) — takeoff path 생성용
    double cur_pos_enu_[3] = {0.0, 0.0, 0.0};
    bool   has_pos_         = false;

    rclcpp::Subscription<px4_msgs::msg::VehicleOdometry>::SharedPtr    odom_sub_;
    rclcpp::Subscription<px4_msgs::msg::VehicleStatus>::SharedPtr      status_sub_;
    rclcpp::Subscription<geometry_msgs::msg::Vector3Stamped>::SharedPtr cmd_vel_sub_;
    rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr            takeoff_sub_;
    rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr              land_sub_;

    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr              odom_pub_;
    rclcpp::Publisher<px4_msgs::msg::TrajectorySetpoint>::SharedPtr    setpoint_pub_;
    rclcpp::Publisher<px4_msgs::msg::OffboardControlMode>::SharedPtr   offboard_pub_;
    rclcpp::Publisher<px4_msgs::msg::VehicleCommand>::SharedPtr        command_pub_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr                  takeoff_path_pub_;

    rclcpp::TimerBase::SharedPtr offboard_timer_;
    std::unique_ptr<tf2_ros::TransformBroadcaster>       tf_broadcaster_;
    std::unique_ptr<tf2_ros::StaticTransformBroadcaster> static_tf_broadcaster_;

    void publish_static_map_to_odom()
    {
        geometry_msgs::msg::TransformStamped t;
        t.header.stamp    = (*get_clock()).now();
        t.header.frame_id = "map";
        t.child_frame_id  = "odom";
        t.transform.rotation.w = 1.0;
        (*static_tf_broadcaster_).sendTransform(t);
    }

    void publish_odom_to_baselink(
        const rclcpp::Time &stamp, double xe, double ye, double ze,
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
        (*tf_broadcaster_).sendTransform(t);
    }

    void status_callback(const px4_msgs::msg::VehicleStatus::SharedPtr msg)
    {
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 2000,
            "arming=%d, nav=%d", (*msg).arming_state, (*msg).nav_state);
        is_armed_    = ((*msg).arming_state == 2);
        is_offboard_ = ((*msg).nav_state == 14);
    }

    void odom_callback(const px4_msgs::msg::VehicleOdometry::SharedPtr msg)
    {
        auto now = (*get_clock()).now();
        double pe[3], ve[3];
        ned_to_enu((*msg).position[0], (*msg).position[1], (*msg).position[2],
                   pe[0], pe[1], pe[2]);
        ned_to_enu((*msg).velocity[0], (*msg).velocity[1], (*msg).velocity[2],
                   ve[0], ve[1], ve[2]);

        cur_pos_enu_[0] = pe[0];
        cur_pos_enu_[1] = pe[1];
        cur_pos_enu_[2] = pe[2];
        has_pos_ = true;

        tf2::Quaternion q_enu = ned_quat_to_enu((*msg).q[0], (*msg).q[1], (*msg).q[2], (*msg).q[3]);

        tf2::Matrix3x3 m(tf2::Quaternion((*msg).q[1], (*msg).q[2], (*msg).q[3], (*msg).q[0]));
        double roll, pitch, yaw;
        m.getRPY(roll, pitch, yaw);
        current_yaw_ned_ = static_cast<float>(yaw);

        if (!yaw_initialized_) {
            target_yaw_ned_ = current_yaw_ned_;
            yaw_initialized_ = true;
        }

        nav_msgs::msg::Odometry odom_msg;
        odom_msg.header.stamp    = now;
        odom_msg.header.frame_id = "odom";
        odom_msg.child_frame_id  = "base_link";
        odom_msg.pose.pose.position.x  = pe[0];
        odom_msg.pose.pose.position.y  = pe[1];
        odom_msg.pose.pose.position.z  = pe[2];
        odom_msg.pose.pose.orientation = tf2::toMsg(q_enu);
        odom_msg.twist.twist.linear.x  = ve[0];
        odom_msg.twist.twist.linear.y  = ve[1];
        odom_msg.twist.twist.linear.z  = ve[2];
        (*odom_pub_).publish(odom_msg);
        publish_odom_to_baselink(now, pe[0], pe[1], pe[2], q_enu);
    }

    void cmd_vel_callback(const geometry_msgs::msg::Vector3Stamped::SharedPtr msg)
    {
        last_vx_enu_ = (*msg).vector.x;
        last_vy_enu_ = (*msg).vector.y;
        last_vz_enu_ = (*msg).vector.z;
        has_cmd_     = true;
        last_cmd_time_ = (*get_clock()).now();

        double vx_ned, vy_ned, vz_ned;
        enu_to_ned(last_vx_enu_, last_vy_enu_, last_vz_enu_,
                   vx_ned, vy_ned, vz_ned);

        double speed_xy = std::hypot(last_vx_enu_, last_vy_enu_);

        if (yaw_locked_) {
            if (speed_xy > 0.3) {
                yaw_locked_ = false;
            }
        } else {
            if (speed_xy < 0.1) {
                yaw_locked_ = true;
            }
        }

        if (!yaw_locked_) {
            double yaw_enu  = std::atan2(last_vy_enu_, last_vx_enu_);
            target_yaw_ned_ = enu_yaw_to_ned(yaw_enu);
        }

        publish_velocity_setpoint(vx_ned, vy_ned, vz_ned, target_yaw_ned_);
    }

    // ─────────────────────────────────────────────────────────────────
    //  ★ /cmd/takeoff 콜백 — 입력 고도로 이륙
    // ─────────────────────────────────────────────────────────────────
    void takeoff_callback(const std_msgs::msg::Float64::SharedPtr msg)
    {
        if (!has_pos_) {
            RCLCPP_WARN(get_logger(),
                "Takeoff requested but no odom yet. Ignoring.");
            return;
        }
        double target_alt = (*msg).data;
        if (target_alt < 0.3 || target_alt > 10.0) {
            RCLCPP_WARN(get_logger(),
                "Takeoff altitude %.2f out of safe range [0.3, 10.0]. Ignoring.",
                target_alt);
            return;
        }

        RCLCPP_INFO(get_logger(),
            "[CMD] Takeoff request: cur=(%.2f,%.2f,%.2f) → target z=%.2f",
            cur_pos_enu_[0], cur_pos_enu_[1], cur_pos_enu_[2], target_alt);

        // ARM + OFFBOARD 진입 트리거
        takeoff_requested_ = true;

        // ── 직선 takeoff path 발행 ────────────────────────────────────
        publish_vertical_path(cur_pos_enu_[2], target_alt);
    }

    // ─────────────────────────────────────────────────────────────────
    //  ★ /cmd/land 콜백 — 현재 xy 에서 z=0.1 까지 천천히 하강
    // ─────────────────────────────────────────────────────────────────
    void land_callback(const std_msgs::msg::Empty::SharedPtr /*msg*/)
    {
        if (!has_pos_) {
            RCLCPP_WARN(get_logger(),
                "Land requested but no odom yet. Ignoring.");
            return;
        }
        RCLCPP_INFO(get_logger(),
            "[CMD] Land request: cur=(%.2f,%.2f,%.2f) → z=0.1",
            cur_pos_enu_[0], cur_pos_enu_[1], cur_pos_enu_[2]);

        publish_vertical_path(cur_pos_enu_[2], 0.1);
    }

    // ─────────────────────────────────────────────────────────────────
    //  현재 xy 에서 (z_start → z_end) 의 직선 path 를 RRT* 토픽에 발행.
    //  trajectory_optimizer_node 가 이걸 받아서 부드러운 polynomial 로
    //  변환 → NMPC 가 추종 → 드론이 이륙/착륙.
    // ─────────────────────────────────────────────────────────────────
    void publish_vertical_path(double z_start, double z_end)
    {
        nav_msgs::msg::Path msg;
        msg.header.frame_id = "map";
        msg.header.stamp    = (*get_clock()).now();

        // 시작점과 끝점만 있으면 RRT* 형식과 호환.
        // (trajectory_optimizer 가 다운샘플하므로 점이 적어도 OK)
        const double x = cur_pos_enu_[0];
        const double y = cur_pos_enu_[1];

        // 일정 간격으로 dense 보간 (trajectory_optimizer 의 downsample 이
        // segment 수를 결정하므로 적당히 5-10 개 정도면 충분).
        const int n_pts = 8;
        for (int i = 0; i < n_pts; ++i) {
            double t = static_cast<double>(i) / (n_pts - 1);
            double z = z_start + t * (z_end - z_start);

            geometry_msgs::msg::PoseStamped ps;
            ps.header             = msg.header;
            ps.pose.position.x    = x;
            ps.pose.position.y    = y;
            ps.pose.position.z    = z;
            ps.pose.orientation.w = 1.0;
            msg.poses.push_back(ps);
        }
        (*takeoff_path_pub_).publish(msg);
    }

    void publish_velocity_setpoint(double vx, double vy, double vz, float yaw_ned)
    {
        px4_msgs::msg::TrajectorySetpoint sp;
        sp.timestamp   = (*get_clock()).now().nanoseconds() / 1000;
        sp.velocity[0] = static_cast<float>(vx);
        sp.velocity[1] = static_cast<float>(vy);
        sp.velocity[2] = static_cast<float>(vz);
        sp.yaw         = yaw_ned;
        sp.yawspeed    = std::numeric_limits<float>::quiet_NaN();

        sp.position[0]     = std::numeric_limits<float>::quiet_NaN();
        sp.position[1]     = std::numeric_limits<float>::quiet_NaN();
        sp.position[2]     = std::numeric_limits<float>::quiet_NaN();
        sp.acceleration[0] = std::numeric_limits<float>::quiet_NaN();
        sp.acceleration[1] = std::numeric_limits<float>::quiet_NaN();
        sp.acceleration[2] = std::numeric_limits<float>::quiet_NaN();

        (*setpoint_pub_).publish(sp);
    }

    void offboard_heartbeat()
    {
        px4_msgs::msg::OffboardControlMode ocm;
        ocm.timestamp    = (*get_clock()).now().nanoseconds() / 1000;
        ocm.position     = false;
        ocm.velocity     = true;
        ocm.acceleration = false;
        ocm.attitude     = false;
        ocm.body_rate    = false;
        (*offboard_pub_).publish(ocm);

        auto age = ((*get_clock()).now() - last_cmd_time_).seconds();
        if (!has_cmd_ || age > CMD_TIMEOUT_SEC) {
            publish_velocity_setpoint(0.0, 0.0, 0.0, target_yaw_ned_);
        }

        manage_offboard_and_arming();
    }

    void send_vehicle_command(uint16_t command, float p1=0.0f, float p2=0.0f)
    {
        px4_msgs::msg::VehicleCommand cmd;
        cmd.timestamp        = (*get_clock()).now().nanoseconds() / 1000;
        cmd.command          = command;
        cmd.param1           = p1;
        cmd.param2           = p2;
        cmd.target_system    = 1;
        cmd.target_component = 1;
        cmd.source_system    = 1;
        cmd.source_component = 1;
        cmd.from_external    = true;
        (*command_pub_).publish(cmd);
    }

    // ─────────────────────────────────────────────────────────────────
    //  ★ ARM / OFFBOARD 진입 :
    //    - auto_offboard=true   → 항상 진입 시도 (이전 동작)
    //    - auto_offboard=false  → /cmd/takeoff 받기 전에는 대기
    // ─────────────────────────────────────────────────────────────────
    void manage_offboard_and_arming()
    {
        // GUI 모드 : takeoff 요청 받기 전엔 안 들어감
        if (!auto_offboard_ && !takeoff_requested_) return;

        auto now = (*get_clock()).now();
        if (now - last_request_time_ < rclcpp::Duration::from_seconds(5.0)) return;

        if (!is_armed_) {
            send_vehicle_command(
                px4_msgs::msg::VehicleCommand::VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0f);
            RCLCPP_INFO(get_logger(), "Requesting Arming...");
            last_request_time_ = now;
        } else if (!is_offboard_) {
            send_vehicle_command(
                px4_msgs::msg::VehicleCommand::VEHICLE_CMD_DO_SET_MODE, 1.0f, 6.0f);
            RCLCPP_INFO(get_logger(), "Requesting Offboard...");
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