/**
 * mpc_node.cpp
 *
 * 역할:
 *   순수 NMPC 제어기. ENU 좌표계만 사용, PX4/DDS 의존성 없음.
 *
 * 구독:
 *   /bridge/odom              (nav_msgs/Odometry,           ENU)
 *   /local_planner/planned_path (nav_msgs/Path,             ENU)
 *
 * 퍼블리시:
 *   /nmpc/cmd_accel           (geometry_msgs/Vector3Stamped, ENU)
 *   /nmpc/predicted_path      (nav_msgs/Path,                ENU)
 *   /nmpc/actual_path         (nav_msgs/Path,                ENU)
 *
 * 좌표계: 모두 ENU (map frame). PX4/NED 변환은 px4_bridge_node에서 처리.
 */

#include <rclcpp/rclcpp.hpp>

// ROS 표준 msgs
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/vector3_stamped.hpp>

// CasADi
#include <casadi/casadi.hpp>

#include <cmath>
#include <limits>
#include <vector>

using namespace std::chrono_literals;
using namespace casadi;

class MpcNode : public rclcpp::Node
{
public:
    MpcNode() : Node("mpc_node")
    {
        // ── 파라미터 선언 (ros2 param set 으로 런타임 튜닝 가능) ──
        this->declare_parameter("q_pos",    10.0); // 위치 추적 가중치
        this->declare_parameter("r_acc",     1.0); // 가속도 입력 가중치
        this->declare_parameter("n_horizon", 20);  // 예측 호라이즌
        this->declare_parameter("dt",        0.05);// 제어 주기 [s]

        Q_pos_    = this->get_parameter("q_pos").as_double();
        R_acc_    = this->get_parameter("r_acc").as_double();
        N_HORIZON = this->get_parameter("n_horizon").as_int();
        DT        = this->get_parameter("dt").as_double();

        // ── Subscribers ──────────────────────────────────────────────
        // bridge 노드가 변환한 ENU odometry
        odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
            "/bridge/odom", 10,
            std::bind(&MpcNode::odom_callback, this, std::placeholders::_1));

        // 로컬 플래너에서 받는 경로 (ENU, map frame)
        path_sub_ = this->create_subscription<nav_msgs::msg::Path>(
            "/local_planner/planned_path", 10,
            std::bind(&MpcNode::path_callback, this, std::placeholders::_1));

        // ── Publishers ───────────────────────────────────────────────
        // 가속도 명령 (ENU) → bridge 노드가 NED로 변환해 PX4로 전송
        cmd_accel_pub_ = this->create_publisher<geometry_msgs::msg::Vector3Stamped>(
            "/nmpc/cmd_accel", 10);

        predicted_path_pub_ = this->create_publisher<nav_msgs::msg::Path>(
            "/nmpc/predicted_path", 10);

        actual_path_pub_ = this->create_publisher<nav_msgs::msg::Path>(
            "/nmpc/actual_path", 10);

        actual_path_msg_.header.frame_id = "map";

        setup_mpc();

        // 제어 루프 타이머 (DT 주기)
        int dt_ms = static_cast<int>(DT * 1000.0);
        control_timer_ = this->create_wall_timer(
            std::chrono::milliseconds(dt_ms),
            std::bind(&MpcNode::control_loop, this));

        RCLCPP_INFO(this->get_logger(),
            "✅ MPC Node started. horizon=%d, dt=%.3fs, Q=%.1f, R=%.1f",
            N_HORIZON, DT, Q_pos_, R_acc_);
    }

private:
    // ── MPC 파라미터 ────────────────────────────────────────────────
    int    N_HORIZON;
    double DT;
    double Q_pos_;
    double R_acc_;

    static constexpr int N_STATES   = 6; // [px, py, pz, vx, vy, vz] (ENU)
    static constexpr int N_CONTROLS = 3; // [ax, ay, az]              (ENU)

    // ── 상태 (ENU) ──────────────────────────────────────────────────
    double p_[3] = {0.0}; // 위치
    double v_[3] = {0.0}; // 속도
    bool   has_odom_ = false;

    nav_msgs::msg::Path current_path_;
    bool                has_path_ = false;

    casadi::DM  ref_traj_; // 참조 궤적 (3 x N_HORIZON+1), ENU
    nav_msgs::msg::Path actual_path_msg_;

    // ── CasADi ──────────────────────────────────────────────────────
    Opti opti_;
    MX   X_, U_, P_state_, P_ref_;

    // ── ROS 핸들 ────────────────────────────────────────────────────
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr  odom_sub_;
    rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr      path_sub_;
    rclcpp::Publisher<geometry_msgs::msg::Vector3Stamped>::SharedPtr cmd_accel_pub_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr         predicted_path_pub_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr         actual_path_pub_;
    rclcpp::TimerBase::SharedPtr                              control_timer_;

    // ================================================================
    // IPOPT MPC 초기화
    // ================================================================
    void setup_mpc()
    {
        opti_ = Opti();

        X_       = opti_.variable(N_STATES,   N_HORIZON + 1);
        U_       = opti_.variable(N_CONTROLS, N_HORIZON);
        P_state_ = opti_.parameter(N_STATES,  1);
        P_ref_   = opti_.parameter(3,         N_HORIZON + 1);

        ref_traj_ = DM::zeros(3, N_HORIZON + 1);

        // ── 목적 함수 ────────────────────────────────────────────────
        MX cost = 0;
        for (int k = 0; k < N_HORIZON; ++k) {
            MX pos_err = X_(Slice(0, 3), k) - P_ref_(Slice(), k);
            MX a_k     = U_(Slice(), k);
            cost += Q_pos_ * mtimes(pos_err.T(), pos_err); // 위치 추적
            cost += R_acc_ * mtimes(a_k.T(),     a_k);     // 입력 크기 억제
        }
        // Terminal cost
        MX pos_err_N = X_(Slice(0, 3), N_HORIZON) - P_ref_(Slice(), N_HORIZON);
        cost += Q_pos_ * mtimes(pos_err_N.T(), pos_err_N);
        opti_.minimize(cost);

        // ── Dynamics: 이중 적분기 (ENU 좌표계에서 동일하게 적용) ────
        for (int k = 0; k < N_HORIZON; ++k) {
            MX p_k = X_(Slice(0, 3), k);
            MX v_k = X_(Slice(3, 6), k);
            MX a_k = U_(Slice(), k);

            // p_{k+1} = p_k + v_k * dt + 0.5 * a_k * dt^2
            opti_.subject_to(
                X_(Slice(0, 3), k + 1) == p_k + v_k * DT + 0.5 * a_k * (DT * DT));
            // v_{k+1} = v_k + a_k * dt
            opti_.subject_to(
                X_(Slice(3, 6), k + 1) == v_k + a_k * DT);
        }

        // 초기 상태 구속
        opti_.subject_to(X_(Slice(), 0) == P_state_);

        // 가속도 제한 (±5 m/s²), 필요 시 활성화
        // opti_.subject_to(opti_.bounded(-5.0, U_, 5.0));

        // ── IPOPT 옵션 ───────────────────────────────────────────────
        Dict opts;
        opts["print_time"]        = false;
        opts["ipopt.print_level"] = 0;
        opts["ipopt.sb"]          = "yes";
        opts["ipopt.max_iter"]    = 100;
        opti_.solver("ipopt", opts);

        RCLCPP_INFO(this->get_logger(), "✅ MPC solver (IPOPT) initialized.");
    }

    // ================================================================
    // Odometry 콜백 (ENU, bridge 노드에서 변환된 값)
    // ================================================================
    void odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg)
    {
        p_[0] = msg->pose.pose.position.x;
        p_[1] = msg->pose.pose.position.y;
        p_[2] = msg->pose.pose.position.z;

        v_[0] = msg->twist.twist.linear.x;
        v_[1] = msg->twist.twist.linear.y;
        v_[2] = msg->twist.twist.linear.z;

        has_odom_ = true;

        // 실제 비행 궤적 시각화
        geometry_msgs::msg::PoseStamped pose;
        pose.header.stamp    = msg->header.stamp;
        pose.header.frame_id = "map";
        pose.pose            = msg->pose.pose;
        actual_path_msg_.header.stamp = msg->header.stamp;
        actual_path_msg_.poses.push_back(pose);
        actual_path_pub_->publish(actual_path_msg_);
    }

    // ================================================================
    // Path 콜백 (ENU, map frame)
    // ================================================================
    void path_callback(const nav_msgs::msg::Path::SharedPtr msg)
    {
        current_path_ = *msg;
        has_path_     = true;
    }

    // ================================================================
    // 현재 위치에서 가장 가까운 경로점으로부터 호라이즌 추출
    // ================================================================
    void extract_reference_horizon()
    {
        if (current_path_.poses.empty()) return;

        // 가장 가까운 경로점 탐색
        int    best_idx  = 0;
        double min_dist  = std::numeric_limits<double>::max();

        for (size_t i = 0; i < current_path_.poses.size(); ++i) {
            double dx = current_path_.poses[i].pose.position.x - p_[0];
            double dy = current_path_.poses[i].pose.position.y - p_[1];
            double dz = current_path_.poses[i].pose.position.z - p_[2];
            double d  = std::sqrt(dx*dx + dy*dy + dz*dz);
            if (d < min_dist) { min_dist = d; best_idx = static_cast<int>(i); }
        }

        // 호라이즌만큼 앞 경로점 추출 (경로 끝이면 마지막 점 유지)
        int path_size = static_cast<int>(current_path_.poses.size());
        for (int k = 0; k <= N_HORIZON; ++k) {
            int idx = std::min(best_idx + k, path_size - 1);
            ref_traj_(0, k) = current_path_.poses[idx].pose.position.x;
            ref_traj_(1, k) = current_path_.poses[idx].pose.position.y;
            ref_traj_(2, k) = current_path_.poses[idx].pose.position.z;
        }
    }

    // ================================================================
    // 메인 제어 루프
    // ================================================================
    void control_loop()
    {
        if (!has_odom_ || !has_path_) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 3000,
                "Waiting for odom and path...");
            return;
        }

        extract_reference_horizon();

        // MPC 파라미터 갱신
        DM x0 = DM::zeros(6, 1);
        x0(0) = p_[0]; x0(1) = p_[1]; x0(2) = p_[2];
        x0(3) = v_[0]; x0(4) = v_[1]; x0(5) = v_[2];

        opti_.set_value(P_state_, x0);
        opti_.set_value(P_ref_,   ref_traj_);

        try {
            OptiSol sol = opti_.solve();

            DM X_opt = sol.value(X_);
            DM U_opt = sol.value(U_);

            // Warm-start: 다음 루프 초기값으로 현재 해를 사용
            opti_.set_initial(X_, sol.value(X_));
            opti_.set_initial(U_, sol.value(U_));

            // ── 가속도 명령 퍼블리시 (ENU) ──────────────────────────
            // bridge 노드가 받아서 NED로 변환 후 PX4로 전송
            geometry_msgs::msg::Vector3Stamped cmd;
            cmd.header.stamp    = this->get_clock()->now();
            cmd.header.frame_id = "map";
            cmd.vector.x        = (double)U_opt(0, 0); // ax (ENU)
            cmd.vector.y        = (double)U_opt(1, 0); // ay (ENU)
            cmd.vector.z        = (double)U_opt(2, 0); // az (ENU)
            cmd_accel_pub_->publish(cmd);

            // ── 예측 궤적 시각화 (ENU, map frame) ───────────────────
            nav_msgs::msg::Path pred;
            pred.header.stamp    = this->get_clock()->now();
            pred.header.frame_id = "map";
            for (int k = 0; k <= N_HORIZON; ++k) {
                geometry_msgs::msg::PoseStamped ps;
                ps.header            = pred.header;
                ps.pose.position.x   = (double)X_opt(0, k);
                ps.pose.position.y   = (double)X_opt(1, k);
                ps.pose.position.z   = (double)X_opt(2, k);
                ps.pose.orientation.w = 1.0; // 방향 없음 (위치만 추적)
                pred.poses.push_back(ps);
            }
            predicted_path_pub_->publish(pred);

        } catch (const std::exception &e) {
            RCLCPP_WARN(this->get_logger(),
                "⚠️ IPOPT failed: %s → sending zero accel", e.what());

            // 솔버 실패 시 0 가속도 (bridge 노드가 hover로 처리)
            geometry_msgs::msg::Vector3Stamped cmd;
            cmd.header.stamp    = this->get_clock()->now();
            cmd.header.frame_id = "map";
            cmd.vector.x        = 0.0;
            cmd.vector.y        = 0.0;
            cmd.vector.z        = 0.0;
            cmd_accel_pub_->publish(cmd);
        }
    }
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<MpcNode>());
    rclcpp::shutdown();
    return 0;
}