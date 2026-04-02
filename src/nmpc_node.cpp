/**
 * nmpc_node.cpp
 *
 * 역할:
 * 순수 NMPC 제어기. ENU 좌표계만 사용, PX4/DDS 의존성 없음.
 * [ESDF 연동] nvblox DistanceMapSlice 구독 → 실제 d0/grad0 주입
 *
 * ESDF 연동 흐름:
 *   nvblox_node → /nvblox_node/map_slice (DistanceMapSlice, 2D ESDF)
 *              → query_esdf(x, y) → d0, grad0
 *              → opti_.set_value(P_d0_, ...) → MPC 비용함수
 */

#include <rclcpp/rclcpp.hpp>

// ROS 표준 msgs
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/vector3_stamped.hpp>

// nvblox ESDF 슬라이스 메시지
#include <nvblox_msgs/msg/distance_map_slice.hpp>

// CasADi
#include <casadi/casadi.hpp>

#include <cmath>
#include <limits>
#include <vector>
#include <mutex>

using namespace std::chrono_literals;
using namespace casadi;

// ====================================================================
// ESDF 슬라이스 쿼리 헬퍼 구조체
// ====================================================================
struct EsdfQuery {
    float distance; // 장애물까지의 거리 (m), 음수 = 장애물 내부
    float grad_x;   // 거리 그래디언트 x (밀어내는 방향)
    float grad_y;   // 거리 그래디언트 y
};

// ====================================================================
class MpcNode : public rclcpp::Node
{
public:
    MpcNode() : Node("mpc_node")
    {
        // ── 파라미터 선언 ──────────────────────────────────────────────
        this->declare_parameter("q_pos",    10.0);
        this->declare_parameter("r_acc",     1.0);
        this->declare_parameter("w_obs",    50.0); // 장애물 회피 가중치
        this->declare_parameter("r_obs",     0.5); // 안전 반경 (m)
        this->declare_parameter("n_horizon", 20);
        this->declare_parameter("dt",        0.05);

        Q_pos_    = this->get_parameter("q_pos").as_double();
        R_acc_    = this->get_parameter("r_acc").as_double();
        W_obs_    = this->get_parameter("w_obs").as_double();
        R_obs_    = this->get_parameter("r_obs").as_double();
        N_HORIZON = this->get_parameter("n_horizon").as_int();
        DT        = this->get_parameter("dt").as_double();

        // ── Subscribers ───────────────────────────────────────────────
        odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
            "/bridge/odom", 10,
            std::bind(&MpcNode::odom_callback, this, std::placeholders::_1));

        path_sub_ = this->create_subscription<nav_msgs::msg::Path>(
            "/local_planner/planned_path", 10,
            std::bind(&MpcNode::path_callback, this, std::placeholders::_1));

        // [ESDF] nvblox DistanceMapSlice 구독 (static_map_slice 사용)
        esdf_sub_ = this->create_subscription<nvblox_msgs::msg::DistanceMapSlice>(
            "/nvblox_node/static_map_slice", 
            rclcpp::QoS(1).best_effort(),
            std::bind(&MpcNode::esdf_callback, this, std::placeholders::_1));

        // ── Publishers ────────────────────────────────────────────────
        cmd_accel_pub_ = this->create_publisher<geometry_msgs::msg::Vector3Stamped>(
            "/nmpc/cmd_accel", 10);

        predicted_path_pub_ = this->create_publisher<nav_msgs::msg::Path>(
            "/nmpc/predicted_path", 10);

        actual_path_pub_ = this->create_publisher<nav_msgs::msg::Path>(
            "/nmpc/actual_path", 10);

        actual_path_msg_.header.frame_id = "map";

        setup_mpc();

        int dt_ms = static_cast<int>(DT * 1000.0);
        control_timer_ = this->create_wall_timer(
            std::chrono::milliseconds(dt_ms),
            std::bind(&MpcNode::control_loop, this));

        RCLCPP_INFO(this->get_logger(),
            "✅ MPC Node started (ESDF Enabled). horizon=%d, dt=%.3fs, "
            "Q=%.1f, R=%.1f, W_obs=%.1f, R_obs=%.2f",
            N_HORIZON, DT, Q_pos_, R_acc_, W_obs_, R_obs_);
    }

private:
    // ── MPC 파라미터 ────────────────────────────────────────────────
    int    N_HORIZON;
    double DT;
    double Q_pos_;
    double R_acc_;
    double W_obs_;
    double R_obs_;

    static constexpr int N_STATES   = 6; // [px, py, pz, vx, vy, vz]
    static constexpr int N_CONTROLS = 3; // [ax, ay, az]

    // ── 드론 상태 (ENU) ──────────────────────────────────────────────
    double p_[3] = {0.0};
    double v_[3] = {0.0};
    bool   has_odom_ = false;

    nav_msgs::msg::Path current_path_;
    bool                has_path_ = false;

    casadi::DM ref_traj_; // 참조 궤적 (3 x N_HORIZON+1)
    casadi::DM prev_X_;   // warm-start 및 선형화 기준점
    nav_msgs::msg::Path actual_path_msg_;

    // ── [ESDF] nvblox 슬라이스 데이터 ────────────────────────────────
    nvblox_msgs::msg::DistanceMapSlice::SharedPtr esdf_slice_;
    std::mutex esdf_mutex_;
    bool has_esdf_ = false;

    // ── CasADi ───────────────────────────────────────────────────────
    Opti opti_;
    MX   X_, U_, P_state_, P_ref_;
    MX   P_guess_, P_d0_, P_grad0_;

    // ── ROS 핸들 ─────────────────────────────────────────────────────
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr            odom_sub_;
    rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr                path_sub_;
    rclcpp::Subscription<nvblox_msgs::msg::DistanceMapSlice>::SharedPtr esdf_sub_;
    rclcpp::Publisher<geometry_msgs::msg::Vector3Stamped>::SharedPtr    cmd_accel_pub_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr                   predicted_path_pub_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr                   actual_path_pub_;
    rclcpp::TimerBase::SharedPtr                                        control_timer_;

    // ================================================================
    // MPC 초기화
    // ================================================================
    void setup_mpc()
    {
        opti_ = Opti();

        X_       = opti_.variable(N_STATES,   N_HORIZON + 1);
        U_       = opti_.variable(N_CONTROLS, N_HORIZON);

        P_state_ = opti_.parameter(N_STATES,  1);
        P_ref_   = opti_.parameter(3,         N_HORIZON + 1);

        // ESDF 파라미터
        P_guess_ = opti_.parameter(3, N_HORIZON + 1); // 선형화 기준 위치
        P_d0_    = opti_.parameter(1, N_HORIZON + 1); // 기준 위치에서의 거리
        P_grad0_ = opti_.parameter(3, N_HORIZON + 1); // 기준 위치에서의 그래디언트

        ref_traj_ = DM::zeros(3, N_HORIZON + 1);
        prev_X_   = DM::zeros(N_STATES, N_HORIZON + 1);

        // ── 목적 함수 ─────────────────────────────────────────────────
        MX cost = 0;
        for (int k = 0; k < N_HORIZON; ++k) {
            MX p_k     = X_(Slice(0, 3), k);
            MX pos_err = p_k - P_ref_(Slice(), k);
            MX a_k     = U_(Slice(), k);

            // 위치 추적 비용
            cost += Q_pos_ * mtimes(pos_err.T(), pos_err);
            // 입력 크기 억제
            cost += R_acc_ * mtimes(a_k.T(), a_k);

            // ── ESDF 장애물 회피 비용 (1차 테일러 전개) ───────────────
            // d_approx(p) ≈ d0 + ∇d0^T · (p - p_guess)
            // penalty = max(0, r_obs - d_approx)^3 → 안전반경 침범 시 급격한 페널티
            MX p_guess_k = P_guess_(Slice(), k);
            MX d0_k      = P_d0_(0, k);
            MX grad0_k   = P_grad0_(Slice(), k);

            MX d_approx = d0_k + mtimes(grad0_k.T(), (p_k - p_guess_k));
            MX penalty  = fmax(0.0, R_obs_ - d_approx);
            cost += W_obs_ * pow(penalty, 3);
        }
        // Terminal cost (장애물 없음 - 계산량 절감)
        MX pos_err_N = X_(Slice(0, 3), N_HORIZON) - P_ref_(Slice(), N_HORIZON);
        cost += Q_pos_ * mtimes(pos_err_N.T(), pos_err_N);

        opti_.minimize(cost);

        // ── 동역학 제약 (이중 적분기) ─────────────────────────────────
        for (int k = 0; k < N_HORIZON; ++k) {
            MX p_k = X_(Slice(0, 3), k);
            MX v_k = X_(Slice(3, 6), k);
            MX a_k = U_(Slice(), k);

            opti_.subject_to(
                X_(Slice(0, 3), k + 1) == p_k + v_k * DT + 0.5 * a_k * (DT * DT));
            opti_.subject_to(
                X_(Slice(3, 6), k + 1) == v_k + a_k * DT);
        }

        opti_.subject_to(X_(Slice(), 0) == P_state_);

        // 가속도 제한
        opti_.subject_to(opti_.bounded(-5.0, U_(0, Slice()), 5.0));
        opti_.subject_to(opti_.bounded(-5.0, U_(1, Slice()), 5.0));
        opti_.subject_to(opti_.bounded(-3.0, U_(2, Slice()), 3.0));

        // ── IPOPT 옵션 ────────────────────────────────────────────────
        Dict opts;
        opts["print_time"]        = false;
        opts["ipopt.print_level"] = 0;
        opts["ipopt.sb"]          = "yes";
        opts["ipopt.max_iter"]    = 100;
        opti_.solver("ipopt", opts);
    }

    // ================================================================
    // [ESDF] nvblox DistanceMapSlice 콜백
    // ================================================================
    void esdf_callback(const nvblox_msgs::msg::DistanceMapSlice::SharedPtr msg)
    {
        std::lock_guard<std::mutex> lock(esdf_mutex_);
        esdf_slice_ = msg;
        has_esdf_   = true;
    }

    // ================================================================
    // [ESDF] 슬라이스에서 (x, y) 위치의 거리 및 그래디언트 조회
    //
    // 반환:
    //   EsdfQuery.distance : 장애물까지의 거리 (m)
    //                        유효하지 않은 셀이면 fallback_dist 반환
    //   EsdfQuery.grad_x/y : 수치 중앙 차분으로 계산한 그래디언트
    //                        (단위벡터가 아님, 그대로 MPC 파라미터에 넣음)
    // ================================================================
    EsdfQuery query_esdf(float x, float y, float fallback_dist = 100.0f)
    {
        EsdfQuery result{fallback_dist, 0.0f, 0.0f};

        if (!esdf_slice_) return result;
        const auto &s = *esdf_slice_;

        // 월드 좌표 → 그리드 인덱스
        // origin: 슬라이스의 좌하단 모서리 (map frame)
        float res = s.resolution;
        if (res <= 0.0f) return result;

        auto world_to_idx = [&](float wx, float wy, int &ix, int &iy) -> bool {
            ix = static_cast<int>((wx - s.origin.x) / res);
            iy = static_cast<int>((wy - s.origin.y) / res);
            return (ix >= 0 && ix < static_cast<int>(s.width) &&
                    iy >= 0 && iy < static_cast<int>(s.height));
        };

        // 거리 조회 헬퍼 (범위 밖이면 fallback)
        auto get_dist = [&](int ix, int iy) -> float {
            if (ix < 0 || ix >= static_cast<int>(s.width) ||
                iy < 0 || iy >= static_cast<int>(s.height))
                return fallback_dist;
            float v = s.data[iy * s.width + ix];
            // nvblox: unknown_value(큰 양수) = 미관측 → fallback 처리
            if (v >= s.unknown_value * 0.9f) return fallback_dist;
            return v;
        };

        int cx, cy;
        if (!world_to_idx(x, y, cx, cy)) return result;

        // 중심 거리
        result.distance = get_dist(cx, cy);

        // 수치 그래디언트 (중앙 차분)
        float d_xp = get_dist(cx + 1, cy);
        float d_xm = get_dist(cx - 1, cy);
        float d_yp = get_dist(cx, cy + 1);
        float d_ym = get_dist(cx, cy - 1);

        result.grad_x = (d_xp - d_xm) / (2.0f * res);
        result.grad_y = (d_yp - d_ym) / (2.0f * res);

        return result;
    }

    // ================================================================
    // Odometry 콜백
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

        geometry_msgs::msg::PoseStamped pose;
        pose.header.stamp    = msg->header.stamp;
        pose.header.frame_id = "map";
        pose.pose            = msg->pose.pose;
        actual_path_msg_.header.stamp = msg->header.stamp;
        actual_path_msg_.poses.push_back(pose);
        actual_path_pub_->publish(actual_path_msg_);
    }

    // ================================================================
    // Path 콜백
    // ================================================================
    void path_callback(const nav_msgs::msg::Path::SharedPtr msg)
    {
        current_path_ = *msg;
        has_path_     = true;
    }

    // ================================================================
    // 참조 궤적 추출
    // ================================================================
    void extract_reference_horizon()
    {
        if (current_path_.poses.empty()) return;

        int    best_idx = 0;
        double min_dist = std::numeric_limits<double>::max();

        for (size_t i = 0; i < current_path_.poses.size(); ++i) {
            double dx = current_path_.poses[i].pose.position.x - p_[0];
            double dy = current_path_.poses[i].pose.position.y - p_[1];
            double dz = current_path_.poses[i].pose.position.z - p_[2];
            double d  = std::sqrt(dx*dx + dy*dy + dz*dz);
            if (d < min_dist) { min_dist = d; best_idx = static_cast<int>(i); }
        }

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

        // 1. 상태 및 레퍼런스 주입
        DM x0 = DM::zeros(6, 1);
        x0(0) = p_[0]; x0(1) = p_[1]; x0(2) = p_[2];
        x0(3) = v_[0]; x0(4) = v_[1]; x0(5) = v_[2];

        opti_.set_value(P_state_, x0);
        opti_.set_value(P_ref_,   ref_traj_);

        // 2. [ESDF] 각 호라이즌 포인트에서 거리 및 그래디언트 계산
        DM guess = DM::zeros(3, N_HORIZON + 1);
        DM d0    = DM::zeros(1, N_HORIZON + 1);
        DM grad0 = DM::zeros(3, N_HORIZON + 1);

        {
            std::lock_guard<std::mutex> lock(esdf_mutex_);

            for (int k = 0; k <= N_HORIZON; ++k) {
                // 선형화 기준점: 이전 루프의 예측 위치 (warm-start)
                float gx = static_cast<float>((double)prev_X_(0, k));
                float gy = static_cast<float>((double)prev_X_(1, k));
                float gz = static_cast<float>((double)prev_X_(2, k));

                guess(0, k) = gx;
                guess(1, k) = gy;
                guess(2, k) = gz;

                if (has_esdf_) {
                    // ESDF 슬라이스는 2D(x-y), z 방향은 그래디언트 0
                    EsdfQuery q = query_esdf(gx, gy);
                    d0(0, k)    = q.distance;
                    grad0(0, k) = q.grad_x;
                    grad0(1, k) = q.grad_y;
                    grad0(2, k) = 0.0; // 2D 슬라이스 → z 그래디언트 없음
                } else {
                    // ESDF 미수신 시: 안전 fallback (장애물 없음으로 가정)
                    d0(0, k)    = 100.0;
                    grad0(0, k) = 0.0;
                    grad0(1, k) = 0.0;
                    grad0(2, k) = 0.0;
                }
            }
        }

        opti_.set_value(P_guess_, guess);
        opti_.set_value(P_d0_,    d0);
        opti_.set_value(P_grad0_, grad0);

        if (!has_esdf_) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                "⚠️ ESDF not received yet — obstacle avoidance disabled");
        }

        // 3. MPC 풀기
        try {
            OptiSol sol = opti_.solve();

            DM X_opt = sol.value(X_);
            DM U_opt = sol.value(U_);

            // Warm-start 갱신
            opti_.set_initial(X_, X_opt);
            opti_.set_initial(U_, U_opt);
            prev_X_ = X_opt;

            // ── 가속도 명령 퍼블리시 (ENU) ──────────────────────────
            geometry_msgs::msg::Vector3Stamped cmd;
            cmd.header.stamp    = this->get_clock()->now();
            cmd.header.frame_id = "map";
            cmd.vector.x        = (double)U_opt(0, 0);
            cmd.vector.y        = (double)U_opt(1, 0);
            cmd.vector.z        = (double)U_opt(2, 0);
            cmd_accel_pub_->publish(cmd);

            // ── 예측 궤적 퍼블리시 ──────────────────────────────────
            nav_msgs::msg::Path pred;
            pred.header.stamp    = this->get_clock()->now();
            pred.header.frame_id = "map";
            for (int k = 0; k <= N_HORIZON; ++k) {
                geometry_msgs::msg::PoseStamped ps;
                ps.header             = pred.header;
                ps.pose.position.x    = (double)X_opt(0, k);
                ps.pose.position.y    = (double)X_opt(1, k);
                ps.pose.position.z    = (double)X_opt(2, k);
                ps.pose.orientation.w = 1.0;
                pred.poses.push_back(ps);
            }
            predicted_path_pub_->publish(pred);

        } catch (const std::exception &e) {
            RCLCPP_WARN(this->get_logger(),
                "⚠️ IPOPT failed: %s → sending zero accel", e.what());

            geometry_msgs::msg::Vector3Stamped cmd;
            cmd.header.stamp    = this->get_clock()->now();
            cmd.header.frame_id = "map";
            cmd.vector.x = 0.0;
            cmd.vector.y = 0.0;
            cmd.vector.z = 0.0;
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