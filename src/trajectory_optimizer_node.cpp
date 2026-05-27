/**
 * trajectory_optimizer_node.cpp
 *
 *  RRT* 가 발행한 jagged waypoint path 를 받아서, 부드럽고 시간 매개화된
 *  trajectory 로 변환해 NMPC 에 넘긴다.
 *
 *  Pipeline:
 *      /global_planner/path (nav_msgs::Path, latched)
 *               │
 *               ▼   path_callback
 *      ┌────────────────────────────────────────────┐
 *      │  1. Downsample waypoints                   │  
 *      │     (RRT* 가 0.15m 간격으로 dense 보간했지만 │
 *      │      polynomial 의 segment 개수는 적게 두는 │
 *      │      게 부드럽고 빠름)                       │
 *      │  2. Time allocation                        │
 *      │     - Phase 1 : T_i = ||W_{i+1}-W_i|| / v  │
 *      │     - Phase 2 : Richter iterative          │
 *      │  3. Minimum-snap QP (CasADi)               │
 *      │     - 7 차 polynomial, axis 별 독립          │
 *      │     - boundary v=a=j=0, C^4 continuity      │
 *      │  4. Dense sample → nav_msgs::Path           │
 *      │     각 PoseStamped::header.stamp 가         │
 *      │     trajectory 시작점 기준 절대 시각          │
 *      └────────────────────────────────────────────┘
 *               │
 *               ▼
 *      /optimized_trajectory (nav_msgs::Path, latched)
 *
 *  Phase 구분 (param 'use_iterative_time_alloc' 로 제어):
 *      false (기본) : Phase 1 — fixed-time minimum-snap 만. 빠름 (5-30ms).
 *      true         : Phase 2 — Richter iterative (gradient descent on T).
 *                                k_T 가중치로 부드러움 ↔ 속도 trade-off.
 *                                느림 (50-300ms).
 *
 *  NMPC 측 변경 :
 *      path_topic 만 '/optimized_trajectory' 로 바꾸면 됨.
 *      reference 추출 로직은 stamp 기반으로 따로 패치 (nmpc_node.cpp).
 */

#include <rclcpp/rclcpp.hpp>
#include <nav_msgs/msg/path.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <std_msgs/msg/float64.hpp>

#include <casadi/casadi.hpp>

#include <vector>
#include <array>
#include <cmath>
#include <chrono>
#include <algorithm>

using casadi::Opti;
using casadi::DM;
using casadi::MX;
using casadi::Slice;

// ──────────────────────────────────────────────────────────────────────
//  PolynomialSegment : 한 segment 의 7 차 polynomial
//      x(t) = sum_{k=0}^{7} c_k * t^k     (t ∈ [0, T])
// ──────────────────────────────────────────────────────────────────────
struct PolynomialSegment {
    static constexpr int ORDER = 7;
    static constexpr int N_COEF = ORDER + 1;          // 8

    double T = 0.0;
    std::array<double, N_COEF> cx{};
    std::array<double, N_COEF> cy{};
    std::array<double, N_COEF> cz{};

    inline double eval_axis(const std::array<double, N_COEF>& c, double t) const
    {
        double acc = 0.0;
        double tk  = 1.0;
        for (int k = 0; k < N_COEF; ++k) { acc += c[k] * tk; tk *= t; }
        return acc;
    }
    inline std::array<double,3> eval(double t) const
    {
        return { eval_axis(cx,t), eval_axis(cy,t), eval_axis(cz,t) };
    }
    // d 차 미분 (d=1: vel, 2: accel ...)
    inline double eval_axis_d(const std::array<double, N_COEF>& c, double t, int d) const
    {
        double acc = 0.0, tk = 1.0;
        for (int k = d; k < N_COEF; ++k) {
            double coeff = c[k];
            for (int j = 0; j < d; ++j) coeff *= (k - j);
            acc += coeff * tk;
            tk  *= t;
        }
        return acc;
    }
    inline std::array<double,3> eval_d(double t, int d) const
    {
        return { eval_axis_d(cx,t,d), eval_axis_d(cy,t,d), eval_axis_d(cz,t,d) };
    }
};

// ──────────────────────────────────────────────────────────────────────
//  PolynomialTrajectory : segment 들의 시퀀스. 누적 시간으로 eval.
// ──────────────────────────────────────────────────────────────────────
struct PolynomialTrajectory {
    std::vector<PolynomialSegment> segs;
    std::vector<double> T_cum;    // segs[i] 끝 시각 (T_cum[0] = T_0, ...)

    void rebuild_cumulative()
    {
        T_cum.clear();
        T_cum.reserve(segs.size());
        double s = 0.0;
        for (auto& sg : segs) { s += sg.T; T_cum.push_back(s); }
    }

    double total_time() const { return T_cum.empty() ? 0.0 : T_cum.back(); }

    // 시각 t (∈ [0, total_time]) 에서 위치
    std::array<double,3> eval(double t) const
    {
        if (segs.empty()) return {0,0,0};
        if (t <= 0.0)         return segs.front().eval(0.0);
        if (t >= total_time())return segs.back().eval(segs.back().T);

        // upper_bound 로 segment 찾기
        auto it = std::upper_bound(T_cum.begin(), T_cum.end(), t);
        int  i  = static_cast<int>(it - T_cum.begin());
        double t_local = t - (i == 0 ? 0.0 : T_cum[i-1]);
        return segs[i].eval(t_local);
    }
    std::array<double,3> eval_d(double t, int d) const
    {
        if (segs.empty()) return {0,0,0};
        double tt = std::clamp(t, 0.0, total_time());
        auto it = std::upper_bound(T_cum.begin(), T_cum.end(), tt);
        int  i  = static_cast<int>(it - T_cum.begin());
        if (i >= (int)segs.size()) i = segs.size() - 1;
        double t_local = tt - (i == 0 ? 0.0 : T_cum[i-1]);
        return segs[i].eval_d(t_local, d);
    }
};

// ──────────────────────────────────────────────────────────────────────
//  Minimum-Snap QP 풀이 (axis 별 독립)
//
//  변수 :  c_{i, k} for i=0..M-1, k=0..7      (M = segment 수)
//  비용 :  ∫_0^T_i (d^4 x / dt^4)^2 dt
//          = c^T Q(T_i) c    Hessian 닫힌 형태
//  등식 :
//      - 시작/끝 boundary :  x(0)=W_0, v(0)=a(0)=j(0)=0
//                             x(T_M-1)=W_M, v=a=j=0
//      - waypoint 통과    :  x_i(0) = W_i, x_i(T_i) = W_{i+1}
//      - C^4 연속         :  i=1..M-1 에서 v,a,j,snap 의 양쪽 segment 일치
//
//  CasADi Opti 의 quadratic 으로 구성하고 ipopt 으로 풀면 안정적.
//  axis (x,y,z) 별 독립이지만, 코드 단순화를 위해 한 번에 3 axis 같이 설정.
// ──────────────────────────────────────────────────────────────────────
static bool solve_min_snap(const std::vector<std::array<double,3>>& W,
                           const std::vector<double>& T_seg,
                           PolynomialTrajectory& out_traj,
                           std::string& err)
{
    const int M = (int)T_seg.size();
    if ((int)W.size() != M + 1 || M < 1) {
        err = "invalid waypoint/segment count";
        return false;
    }

    Opti opti;

    // 변수: c[axis][segment][k]    (3 * M * 8)
    std::vector<std::vector<MX>> c(3);
    for (int a = 0; a < 3; ++a) {
        c[a].reserve(M);
        for (int i = 0; i < M; ++i) c[a].push_back(opti.variable(8));
    }

    auto pow_t = [](double t, int k) {
        double r = 1.0;
        for (int j = 0; j < k; ++j) r *= t;
        return r;
    };

    // x(t) = Σ c_k t^k  → MX 식 (axis a, segment i, time t, derivative d)
    auto poly = [&](int a, int i, double t, int d) -> MX {
        MX acc = MX::zeros(1);
        for (int k = d; k < 8; ++k) {
            double coeff = 1.0;
            for (int j = 0; j < d; ++j) coeff *= (k - j);
            acc += c[a][i](k) * (coeff * pow_t(t, k - d));
        }
        return acc;
    };

    // ── 비용 : snap (4차 미분) 의 적분.
    //     ∫_0^T (d^4 x/dt^4)^2 dt
    //     d^4 x = Σ_{k=4..7} c_k * k(k-1)(k-2)(k-3) * t^{k-4}
    //     적분 = c^T Q c, Q[k][m] = k!/(k-4)! * m!/(m-4)! * T^{k+m-7} / (k+m-7)
    //     for k,m ∈ {4,5,6,7}
    MX J = MX::zeros(1);
    auto fact_drop = [](int k, int d) {
        double r = 1.0;
        for (int j = 0; j < d; ++j) r *= (k - j);
        return r;
    };
    for (int a = 0; a < 3; ++a) {
        for (int i = 0; i < M; ++i) {
            const double Ti = T_seg[i];
            MX Ji = MX::zeros(1);
            for (int k = 4; k <= 7; ++k) {
                for (int m = 4; m <= 7; ++m) {
                    double coef =
                        fact_drop(k, 4) * fact_drop(m, 4)
                        * pow_t(Ti, k + m - 7) / (double)(k + m - 7);
                    Ji += c[a][i](k) * c[a][i](m) * coef;
                }
            }
            J += Ji;
        }
    }
    opti.minimize(J);

    // ── 등식 : waypoint 통과 (시작/끝)
    for (int a = 0; a < 3; ++a) {
        // 시작
        opti.subject_to(poly(a, 0, 0.0, 0) == W[0][a]);
        opti.subject_to(poly(a, 0, 0.0, 1) == 0.0);
        opti.subject_to(poly(a, 0, 0.0, 2) == 0.0);
        opti.subject_to(poly(a, 0, 0.0, 3) == 0.0);

        // 끝
        opti.subject_to(poly(a, M - 1, T_seg[M - 1], 0) == W[M][a]);
        opti.subject_to(poly(a, M - 1, T_seg[M - 1], 1) == 0.0);
        opti.subject_to(poly(a, M - 1, T_seg[M - 1], 2) == 0.0);
        opti.subject_to(poly(a, M - 1, T_seg[M - 1], 3) == 0.0);

        // 중간 waypoint : 양쪽 segment 가 같은 점 통과
        for (int i = 0; i < M - 1; ++i) {
            opti.subject_to(poly(a, i,     T_seg[i], 0) == W[i + 1][a]);
            opti.subject_to(poly(a, i + 1, 0.0,      0) == W[i + 1][a]);
        }

        // C^4 연속 : v, a, j, snap continuity at internal nodes
        for (int i = 0; i < M - 1; ++i) {
            for (int d = 1; d <= 4; ++d) {
                opti.subject_to(
                    poly(a, i, T_seg[i], d) == poly(a, i + 1, 0.0, d));
            }
        }
    }

    // ── solver options
    casadi::Dict ipopt_opts;
    ipopt_opts["print_level"] = 0;
    ipopt_opts["max_iter"]    = 200;
    ipopt_opts["tol"]         = 1e-7;
    casadi::Dict solver_opts;
    solver_opts["print_time"] = false;
    solver_opts["ipopt"]      = ipopt_opts;
    opti.solver("ipopt", solver_opts);

    try {
        auto sol = opti.solve();
        out_traj.segs.resize(M);
        for (int i = 0; i < M; ++i) {
            out_traj.segs[i].T = T_seg[i];
            for (int k = 0; k < 8; ++k) {
                out_traj.segs[i].cx[k] = (double)sol.value(c[0][i](k));
                out_traj.segs[i].cy[k] = (double)sol.value(c[1][i](k));
                out_traj.segs[i].cz[k] = (double)sol.value(c[2][i](k));
            }
        }
        out_traj.rebuild_cumulative();
        return true;
    } catch (std::exception& e) {
        err = e.what();
        return false;
    }
}

// ──────────────────────────────────────────────────────────────────────
//  Trajectory cost (Richter 식 평가용) :  J_T = J_snap + k_T * Σ T_i
// ──────────────────────────────────────────────────────────────────────
static double trajectory_cost(const PolynomialTrajectory& traj, double k_T)
{
    // J_snap 적분 = analytic (위 Q matrix 와 동일 패턴)
    double Jsnap = 0.0;
    auto fact_drop = [](int k, int d) {
        double r = 1.0;
        for (int j = 0; j < d; ++j) r *= (k - j);
        return r;
    };
    for (auto& sg : traj.segs) {
        const double Ti = sg.T;
        const std::array<double, 8>* axes[3] = { &sg.cx, &sg.cy, &sg.cz };
        for (int a = 0; a < 3; ++a) {
            const auto& c = *axes[a];
            for (int k = 4; k <= 7; ++k) {
                for (int m = 4; m <= 7; ++m) {
                    double tpow = 1.0;
                    for (int j = 0; j < k + m - 7; ++j) tpow *= Ti;
                    double coef =
                        fact_drop(k, 4) * fact_drop(m, 4)
                        * tpow / (double)(k + m - 7);
                    Jsnap += c[k] * c[m] * coef;
                }
            }
        }
    }
    double Tsum = traj.total_time();
    return Jsnap + k_T * Tsum;
}


// ══════════════════════════════════════════════════════════════════════
//  ROS 2 노드
// ══════════════════════════════════════════════════════════════════════
class TrajectoryOptimizerNode : public rclcpp::Node
{
public:
    TrajectoryOptimizerNode() : Node("trajectory_optimizer_node")
    {
        // ── 파라미터 ──────────────────────────────────────────────────
        declare_parameter("input_path_topic",  std::string("/global_planner/path"));
        declare_parameter("output_path_topic", std::string("/optimized_trajectory"));
        declare_parameter("frame_id",          std::string("map"));

        // 다운샘플 : RRT* 0.15m 보간된 waypoint 를 N 개로 줄여서 segment 수 제어.
        // segment 수 너무 많으면 최적화 오래 걸리고, 너무 적으면 형상 단순화 심함.
        declare_parameter("downsample_n",      12);

        // 시간 할당
        declare_parameter("v_avg",             0.8);   // 거리/속도 비례
        declare_parameter("seg_T_min",         0.3);   // 너무 짧은 segment 방지
        declare_parameter("use_iterative_time_alloc", false);
        declare_parameter("k_T",               5.0);   // Richter J_T = J_snap + k_T * ΣT
        declare_parameter("max_iter_outer",    20);
        declare_parameter("dT_step",           0.05);  // numerical gradient step
        declare_parameter("alpha_init",        0.5);   // T_i 업데이트 step size
        declare_parameter("alpha_decay",       0.7);   // 위반 시 step 줄임
        declare_parameter("max_vel",           2.0);
        declare_parameter("max_accel",         3.0);

        // 출력 sample rate
        declare_parameter("sample_rate_hz",    50.0);

        in_topic_   = get_parameter("input_path_topic").as_string();
        out_topic_  = get_parameter("output_path_topic").as_string();
        frame_id_   = get_parameter("frame_id").as_string();
        downsample_n_ = get_parameter("downsample_n").as_int();
        v_avg_      = get_parameter("v_avg").as_double();
        seg_T_min_  = get_parameter("seg_T_min").as_double();
        use_iter_   = get_parameter("use_iterative_time_alloc").as_bool();
        k_T_        = get_parameter("k_T").as_double();
        max_iter_outer_ = get_parameter("max_iter_outer").as_int();
        dT_step_    = get_parameter("dT_step").as_double();
        alpha_init_ = get_parameter("alpha_init").as_double();
        alpha_decay_= get_parameter("alpha_decay").as_double();
        max_vel_    = get_parameter("max_vel").as_double();
        max_accel_  = get_parameter("max_accel").as_double();
        sample_rate_= get_parameter("sample_rate_hz").as_double();

        // ── ROS I/O ───────────────────────────────────────────────────
        // RRT* 가 latched (TRANSIENT_LOCAL) 으로 발행 → 동일 QoS 로 구독.
        rclcpp::QoS in_qos(rclcpp::KeepLast(1));
        in_qos.transient_local();
        in_qos.reliable();
        path_sub_ = create_subscription<nav_msgs::msg::Path>(
            in_topic_, in_qos,
            std::bind(&TrajectoryOptimizerNode::path_callback,
                      this, std::placeholders::_1));

        // 출력도 latched : 늦게 켜진 NMPC 도 마지막 trajectory 받음
        rclcpp::QoS out_qos(rclcpp::KeepLast(1));
        out_qos.transient_local();
        out_qos.reliable();
        traj_pub_ = create_publisher<nav_msgs::msg::Path>(out_topic_, out_qos);

        solve_time_pub_ = create_publisher<std_msgs::msg::Float64>(
            "/trajectory_optimizer/solve_time_ms", 10);

        RCLCPP_INFO(get_logger(),
            "trajectory_optimizer started.\n"
            "  in   = %s\n"
            "  out  = %s\n"
            "  downsample_n=%d  v_avg=%.2f  seg_T_min=%.2f\n"
            "  iterative=%s  k_T=%.2f  max_iter_outer=%d\n"
            "  vel/accel max = %.2f / %.2f  sample=%.1fHz",
            in_topic_.c_str(), out_topic_.c_str(),
            downsample_n_, v_avg_, seg_T_min_,
            use_iter_ ? "true" : "false", k_T_, max_iter_outer_,
            max_vel_, max_accel_, sample_rate_);
    }

private:
    // 파라미터
    std::string in_topic_, out_topic_, frame_id_;
    int    downsample_n_;
    double v_avg_, seg_T_min_;
    bool   use_iter_;
    double k_T_;
    int    max_iter_outer_;
    double dT_step_, alpha_init_, alpha_decay_;
    double max_vel_, max_accel_;
    double sample_rate_;

    // ROS
    rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr   path_sub_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr      traj_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr   solve_time_pub_;

    // 중복 처리 방지 (RRT* 가 latched 로 같은 path 를 republish 할 때)
    size_t last_path_size_   = 0;
    double last_path_first_x_ = std::numeric_limits<double>::quiet_NaN();
    double last_path_last_x_  = std::numeric_limits<double>::quiet_NaN();

    // ─────────────────────────────────────────────────────────────────
    void path_callback(const nav_msgs::msg::Path::SharedPtr msg)
    {
        const auto& poses = msg->poses;
        if (poses.size() < 2) return;

        // 같은 path 인지 빠른 중복 체크
        double fx = poses.front().pose.position.x;
        double lx = poses.back ().pose.position.x;
        if (poses.size() == last_path_size_ &&
            std::abs(fx - last_path_first_x_) < 1e-6 &&
            std::abs(lx - last_path_last_x_)  < 1e-6) {
            return;
        }
        last_path_size_    = poses.size();
        last_path_first_x_ = fx;
        last_path_last_x_  = lx;

        // 1) waypoint 추출
        std::vector<std::array<double,3>> raw;
        raw.reserve(poses.size());
        for (auto& ps : poses) {
            raw.push_back({ ps.pose.position.x,
                            ps.pose.position.y,
                            ps.pose.position.z });
        }

        // 2) 균일 다운샘플 → segment 수 = downsample_n_-1
        auto W = downsample_uniform(raw, downsample_n_);
        if (W.size() < 2) return;

        // 3) 초기 시간 할당 (거리/평균속도)
        std::vector<double> T_seg = init_time_alloc(W);

        auto t_start = std::chrono::steady_clock::now();

        // 4) Phase 1 또는 Phase 2 풀이
        PolynomialTrajectory traj;
        std::string err;
        bool ok = false;
        if (!use_iter_) {
            ok = solve_phase1(W, T_seg, traj, err);
        } else {
            ok = solve_phase2_richter(W, T_seg, traj, err);
        }

        auto t_end = std::chrono::steady_clock::now();
        double solve_ms = std::chrono::duration<double, std::milli>(
                              t_end - t_start).count();

        std_msgs::msg::Float64 sm;
        sm.data = solve_ms;
        solve_time_pub_->publish(sm);

        if (!ok) {
            RCLCPP_WARN(get_logger(),
                "QP failed (%s). Falling back to raw RRT* path.", err.c_str());
            // fallback : RRT* path 그대로 stamp 만 시간 매개화해서 publish
            publish_fallback(*msg);
            return;
        }

        RCLCPP_INFO(get_logger(),
            "trajectory optimized: %d waypoints → %d segments, T_total=%.2fs, solve=%.1fms",
            (int)W.size(), (int)traj.segs.size(), traj.total_time(), solve_ms);

        // 5) Dense sample → nav_msgs::Path
        auto out = sample_to_path(traj, msg->header.stamp);
        traj_pub_->publish(out);
    }

    // ─────────────────────────────────────────────────────────────────
    //  균일 다운샘플 : 입력 N 개 중 n_target 개를 골라서 W_0 ... W_{n_target-1}
    //  - 시작/끝 항상 포함
    //  - 중간은 인덱스 균등 분할
    // ─────────────────────────────────────────────────────────────────
    std::vector<std::array<double,3>>
    downsample_uniform(const std::vector<std::array<double,3>>& raw, int n_target)
    {
        const int N = (int)raw.size();
        if (n_target >= N) return raw;
        if (n_target < 2) return {raw.front(), raw.back()};

        std::vector<std::array<double,3>> out;
        out.reserve(n_target);
        for (int i = 0; i < n_target; ++i) {
            // i=0 → idx=0, i=n-1 → idx=N-1, 중간 균등
            int idx = (int)std::round(
                (double)i * (double)(N - 1) / (double)(n_target - 1));
            idx = std::clamp(idx, 0, N - 1);
            out.push_back(raw[idx]);
        }
        return out;
    }

    // ─────────────────────────────────────────────────────────────────
    //  초기 시간 할당 : T_i = max(seg_T_min, ||W_{i+1}-W_i|| / v_avg)
    // ─────────────────────────────────────────────────────────────────
    std::vector<double>
    init_time_alloc(const std::vector<std::array<double,3>>& W)
    {
        const int M = (int)W.size() - 1;
        std::vector<double> T(M);
        for (int i = 0; i < M; ++i) {
            double dx = W[i+1][0] - W[i][0];
            double dy = W[i+1][1] - W[i][1];
            double dz = W[i+1][2] - W[i][2];
            double d  = std::sqrt(dx*dx + dy*dy + dz*dz);
            T[i] = std::max(seg_T_min_, d / std::max(0.1, v_avg_));
        }
        return T;
    }

    // ─────────────────────────────────────────────────────────────────
    //  Phase 1 : Fixed-time minimum-snap. 한 번 풀고 끝.
    //  단, 풀고 나서 max_vel/max_accel 위반 검사 — 위반시 모든 T_i 비례 증가
    //  후 한 번 더 풀이 (간단한 1 회 보정).
    // ─────────────────────────────────────────────────────────────────
    bool solve_phase1(const std::vector<std::array<double,3>>& W,
                      std::vector<double>& T_seg,
                      PolynomialTrajectory& traj,
                      std::string& err)
    {
        if (!solve_min_snap(W, T_seg, traj, err)) return false;

        // dynamic feasibility 검사
        double scale = compute_scale_for_feasibility(traj);
        if (scale > 1.001) {
            for (auto& t : T_seg) t *= scale;
            RCLCPP_INFO(get_logger(),
                "Phase1: scaling T by %.3f for dynamic feasibility.", scale);
            traj.segs.clear();
            return solve_min_snap(W, T_seg, traj, err);
        }
        return true;
    }

    // ─────────────────────────────────────────────────────────────────
    //  Phase 2 : Richter iterative time allocation (gradient descent on T)
    //  J_T = J_snap(p*(T), T) + k_T * Σ T_i
    //
    //  Outer loop :
    //    (a) inner : solve_min_snap(W, T) → traj
    //    (b) cost  : J = trajectory_cost(traj, k_T)
    //    (c) numerical gradient : ∂J/∂T_i ← finite difference
    //    (d) update : T_i ← T_i - α · ∂J/∂T_i
    //    (e) clamp : T_i ≥ seg_T_min
    //    (f) feasibility : max_vel/accel 위반시 T 전체 scale up
    //
    //  수렴 기준 : ΔJ/J < 1e-3 또는 max_iter 초과
    // ─────────────────────────────────────────────────────────────────
    bool solve_phase2_richter(const std::vector<std::array<double,3>>& W,
                              std::vector<double>& T_seg,
                              PolynomialTrajectory& traj,
                              std::string& err)
    {
        if (!solve_min_snap(W, T_seg, traj, err)) return false;
        double J = trajectory_cost(traj, k_T_);

        const int M = (int)T_seg.size();
        double alpha = alpha_init_;

        for (int iter = 0; iter < max_iter_outer_; ++iter) {

            // numerical gradient (forward diff)
            std::vector<double> grad(M);
            for (int i = 0; i < M; ++i) {
                std::vector<double> Tp = T_seg;
                Tp[i] += dT_step_;
                PolynomialTrajectory tj_p;
                std::string e2;
                if (!solve_min_snap(W, Tp, tj_p, e2)) {
                    grad[i] = 0.0;
                    continue;
                }
                double Jp = trajectory_cost(tj_p, k_T_);
                grad[i] = (Jp - J) / dT_step_;
            }

            // step
            std::vector<double> Tn = T_seg;
            for (int i = 0; i < M; ++i) {
                Tn[i] = std::max(seg_T_min_, T_seg[i] - alpha * grad[i]);
            }

            // try
            PolynomialTrajectory tj_n;
            std::string e3;
            if (!solve_min_snap(W, Tn, tj_n, e3)) {
                alpha *= alpha_decay_;
                if (alpha < 1e-3) break;
                continue;
            }
            double Jn = trajectory_cost(tj_n, k_T_);

            if (Jn < J) {
                T_seg = Tn;
                traj  = tj_n;
                double rel = std::abs(J - Jn) / (std::abs(J) + 1e-9);
                J = Jn;
                if (rel < 1e-3) break;     // 수렴
            } else {
                alpha *= alpha_decay_;
                if (alpha < 1e-3) break;
            }
        }

        // 마지막 dynamic feasibility scale-up (한 번)
        double scale = compute_scale_for_feasibility(traj);
        if (scale > 1.001) {
            for (auto& t : T_seg) t *= scale;
            RCLCPP_INFO(get_logger(),
                "Phase2: final scale by %.3f for dynamic feasibility.", scale);
            traj.segs.clear();
            return solve_min_snap(W, T_seg, traj, err);
        }
        return true;
    }

    // ─────────────────────────────────────────────────────────────────
    //  trajectory dense sample → max |v|, |a| 측정 → max 위반 비율 반환
    //    scale > 1  : 위반, 모든 T 를 scale 배 늘려야 통과
    //    이론 : T 를 s 배 늘리면 v 는 1/s, a 는 1/s^2 배. 따라서
    //           v 위반 → s = max_v_actual / max_vel
    //           a 위반 → s = sqrt(max_a_actual / max_accel)
    //    둘 중 큰 것을 반환.
    // ─────────────────────────────────────────────────────────────────
    double compute_scale_for_feasibility(const PolynomialTrajectory& traj)
    {
        const double dt = 1.0 / sample_rate_;
        double v_max_seen = 0.0, a_max_seen = 0.0;
        for (double t = 0.0; t <= traj.total_time(); t += dt) {
            auto v = traj.eval_d(t, 1);
            auto a = traj.eval_d(t, 2);
            double sv = std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
            double sa = std::sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]);
            v_max_seen = std::max(v_max_seen, sv);
            a_max_seen = std::max(a_max_seen, sa);
        }
        double sv = (v_max_seen > max_vel_) ?
                    (v_max_seen / max_vel_) : 1.0;
        double sa = (a_max_seen > max_accel_) ?
                    std::sqrt(a_max_seen / max_accel_) : 1.0;
        return std::max(sv, sa);
    }

    // ─────────────────────────────────────────────────────────────────
    //  trajectory → dense sampled nav_msgs::Path
    //  각 PoseStamped::header.stamp = traj_start_stamp + (i / sample_rate)
    //  NMPC 가 t_now + k*DT 시점의 pose 를 binary search 로 찾을 수 있게.
    // ─────────────────────────────────────────────────────────────────
    nav_msgs::msg::Path
    sample_to_path(const PolynomialTrajectory& traj,
                   const builtin_interfaces::msg::Time& start_stamp)
    {
        nav_msgs::msg::Path msg;
        msg.header.frame_id = frame_id_;
        msg.header.stamp    = start_stamp;

        if (traj.segs.empty()) return msg;

        const double T = traj.total_time();
        const double dt = 1.0 / sample_rate_;
        int N = (int)std::ceil(T / dt) + 1;
        msg.poses.reserve(N);

        rclcpp::Time t0(start_stamp);

        for (int i = 0; i < N; ++i) {
            double t = std::min(T, i * dt);
            auto p = traj.eval(t);

            geometry_msgs::msg::PoseStamped ps;
            // 이 pose 의 절대 시각
            rclcpp::Time t_abs = t0 + rclcpp::Duration::from_seconds(t);
            ps.header.stamp    = t_abs;
            ps.header.frame_id = frame_id_;
            ps.pose.position.x = p[0];
            ps.pose.position.y = p[1];
            ps.pose.position.z = p[2];
            ps.pose.orientation.w = 1.0;
            msg.poses.push_back(ps);
        }
        return msg;
    }

    // ─────────────────────────────────────────────────────────────────
    //  fallback : QP 실패시 RRT* path 그대로 stamp 만 시간 매개화해서 발행.
    //  세그먼트별 거리/v_avg 로 누적 시각.
    // ─────────────────────────────────────────────────────────────────
    void publish_fallback(const nav_msgs::msg::Path& in)
    {
        nav_msgs::msg::Path out;
        out.header.frame_id = frame_id_;
        out.header.stamp    = in.header.stamp;

        rclcpp::Time t0(in.header.stamp);
        double t = 0.0;
        out.poses.reserve(in.poses.size());

        for (size_t i = 0; i < in.poses.size(); ++i) {
            geometry_msgs::msg::PoseStamped ps = in.poses[i];
            ps.header.frame_id = frame_id_;
            if (i > 0) {
                double dx = in.poses[i].pose.position.x
                          - in.poses[i-1].pose.position.x;
                double dy = in.poses[i].pose.position.y
                          - in.poses[i-1].pose.position.y;
                double dz = in.poses[i].pose.position.z
                          - in.poses[i-1].pose.position.z;
                t += std::sqrt(dx*dx + dy*dy + dz*dz)
                     / std::max(0.1, v_avg_);
            }
            ps.header.stamp = t0 + rclcpp::Duration::from_seconds(t);
            out.poses.push_back(ps);
        }
        traj_pub_->publish(out);
    }
};


int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<TrajectoryOptimizerNode>());
    rclcpp::shutdown();
    return 0;
}