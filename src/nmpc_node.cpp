// =============================================================================
//  nmpc_node.cpp  (3D ESDF pointcloud topic + dense grid + linearized APF)
//
//  설계 요약:
//   - nvblox 의 /nvblox_node/static_esdf_pointcloud (PointCloud2) 구독
//     · 각 점 = voxel 중심
//     · intensity (또는 distance/esdf) 채널 = ESDF distance [m]
//       부호 규약: 자유공간 +, 장애물 내부 -
//   - 콜백에서 점들을 dense 3D voxel grid 로 재구성
//   - NMPC control tick 은 캐시된 grid 에서 trilinear interp + 중앙차분
//     gradient 만 lookup → control rate 에 latency 영향 사실상 0
//   - APF: 선형화 ESDF (cuMotion 패턴)
//       d̂_k(x) ≈ d_k + g_k·(x - x_k^ws)
//       J_apf  = Σ_k active_k · q_apf · exp(-α (d̂_k - d_safe))
//
//  ★ 패치 1 : Position-Aligned Time-Based Reference
//     pure 시간 기반 lookup (t_k = t_now + k·DT) 은 드론이 reference 보다
//     뒤처지면 ref 가 도망가서 진동 발생. 해결 :
//       1) 드론 위치 p_ 와 가장 가까운 trajectory time t_align 찾음
//       2) [t_now - back_lim, t_now + fwd_lim] 으로 클램프
//       3) ref_traj_(:, k) = trajectory.eval(t_align + k*DT)
//
//  ★ 패치 2 : 2D-Slice-Friendly query_esdf
//     nvblox esdf_mode='2d' 면 발행되는 pointcloud 가 단일 z 평면. NMPC 가
//     이걸 3D voxel grid 로 재구성하면 Nz 가 1-3 정도로 매우 얇음. 기존
//     query_esdf 는 trilinear + z-stencil 을 요구해서 항상 fail → apf=0.
//     해결 : Nz < 5 면 "2D mode" 로 전환 (가장 가까운 valid z 평면에서
//            bilinear interp, g[2] = 0).
//
//  ⚠ 가정: PointCloud2 에 distance 가 'intensity' / 'distance' / 'esdf'
//          중 하나의 float 필드로 들어 있음. 다르면 esdf_callback 의 필드
//          탐색 부분만 한 줄 추가하면 됨.
// =============================================================================

#include <rclcpp/rclcpp.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/vector3_stamped.hpp>
#include <std_msgs/msg/float64.hpp>
#include <casadi/casadi.hpp>

#include <cmath>
#include <cstring>
#include <limits>
#include <vector>
#include <algorithm>
#include <mutex>
#include <array>
#include <chrono>
#include <memory>

using namespace std::chrono_literals;
using namespace casadi;

class MpcNode : public rclcpp::Node
{
public:
    MpcNode() : Node("mpc_node")
    {
        // ── 기본 파라미터 ────────────────────────────────────────────
        declare_parameter("q_pos",     10.0);
        declare_parameter("r_vel",      1.0);
        declare_parameter("n_horizon",  20);
        declare_parameter("dt",         0.1);
        declare_parameter("max_vel",    1.5);

        // ── APF (선형화 ESDF) 파라미터 ────────────────────────────────
        declare_parameter("q_apf",       5.0);
        declare_parameter("alpha_apf",   3.0);
        declare_parameter("d_safe",      0.45);   // APF 활성거리 ≤ 지역 inflation(0.55), 드론반경(~0.32)+여유 — 충돌 전 반발

        // ── ESDF 입력 ────────────────────────────────────────────────
        declare_parameter("esdf_topic",
            std::string("/nvblox_node/static_esdf_pointcloud"));
        declare_parameter("voxel_size",   0.05);
        declare_parameter("global_path_topic",
            std::string("/optimized_trajectory"));

        // ── Reference / Goal 동작 파라미터 ────────────────────────────
        declare_parameter("v_ref",         1.0);
        declare_parameter("decel_dist",    1.5);
        declare_parameter("goal_tol",      0.20);
        declare_parameter("r_du",          1.0);
        declare_parameter("q_term_vel",    5.0);

        // ── Position-aligned time lookup 파라미터 ───────────────────
        declare_parameter("ref_back_lim",     0.8);
        declare_parameter("ref_fwd_lim",      0.3);
        declare_parameter("ref_search_step",  0.02);

        Q_pos_      = get_parameter("q_pos").as_double();
        R_vel_      = get_parameter("r_vel").as_double();
        N_HORIZON   = get_parameter("n_horizon").as_int();
        DT          = get_parameter("dt").as_double();
        MAX_VEL     = get_parameter("max_vel").as_double();
        Q_apf_      = get_parameter("q_apf").as_double();
        alpha_apf_  = get_parameter("alpha_apf").as_double();
        d_safe_     = get_parameter("d_safe").as_double();
        v_ref_      = get_parameter("v_ref").as_double();
        decel_dist_ = get_parameter("decel_dist").as_double();
        goal_tol_   = get_parameter("goal_tol").as_double();
        R_du_       = get_parameter("r_du").as_double();
        Q_term_vel_ = get_parameter("q_term_vel").as_double();
        cfg_voxel_size_ = get_parameter("voxel_size").as_double();
        ref_back_lim_   = get_parameter("ref_back_lim").as_double();
        ref_fwd_lim_    = get_parameter("ref_fwd_lim").as_double();
        ref_search_step_= get_parameter("ref_search_step").as_double();
        std::string esdf_topic = get_parameter("esdf_topic").as_string();
        std::string path_topic = get_parameter("global_path_topic").as_string();

        // ── Subscribers ─────────────────────────────────────────────
        odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
            "/bridge/odom", 10,
            std::bind(&MpcNode::odom_callback, this, std::placeholders::_1));

        rclcpp::QoS path_qos(rclcpp::KeepLast(1));
        path_qos.transient_local();
        path_qos.reliable();
        path_sub_ = create_subscription<nav_msgs::msg::Path>(
            path_topic, path_qos,
            std::bind(&MpcNode::path_callback, this, std::placeholders::_1));

        rclcpp::QoS esdf_qos(rclcpp::KeepLast(2));
        esdf_qos.reliable();
        esdf_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
            esdf_topic, esdf_qos,
            std::bind(&MpcNode::esdf_callback, this, std::placeholders::_1));

        // ── Publishers ──────────────────────────────────────────────
        cmd_vel_pub_ = create_publisher<geometry_msgs::msg::Vector3Stamped>(
            "/nmpc/cmd_vel", 10);
        predicted_path_pub_ = create_publisher<nav_msgs::msg::Path>(
            "/nmpc/predicted_path", 10);
        actual_path_pub_ = create_publisher<nav_msgs::msg::Path>(
            "/nmpc/actual_path", 10);

        cost_pos_pub_   = create_publisher<std_msgs::msg::Float64>("/nmpc/cost/pos", 10);
        cost_vel_pub_   = create_publisher<std_msgs::msg::Float64>("/nmpc/cost/vel", 10);
        cost_term_pub_  = create_publisher<std_msgs::msg::Float64>("/nmpc/cost/terminal", 10);
        cost_apf_pub_   = create_publisher<std_msgs::msg::Float64>("/nmpc/cost/apf", 10);
        cost_total_pub_ = create_publisher<std_msgs::msg::Float64>("/nmpc/cost/total", 10);

        ref_lag_pub_ = create_publisher<std_msgs::msg::Float64>(
            "/nmpc/ref_lag", 10);

        actual_path_msg_.header.frame_id = "map";

        setup_mpc();

        int dt_ms = static_cast<int>(DT * 1000.0);
        control_timer_ = create_wall_timer(
            std::chrono::milliseconds(dt_ms),
            std::bind(&MpcNode::control_loop, this));

        RCLCPP_INFO(get_logger(),
            "MPC Node started (3D ESDF, 2D-aware, position-aligned ref).\n"
            "  horizon=%d, dt=%.3fs, Q=%.1f, R=%.1f, max_vel=%.2f\n"
            "  APF (linearized): Q_apf=%.2f, alpha=%.2f, d_safe=%.2f\n"
            "  ESDF topic: %s (voxel_size=%.3fm)\n"
            "  Path topic: %s\n"
            "  Ref align: back_lim=%.2fs fwd_lim=%.2fs step=%.3fs\n"
            "  Ref: v_ref=%.2f, decel_dist=%.2f, goal_tol=%.2f, R_du=%.2f, Q_term_vel=%.2f",
            N_HORIZON, DT, Q_pos_, R_vel_, MAX_VEL,
            Q_apf_, alpha_apf_, d_safe_,
            esdf_topic.c_str(), cfg_voxel_size_,
            path_topic.c_str(),
            ref_back_lim_, ref_fwd_lim_, ref_search_step_,
            v_ref_, decel_dist_, goal_tol_, R_du_, Q_term_vel_);
    }

private:
    // ── MPC parameters ──────────────────────────────────────────────
    int    N_HORIZON;
    double DT;
    double Q_pos_;
    double R_vel_;
    double MAX_VEL;

    double Q_apf_;
    double alpha_apf_;
    double d_safe_;

    double v_ref_;
    double decel_dist_;
    double goal_tol_;
    double R_du_;
    double Q_term_vel_;

    double cfg_voxel_size_;

    double ref_back_lim_;
    double ref_fwd_lim_;
    double ref_search_step_;

    static constexpr int N_STATES   = 3;
    static constexpr int N_CONTROLS = 3;
    static constexpr float  kUnobserved    = -1e30f;
    static constexpr double kUnobservedThr = -1e29;

    // ── Robot state ─────────────────────────────────────────────────
    double p_[3]    = {0.0};
    bool   has_odom_ = false;

    nav_msgs::msg::Path current_path_;
    bool                has_path_ = false;
    int                 last_best_idx_ = 0;

    // ── ESDF voxel grid 캐시 ────────────────────────────────────────
    std::mutex grid_mutex_;
    std::vector<float> grid_data_;
    int    Nx_ = 0, Ny_ = 0, Nz_ = 0;
    double voxel_size_ = 0.0;
    double origin_x_ = 0.0, origin_y_ = 0.0, origin_z_ = 0.0;
    bool   has_grid_ = false;
    rclcpp::Time last_grid_stamp_;

    // ── CasADi ──────────────────────────────────────────────────────
    casadi::DM ref_traj_;
    casadi::DM prev_U_;
    casadi::DM d_dm_;
    casadi::DM g_dm_;
    casadi::DM xws_dm_;
    casadi::DM active_dm_;
    nav_msgs::msg::Path actual_path_msg_;

    Opti opti_;
    MX X_, U_;
    MX P_state_, P_ref_;
    MX P_d_, P_g_, P_xws_, P_active_;

    // ── ROS handles ─────────────────────────────────────────────────
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr      odom_sub_;
    rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr          path_sub_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr esdf_sub_;
    rclcpp::Publisher<geometry_msgs::msg::Vector3Stamped>::SharedPtr cmd_vel_pub_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr predicted_path_pub_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr actual_path_pub_;

    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr cost_pos_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr cost_vel_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr cost_term_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr cost_apf_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr cost_total_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr ref_lag_pub_;

    rclcpp::TimerBase::SharedPtr control_timer_;

    // ─────────────────────────────────────────────────────────────────
    //  MPC setup
    // ─────────────────────────────────────────────────────────────────
    void setup_mpc()
    {
        opti_ = Opti();

        X_ = opti_.variable(N_STATES,   N_HORIZON + 1);
        U_ = opti_.variable(N_CONTROLS, N_HORIZON);

        P_state_ = opti_.parameter(N_STATES, 1);
        P_ref_   = opti_.parameter(3,        N_HORIZON + 1);

        P_d_      = opti_.parameter(1, N_HORIZON + 1);
        P_g_      = opti_.parameter(3, N_HORIZON + 1);
        P_xws_    = opti_.parameter(3, N_HORIZON + 1);
        P_active_ = opti_.parameter(1, N_HORIZON + 1);

        ref_traj_  = DM::zeros(3, N_HORIZON + 1);
        prev_U_    = DM::zeros(N_CONTROLS, N_HORIZON);
        d_dm_      = DM::ones(1, N_HORIZON + 1) * 1e3;
        g_dm_      = DM::zeros(3, N_HORIZON + 1);
        xws_dm_    = DM::zeros(3, N_HORIZON + 1);
        active_dm_ = DM::zeros(1, N_HORIZON + 1);

        MX cost = 0;

        for (int k = 0; k < N_HORIZON; ++k) {
            MX pos_err = X_(Slice(), k) - P_ref_(Slice(), k);
            MX v_k     = U_(Slice(), k);
            cost += Q_pos_ * mtimes(pos_err.T(), pos_err);
            cost += R_vel_ * mtimes(v_k.T(),     v_k);
        }
        MX pos_err_N = X_(Slice(), N_HORIZON) - P_ref_(Slice(), N_HORIZON);
        cost += Q_pos_ * 5.0 * mtimes(pos_err_N.T(), pos_err_N);

        for (int k = 0; k <= N_HORIZON; ++k) {
            MX dx    = X_(Slice(), k) - P_xws_(Slice(), k);
            MX d_lin = P_d_(0, k) + mtimes(P_g_(Slice(), k).T(), dx);
            cost += Q_apf_ * P_active_(0, k) *
                    exp(-alpha_apf_ * (d_lin - d_safe_));
        }

        {
            MX v_N = U_(Slice(), N_HORIZON - 1);
            cost += Q_term_vel_ * mtimes(v_N.T(), v_N);
        }

        for (int k = 1; k < N_HORIZON; ++k) {
            MX du = U_(Slice(), k) - U_(Slice(), k - 1);
            cost += R_du_ * mtimes(du.T(), du);
        }

        opti_.minimize(cost);

        for (int k = 0; k < N_HORIZON; ++k)
            opti_.subject_to(X_(Slice(), k+1) == X_(Slice(), k) + U_(Slice(), k) * DT);

        opti_.subject_to(X_(Slice(), 0) == P_state_);

        opti_.subject_to(opti_.bounded(-MAX_VEL, U_(0, Slice()), MAX_VEL));
        opti_.subject_to(opti_.bounded(-MAX_VEL, U_(1, Slice()), MAX_VEL));
        opti_.subject_to(opti_.bounded(-1.5,     U_(2, Slice()), 1.5));

        Dict opts;
        opts["print_time"]        = false;
        opts["ipopt.print_level"] = 0;
        opts["ipopt.sb"]          = "yes";
        opts["ipopt.max_iter"]    = 100;
        opti_.solver("ipopt", opts);
    }

    // ─────────────────────────────────────────────────────────────────
    //  Subscribers
    // ─────────────────────────────────────────────────────────────────
    void odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg)
    {
        p_[0] = msg->pose.pose.position.x;
        p_[1] = msg->pose.pose.position.y;
        p_[2] = msg->pose.pose.position.z;
        has_odom_ = true;

        geometry_msgs::msg::PoseStamped pose;
        pose.header.stamp    = msg->header.stamp;
        pose.header.frame_id = "map";
        pose.pose            = msg->pose.pose;

        actual_path_msg_.header.stamp = msg->header.stamp;
        actual_path_msg_.poses.push_back(pose);
        if (actual_path_msg_.poses.size() > 500) {
            actual_path_msg_.poses.erase(actual_path_msg_.poses.begin());
        }
        actual_path_pub_->publish(actual_path_msg_);
    }

    void path_callback(const nav_msgs::msg::Path::SharedPtr msg)
    {
        current_path_  = *msg;
        has_path_      = true;
        if (last_best_idx_ >= (int)msg->poses.size()) last_best_idx_ = 0;
    }

    // ─────────────────────────────────────────────────────────────────
    //  ESDF PointCloud2 콜백 → dense 3D voxel grid 재구성
    // ─────────────────────────────────────────────────────────────────
    void esdf_callback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
    {
        if (msg->width * msg->height == 0) return;

        int x_off = -1, y_off = -1, z_off = -1, d_off = -1;
        for (const auto &f : msg->fields) {
            if      (f.name == "x") x_off = static_cast<int>(f.offset);
            else if (f.name == "y") y_off = static_cast<int>(f.offset);
            else if (f.name == "z") z_off = static_cast<int>(f.offset);
            else if (d_off < 0 &&
                     (f.name == "intensity" ||
                      f.name == "distance"  ||
                      f.name == "esdf"))
                d_off = static_cast<int>(f.offset);
        }
        if (x_off < 0 || y_off < 0 || z_off < 0) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000,
                "ESDF cloud missing xyz fields.");
            return;
        }
        if (d_off < 0) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000,
                "ESDF cloud has no distance/intensity field.");
            return;
        }

        const size_t n_points = static_cast<size_t>(msg->width) * msg->height;
        const size_t step     = msg->point_step;
        const auto  &buf      = msg->data;
        const double vs       = cfg_voxel_size_;
        const double inv_vs   = 1.0 / vs;

        double minx =  std::numeric_limits<double>::infinity();
        double miny =  std::numeric_limits<double>::infinity();
        double minz =  std::numeric_limits<double>::infinity();
        double maxx = -std::numeric_limits<double>::infinity();
        double maxy = -std::numeric_limits<double>::infinity();
        double maxz = -std::numeric_limits<double>::infinity();

        for (size_t i = 0; i < n_points; ++i) {
            const uint8_t *p = buf.data() + i * step;
            float x, y, z;
            std::memcpy(&x, p + x_off, sizeof(float));
            std::memcpy(&y, p + y_off, sizeof(float));
            std::memcpy(&z, p + z_off, sizeof(float));
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
            if (x < minx) minx = x;
            if (x > maxx) maxx = x;
            if (y < miny) miny = y;
            if (y > maxy) maxy = y;
            if (z < minz) minz = z;
            if (z > maxz) maxz = z;
        }
        if (!std::isfinite(minx)) return;

        double ox = std::floor(minx * inv_vs) * vs - vs;
        double oy = std::floor(miny * inv_vs) * vs - vs;
        double oz = std::floor(minz * inv_vs) * vs - vs;

        int Nx = static_cast<int>(std::ceil((maxx - ox) * inv_vs)) + 2;
        int Ny = static_cast<int>(std::ceil((maxy - oy) * inv_vs)) + 2;
        int Nz = static_cast<int>(std::ceil((maxz - oz) * inv_vs)) + 2;

        if ((int64_t)Nx * Ny * Nz > 100'000'000LL) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000,
                "ESDF grid too large (%d x %d x %d). Skipping.", Nx, Ny, Nz);
            return;
        }

        std::vector<float> grid((size_t)Nx * Ny * Nz, kUnobserved);

        for (size_t i = 0; i < n_points; ++i) {
            const uint8_t *p = buf.data() + i * step;
            float x, y, z, d;
            std::memcpy(&x, p + x_off, sizeof(float));
            std::memcpy(&y, p + y_off, sizeof(float));
            std::memcpy(&z, p + z_off, sizeof(float));
            std::memcpy(&d, p + d_off, sizeof(float));
            if (!std::isfinite(x) || !std::isfinite(y) ||
                !std::isfinite(z) || !std::isfinite(d)) continue;

            int ix = static_cast<int>(std::floor((x - ox) * inv_vs));
            int iy = static_cast<int>(std::floor((y - oy) * inv_vs));
            int iz = static_cast<int>(std::floor((z - oz) * inv_vs));
            if (ix < 0 || iy < 0 || iz < 0 ||
                ix >= Nx || iy >= Ny || iz >= Nz) continue;

            grid[(size_t)ix * Ny * Nz + (size_t)iy * Nz + iz] = d;
        }

        {
            std::lock_guard<std::mutex> lk(grid_mutex_);
            grid_data_      = std::move(grid);
            Nx_ = Nx; Ny_ = Ny; Nz_ = Nz;
            voxel_size_     = vs;
            origin_x_       = ox;
            origin_y_       = oy;
            origin_z_       = oz;
            has_grid_       = true;
            last_grid_stamp_ = msg->header.stamp;
        }

        // ★ 진단 : grid 받을 때마다 한 번 출력 (2초 throttle)
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 2000,
            "[ESDF grid] origin=(%.2f,%.2f,%.2f) size=(%d,%d,%d) "
            "z_extent=%.3fm vs=%.3f n_points=%zu mode=%s",
            ox, oy, oz, Nx, Ny, Nz, Nz * vs, vs, n_points,
            (Nz < 5) ? "2D" : "3D");
    }

    inline double vox(int i, int j, int k) const {
        return static_cast<double>(
            grid_data_[(size_t)i * Ny_ * Nz_ + (size_t)j * Nz_ + k]);
    }

    // ─────────────────────────────────────────────────────────────────
    //  ★ ESDF lookup — 3D / 2D-slice 자동 분기
    //
    //   3D mode (Nz >= 5)  : trilinear interp + 3D 중앙차분 gradient
    //   2D mode (Nz <  5)  : 가장 가까운 valid z 평면에서 bilinear interp,
    //                         g[2] = 0 (z 거리 정보 없음)
    // ─────────────────────────────────────────────────────────────────
    bool query_esdf(double x, double y, double z,
                    double& d, std::array<double, 3>& g)
    {
        std::lock_guard<std::mutex> lk(grid_mutex_);
        if (!has_grid_ || voxel_size_ <= 0.0) return false;

        const double fx = (x - origin_x_) / voxel_size_;
        const double fy = (y - origin_y_) / voxel_size_;
        const double fz = (z - origin_z_) / voxel_size_;
        const int i0 = static_cast<int>(std::floor(fx));
        const int j0 = static_cast<int>(std::floor(fy));
        int       k0 = static_cast<int>(std::floor(fz));

        const bool is_2d_slice = (Nz_ < 5);

        // xy stencil 검사 (gradient + interp 8-corner) — 두 mode 공통
        if (i0 < 1 || j0 < 1 ||
            i0 + 2 >= Nx_ || j0 + 2 >= Ny_) {
            return false;
        }

        if (!is_2d_slice) {
            // ── 3D mode ─────────────────────────────────────────────
            if (k0 < 1 || k0 + 2 >= Nz_) return false;

            for (int di = 0; di < 2; ++di)
                for (int dj = 0; dj < 2; ++dj)
                    for (int dk = 0; dk < 2; ++dk)
                        if (vox(i0 + di, j0 + dj, k0 + dk) <= kUnobservedThr)
                            return false;
            if (vox(i0-1, j0,   k0  ) <= kUnobservedThr ||
                vox(i0+2, j0,   k0  ) <= kUnobservedThr ||
                vox(i0,   j0-1, k0  ) <= kUnobservedThr ||
                vox(i0,   j0+2, k0  ) <= kUnobservedThr ||
                vox(i0,   j0,   k0-1) <= kUnobservedThr ||
                vox(i0,   j0,   k0+2) <= kUnobservedThr) return false;

            const double tx = fx - i0;
            const double ty = fy - j0;
            const double tz = fz - k0;
            auto lerp = [](double a, double b, double t){ return a + (b - a) * t; };

            const double c00 = lerp(vox(i0,   j0,   k0  ), vox(i0+1, j0,   k0  ), tx);
            const double c10 = lerp(vox(i0,   j0+1, k0  ), vox(i0+1, j0+1, k0  ), tx);
            const double c01 = lerp(vox(i0,   j0,   k0+1), vox(i0+1, j0,   k0+1), tx);
            const double c11 = lerp(vox(i0,   j0+1, k0+1), vox(i0+1, j0+1, k0+1), tx);
            const double c0  = lerp(c00, c10, ty);
            const double c1  = lerp(c01, c11, ty);
            d = lerp(c0, c1, tz);

            g[0] = (vox(i0+1, j0,   k0  ) - vox(i0-1, j0,   k0  )) / (2.0 * voxel_size_);
            g[1] = (vox(i0,   j0+1, k0  ) - vox(i0,   j0-1, k0  )) / (2.0 * voxel_size_);
            g[2] = (vox(i0,   j0,   k0+1) - vox(i0,   j0,   k0-1)) / (2.0 * voxel_size_);
            return true;
        }

        // ── 2D slice mode ──────────────────────────────────────────
        //   drone 의 fz 와 가장 가까운 valid z 평면 찾기.
        int kc = std::clamp(k0, 0, Nz_ - 1);
        int k_use = -1;
        for (int delta = 0; delta <= Nz_; ++delta) {
            for (int sign = -1; sign <= 1; sign += 2) {
                int kt = kc + sign * delta;
                if (kt < 0 || kt >= Nz_) continue;
                // 이 평면에 drone xy 부근 4 voxel 모두 관측됐는지
                if (vox(i0,   j0,   kt) > kUnobservedThr &&
                    vox(i0+1, j0,   kt) > kUnobservedThr &&
                    vox(i0,   j0+1, kt) > kUnobservedThr &&
                    vox(i0+1, j0+1, kt) > kUnobservedThr) {
                    k_use = kt;
                    break;
                }
            }
            if (k_use >= 0) break;
        }
        if (k_use < 0) return false;

        // xy gradient stencil 검사 (선택한 평면 안에서)
        if (vox(i0-1, j0,   k_use) <= kUnobservedThr ||
            vox(i0+2, j0,   k_use) <= kUnobservedThr ||
            vox(i0,   j0-1, k_use) <= kUnobservedThr ||
            vox(i0,   j0+2, k_use) <= kUnobservedThr) return false;

        // bilinear interp on plane k_use
        const double tx = fx - i0;
        const double ty = fy - j0;
        auto lerp = [](double a, double b, double t){ return a + (b - a) * t; };

        const double c00 = lerp(vox(i0,   j0,   k_use), vox(i0+1, j0,   k_use), tx);
        const double c10 = lerp(vox(i0,   j0+1, k_use), vox(i0+1, j0+1, k_use), tx);
        d = lerp(c00, c10, ty);

        // xy gradient (중앙차분), z gradient = 0
        g[0] = (vox(i0+1, j0,   k_use) - vox(i0-1, j0,   k_use)) / (2.0 * voxel_size_);
        g[1] = (vox(i0,   j0+1, k_use) - vox(i0,   j0-1, k_use)) / (2.0 * voxel_size_);
        g[2] = 0.0;
        return true;
    }

    // ─────────────────────────────────────────────────────────────────
    //  Helper : trajectory 의 인덱스 i 시점 stamp / drone-거리²
    // ─────────────────────────────────────────────────────────────────
    inline rclcpp::Time pose_time(int i) const
    {
        return rclcpp::Time(current_path_.poses[i].header.stamp);
    }

    inline double sq_dist_to_drone(int i) const
    {
        const auto& p = current_path_.poses[i].pose.position;
        double dx = p.x - p_[0];
        double dy = p.y - p_[1];
        double dz = p.z - p_[2];
        return dx*dx + dy*dy + dz*dz;
    }

    // 시각 t 에서 위치 (선형 보간) + search hint 갱신
    std::array<double,3> eval_pos_at(const rclcpp::Time& t,
                                      int& search_hint) const
    {
        const int path_size = static_cast<int>(current_path_.poses.size());
        const rclcpp::Time t_first = pose_time(0);
        const rclcpp::Time t_last  = pose_time(path_size - 1);

        if (t <= t_first) {
            const auto& p = current_path_.poses.front().pose.position;
            return {p.x, p.y, p.z};
        }
        if (t >= t_last) {
            const auto& p = current_path_.poses.back().pose.position;
            return {p.x, p.y, p.z};
        }

        int i = std::clamp(search_hint, 0, path_size - 2);
        while (i + 1 < path_size && pose_time(i + 1) <= t) ++i;
        while (i > 0 && pose_time(i) > t) --i;

        rclcpp::Time tA = pose_time(i);
        rclcpp::Time tB = pose_time(i + 1);
        double dtAB = (tB - tA).seconds();
        double s    = (dtAB > 1e-9) ? ((t - tA).seconds() / dtAB) : 0.0;
        s = std::clamp(s, 0.0, 1.0);

        const auto& A = current_path_.poses[i    ].pose.position;
        const auto& B = current_path_.poses[i + 1].pose.position;
        search_hint = i;
        return {
            A.x + s * (B.x - A.x),
            A.y + s * (B.y - A.y),
            A.z + s * (B.z - A.z),
        };
    }

    // ─────────────────────────────────────────────────────────────────
    //  드론 위치와 가장 가까운 trajectory 의 시각 t_align 찾기
    //   (position-aligned look-ahead 핵심)
    // ─────────────────────────────────────────────────────────────────
    rclcpp::Time find_aligned_time(const rclcpp::Time& t_now)
    {
        const int path_size = static_cast<int>(current_path_.poses.size());

        int i = std::clamp(last_best_idx_, 0, path_size - 1);

        while (i + 1 < path_size &&
               sq_dist_to_drone(i + 1) < sq_dist_to_drone(i)) {
            ++i;
        }
        while (i > 0 &&
               sq_dist_to_drone(i - 1) < sq_dist_to_drone(i)) {
            --i;
        }
        last_best_idx_ = i;

        rclcpp::Time best_t = pose_time(i);
        double best_sq = sq_dist_to_drone(i);

        auto scan_segment = [&](int a, int b) {
            if (a < 0 || b >= path_size) return;
            rclcpp::Time tA = pose_time(a);
            rclcpp::Time tB = pose_time(b);
            const auto& PA  = current_path_.poses[a].pose.position;
            const auto& PB  = current_path_.poses[b].pose.position;
            double dur = (tB - tA).seconds();
            if (dur < 1e-9) return;
            int n_steps = std::max(1,
                static_cast<int>(std::ceil(dur / ref_search_step_)));
            for (int k = 0; k <= n_steps; ++k) {
                double s = (double)k / (double)n_steps;
                double x = PA.x + s * (PB.x - PA.x);
                double y = PA.y + s * (PB.y - PA.y);
                double z = PA.z + s * (PB.z - PA.z);
                double dx = x - p_[0];
                double dy = y - p_[1];
                double dz = z - p_[2];
                double sq = dx*dx + dy*dy + dz*dz;
                if (sq < best_sq) {
                    best_sq = sq;
                    best_t  = tA + rclcpp::Duration::from_seconds(s * dur);
                }
            }
        };
        scan_segment(i - 1, i);
        scan_segment(i,     i + 1);

        rclcpp::Time t_min = t_now - rclcpp::Duration::from_seconds(ref_back_lim_);
        rclcpp::Time t_max = t_now + rclcpp::Duration::from_seconds(ref_fwd_lim_);
        if (best_t < t_min) best_t = t_min;
        if (best_t > t_max) best_t = t_max;

        rclcpp::Time t_traj_last = pose_time(path_size - 1);
        if (best_t > t_traj_last) best_t = t_traj_last;
        rclcpp::Time t_traj_first = pose_time(0);
        if (best_t < t_traj_first) best_t = t_traj_first;

        return best_t;
    }

    // ─────────────────────────────────────────────────────────────────
    //  Reference horizon — position-aligned + look-ahead
    // ─────────────────────────────────────────────────────────────────
    void extract_reference_horizon()
    {
        if (current_path_.poses.empty()) return;

        rclcpp::Time t_now   = (*get_clock()).now();
        rclcpp::Time t_align = find_aligned_time(t_now);

        std_msgs::msg::Float64 lag_msg;
        lag_msg.data = (t_align - t_now).seconds();
        ref_lag_pub_->publish(lag_msg);

        int idx_hint = last_best_idx_;
        for (int k = 0; k <= N_HORIZON; ++k) {
            rclcpp::Time t_k = t_align + rclcpp::Duration::from_seconds(k * DT);
            auto p = eval_pos_at(t_k, idx_hint);
            ref_traj_(0, k) = p[0];
            ref_traj_(1, k) = p[1];
            ref_traj_(2, k) = p[2];
        }
    }

    // ─────────────────────────────────────────────────────────────────
    //  ESDF 파라미터 채우기 (warm-start trajectory 기반 선형화)
    // ─────────────────────────────────────────────────────────────────
    void fill_esdf_params()
    {
        std::array<double,3> x = {p_[0], p_[1], p_[2]};

        int n_active = 0;
        for (int k = 0; k <= N_HORIZON; ++k) {
            xws_dm_(0, k) = x[0];
            xws_dm_(1, k) = x[1];
            xws_dm_(2, k) = x[2];

            double d;
            std::array<double,3> g;
            if (query_esdf(x[0], x[1], x[2], d, g)) {
                d_dm_(0, k)      = d;
                g_dm_(0, k)      = g[0];
                g_dm_(1, k)      = g[1];
                g_dm_(2, k)      = g[2];
                // ★ d < d_safe 일 때만 APF 활성 — 플래너가 낸 경로(>= 지역 inflation)는
                //   d >= d_safe 라 APF=0 → reference 와 안 싸움. 진짜 근접(<d_safe)에서만 반발.
                active_dm_(0, k) = (d < d_safe_) ? 1.0 : 0.0;
                if (d < d_safe_) ++n_active;
            } else {
                d_dm_(0, k)      = 1e3;
                g_dm_(0, k)      = 0.0;
                g_dm_(1, k)      = 0.0;
                g_dm_(2, k)      = 0.0;
                active_dm_(0, k) = 0.0;
            }

            if (k < N_HORIZON) {
                x[0] += static_cast<double>(prev_U_(0, k)) * DT;
                x[1] += static_cast<double>(prev_U_(1, k)) * DT;
                x[2] += static_cast<double>(prev_U_(2, k)) * DT;
            }
        }

        // ★ 진단 — n_active 와 평균 d 출력 (1 초 throttle)
        if (n_active > 0) {
            double sum_d = 0.0;
            for (int k = 0; k <= N_HORIZON; ++k)
                sum_d += static_cast<double>(d_dm_(0, k)) * static_cast<double>(active_dm_(0, k));
            double avg_d = sum_d / static_cast<double>(n_active);
            RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
                "ESDF active: %d/%d  avg_d=%.2fm",
                n_active, N_HORIZON + 1, avg_d);
        } else {
            RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
                "ESDF NOT active: drone=(%.2f,%.2f,%.2f) — out of grid or grid empty",
                p_[0], p_[1], p_[2]);
        }
    }

    // ─────────────────────────────────────────────────────────────────
    //  Cost 시각화 (선형화 APF 형태로 평가)
    // ─────────────────────────────────────────────────────────────────
    void publish_costs(const DM& X_opt, const DM& U_opt)
    {
        double cost_pos_val  = 0.0;
        double cost_vel_val  = 0.0;
        double cost_term_val = 0.0;
        double cost_apf_val  = 0.0;

        for (int k = 0; k < N_HORIZON; ++k) {
            double dx = (double)X_opt(0, k) - (double)ref_traj_(0, k);
            double dy = (double)X_opt(1, k) - (double)ref_traj_(1, k);
            double dz = (double)X_opt(2, k) - (double)ref_traj_(2, k);
            cost_pos_val += Q_pos_ * (dx*dx + dy*dy + dz*dz);

            double vx = (double)U_opt(0, k);
            double vy = (double)U_opt(1, k);
            double vz = (double)U_opt(2, k);
            cost_vel_val += R_vel_ * (vx*vx + vy*vy + vz*vz);
        }

        double dx_N = (double)X_opt(0, N_HORIZON) - (double)ref_traj_(0, N_HORIZON);
        double dy_N = (double)X_opt(1, N_HORIZON) - (double)ref_traj_(1, N_HORIZON);
        double dz_N = (double)X_opt(2, N_HORIZON) - (double)ref_traj_(2, N_HORIZON);
        cost_term_val = Q_pos_ * 5.0 * (dx_N*dx_N + dy_N*dy_N + dz_N*dz_N);

        for (int k = 0; k <= N_HORIZON; ++k) {
            double active = (double)active_dm_(0, k);
            if (active < 0.5) continue;
            double dx = (double)X_opt(0, k) - (double)xws_dm_(0, k);
            double dy = (double)X_opt(1, k) - (double)xws_dm_(1, k);
            double dz = (double)X_opt(2, k) - (double)xws_dm_(2, k);
            double d_lin = (double)d_dm_(0, k)
                         + (double)g_dm_(0, k) * dx
                         + (double)g_dm_(1, k) * dy
                         + (double)g_dm_(2, k) * dz;
            cost_apf_val += Q_apf_ * std::exp(-alpha_apf_ * (d_lin - d_safe_));
        }

        double cost_total_val =
            cost_pos_val + cost_vel_val + cost_term_val + cost_apf_val;

        std_msgs::msg::Float64 m_pos, m_vel, m_term, m_apf, m_total;
        m_pos.data   = cost_pos_val;
        m_vel.data   = cost_vel_val;
        m_term.data  = cost_term_val;
        m_apf.data   = cost_apf_val;
        m_total.data = cost_total_val;

        cost_pos_pub_->publish(m_pos);
        cost_vel_pub_->publish(m_vel);
        cost_term_pub_->publish(m_term);
        cost_apf_pub_->publish(m_apf);
        cost_total_pub_->publish(m_total);
    }

    // ─────────────────────────────────────────────────────────────────
    //  Control loop
    // ─────────────────────────────────────────────────────────────────
    void control_loop()
    {
        if (!has_odom_ || !has_path_) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000,
                "Waiting for odom and path...");
            return;
        }

        if (!current_path_.poses.empty()) {
            const auto& goal_pose = current_path_.poses.back().pose.position;
            double gdx = goal_pose.x - p_[0];
            double gdy = goal_pose.y - p_[1];
            double gdz = goal_pose.z - p_[2];
            double d_goal = std::sqrt(gdx*gdx + gdy*gdy + gdz*gdz);
            if (d_goal < goal_tol_) {
                geometry_msgs::msg::Vector3Stamped cmd;
                cmd.header.stamp    = get_clock()->now();
                cmd.header.frame_id = "map";
                cmd.vector.x = 0.0;
                cmd.vector.y = 0.0;
                cmd.vector.z = 0.0;
                cmd_vel_pub_->publish(cmd);
                prev_U_ = DM::zeros(N_CONTROLS, N_HORIZON);
                RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 2000,
                    "Goal reached (d=%.3fm < tol=%.3fm). Holding position.",
                    d_goal, goal_tol_);
                return;
            }
        }

        extract_reference_horizon();
        fill_esdf_params();

        DM x0 = DM({p_[0], p_[1], p_[2]});
        opti_.set_value(P_state_,  x0);
        opti_.set_value(P_ref_,    ref_traj_);
        opti_.set_value(P_d_,      d_dm_);
        opti_.set_value(P_g_,      g_dm_);
        opti_.set_value(P_xws_,    xws_dm_);
        opti_.set_value(P_active_, active_dm_);
        opti_.set_initial(U_,      prev_U_);

        try {
            OptiSol sol = opti_.solve();
            DM X_opt = sol.value(X_);
            DM U_opt = sol.value(U_);

            publish_costs(X_opt, U_opt);

            for (int k = 0; k < N_HORIZON - 1; ++k)
                for (int j = 0; j < N_CONTROLS; ++j)
                    prev_U_(j, k) = U_opt(j, k + 1);
            for (int j = 0; j < N_CONTROLS; ++j)
                prev_U_(j, N_HORIZON - 1) = U_opt(j, N_HORIZON - 1);

            geometry_msgs::msg::Vector3Stamped cmd;
            cmd.header.stamp    = get_clock()->now();
            cmd.header.frame_id = "map";
            cmd.vector.x        = (double)U_opt(0, 0);
            cmd.vector.y        = (double)U_opt(1, 0);
            cmd.vector.z        = (double)U_opt(2, 0);
            cmd_vel_pub_->publish(cmd);

            nav_msgs::msg::Path pred;
            pred.header.stamp    = get_clock()->now();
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
            RCLCPP_WARN(get_logger(), "IPOPT failed: %s", e.what());

            geometry_msgs::msg::Vector3Stamped cmd;
            cmd.header.stamp    = get_clock()->now();
            cmd.header.frame_id = "map";
            cmd.vector.x = 0.0;
            cmd.vector.y = 0.0;
            cmd.vector.z = 0.0;
            cmd_vel_pub_->publish(cmd);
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