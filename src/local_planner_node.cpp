// =============================================================================
//  local_planner_node.cpp
//
//  3D A* Local Trajectory Planner  (융합맵 윈도우 기반)
//
//  ★ 설계 (이전 ESDF gradient-descent + persist 캐시를 대체):
//
//   문제였던 것:
//     · 이전 로컬 플래너는 매 tick 글로벌 경로에서 segment 를 새로 뽑아
//       ESDF gradient 로 변형했음 → 메모리리스. 장애물이 ESDF 에서 빠지면
//       경로가 직선으로 되돌아가 좌/우 진동 + 충돌.
//     · nvblox ESDF 는 시야를 벗어나면 장애물을 잊음(FOV 망각, 실측 확인).
//
//   새 구조:
//     · 충돌 소스를 fused_map(증거 기반 3D 점유격자)으로 교체.
//       - /fused_map/occupied_voxels : 관측 장애물(시야 밖에도 영구 유지, 동적은 증거삭제)
//       - /global_planner/map        : 사전 .ply 맵(건물 등) — 시작 시 1번만 복셀화
//       두 점유격자를 inflate 해서 unordered_set 해시로 보관 → A* 충돌검사 O(1).
//     · 매 tick (10Hz):
//         Step 1: 글로벌 경로에서 드론 앞 horizon segment 추출 → carrot(목표점)
//         Step 2: drone→carrot corridor 가 비어있으면 글로벌 segment 그대로 출력
//                 ("장애물 없으면 글로벌 그대로" — 의도된 설계)
//         Step 3: 막혀있으면 3D A* (drone → carrot) 탐색 → line-of-sight prune
//         Step 4: A* 실패(완전 막힘)면 /cmd/force_replan 발행 + hover hold
//         Step 5: dense interpolate → time parameterize → /local_path 발행
//
//   동적 장애물: 반응형(reactive) — fused_map 이 증거로 추가/삭제하고, A* 가
//     매 tick 현재 점유로 재탐색. (속도예측은 미포함)
//
//  Input:
//    - /global_planner/path        : RRT* global path (carrot 소스)
//    - /fused_map/occupied_voxels  : 증거 기반 점유격자 (동적/시야밖 영구)
//    - /global_planner/map         : 사전 .ply 맵 (latched, 1회 복셀화)
//    - /bridge/odom                : 드론 현재 위치
//  Output:
//    - /local_path                 : reference path (NMPC 입력, time-param)
//    - /cmd/force_replan           : 막힘 → 글로벌 replan 트리거
//    - /local_planner/solve_time_ms, /local_planner/replan_reason : 진단
// =============================================================================

#include <rclcpp/rclcpp.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_msgs/msg/empty.hpp>

#include <cmath>
#include <cstring>
#include <limits>
#include <vector>
#include <array>
#include <algorithm>
#include <mutex>
#include <chrono>
#include <memory>
#include <queue>
#include <unordered_set>
#include <unordered_map>

using namespace std::chrono_literals;


class LocalPlannerNode : public rclcpp::Node
{
public:
    LocalPlannerNode() : Node("local_planner_node")
    {
        // ── 토픽 파라미터 ────────────────────────────────────────────────
        global_path_topic_ = declare_parameter("global_path_topic",
            std::string("/global_planner/path"));
        fused_map_topic_   = declare_parameter("fused_map_topic",
            std::string("/fused_map/occupied_voxels"));
        prior_map_topic_   = declare_parameter("prior_map_topic",
            std::string("/global_planner/map"));
        odom_topic_        = declare_parameter("odom_topic",
            std::string("/bridge/odom"));
        output_topic_      = declare_parameter("output_path_topic",
            std::string("/local_path"));
        replan_topic_      = declare_parameter("replan_trigger_topic",
            std::string("/cmd/force_replan"));
        frame_id_          = declare_parameter("frame_id", std::string("map"));

        // ── mapless 모드: 사전 .ply 미사용, 침범 시 로컬 A* 대신 hover+글로벌 replan ──
        use_prior_map_     = declare_parameter("use_prior_map", true);

        // ── A* / 점유격자 파라미터 ──────────────────────────────────────
        res_              = declare_parameter("astar_res",        0.20);
        inflation_radius_ = declare_parameter("inflation_radius", 0.55);
        horizon_dist_     = declare_parameter("horizon_dist",     6.0);
        window_margin_    = declare_parameter("window_margin",    2.5);
        z_min_            = declare_parameter("z_min",            0.3);
        z_max_            = declare_parameter("z_max",            5.0);
        floor_z_          = declare_parameter("floor_z",          0.15);
        max_expansions_   = declare_parameter("max_expansions",   200000);
        release_margin_   = declare_parameter("release_margin",   0.30);
        hysteresis_ticks_ = declare_parameter("hysteresis_ticks", 5);

        // ── 출력 / 트리거 파라미터 ──────────────────────────────────────
        interp_step_      = declare_parameter("interp_step",      0.1);
        v_avg_            = declare_parameter("v_avg",            0.6);
        tick_rate_hz_     = declare_parameter("tick_rate_hz",     10.0);
        min_global_pts_   = declare_parameter("min_global_path_len", 3);
        replan_cooldown_  = declare_parameter("replan_cooldown_s", 2.0);

        // ── inflation 오프셋(구) 사전계산 ──────────────────────────────
        build_inflation_offsets();

        // ── ROS I/O ─────────────────────────────────────────────────────
        rclcpp::QoS latched(rclcpp::KeepLast(1));
        latched.transient_local();
        latched.reliable();

        global_path_sub_ = create_subscription<nav_msgs::msg::Path>(
            global_path_topic_, latched,
            std::bind(&LocalPlannerNode::global_path_cb, this, std::placeholders::_1));

        if (use_prior_map_) {
            prior_map_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
                prior_map_topic_, latched,
                std::bind(&LocalPlannerNode::prior_map_cb, this, std::placeholders::_1));
        } else {
            RCLCPP_WARN(get_logger(),
                "[mapless] use_prior_map=false: ignoring prior .ply map. "
                "Collision = fused map only; local A* avoids reactively, "
                "global replan only when local A* fails.");
        }

        rclcpp::QoS fused_qos(rclcpp::KeepLast(2));
        fused_qos.reliable();
        fused_map_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
            fused_map_topic_, fused_qos,
            std::bind(&LocalPlannerNode::fused_map_cb, this, std::placeholders::_1));

        odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
            odom_topic_, 10,
            std::bind(&LocalPlannerNode::odom_cb, this, std::placeholders::_1));

        rclcpp::QoS out_qos(rclcpp::KeepLast(1));
        out_qos.transient_local();
        out_qos.reliable();
        local_path_pub_ = create_publisher<nav_msgs::msg::Path>(output_topic_, out_qos);

        replan_pub_     = create_publisher<std_msgs::msg::Empty>(replan_topic_, 10);
        solve_time_pub_ = create_publisher<std_msgs::msg::Float64>(
            "/local_planner/solve_time_ms", 10);
        reason_pub_     = create_publisher<std_msgs::msg::String>(
            "/local_planner/replan_reason", 10);

        int period_ms = static_cast<int>(1000.0 / tick_rate_hz_);
        tick_timer_ = create_wall_timer(
            std::chrono::milliseconds(period_ms),
            std::bind(&LocalPlannerNode::tick, this));

        RCLCPP_INFO(get_logger(),
            "Local Planner started (3D A* on fused map).\n"
            "  global_path: %s\n"
            "  fused_map:   %s\n"
            "  prior_map:   %s\n"
            "  odom:        %s\n"
            "  output:      %s   replan: %s\n"
            "  A* res=%.2f, inflation=%.2f, horizon=%.1fm, window_margin=%.1fm\n"
            "  z=[%.2f,%.2f], interp=%.2fm, v_avg=%.2fm/s, tick=%.1fHz",
            global_path_topic_.c_str(), fused_map_topic_.c_str(),
            prior_map_topic_.c_str(), odom_topic_.c_str(),
            output_topic_.c_str(), replan_topic_.c_str(),
            res_, inflation_radius_, horizon_dist_, window_margin_,
            z_min_, z_max_, interp_step_, v_avg_, tick_rate_hz_);
    }

private:
    using Vec3 = std::array<double, 3>;

    // ── 파라미터 ──────────────────────────────────────────────────────────
    std::string global_path_topic_, fused_map_topic_, prior_map_topic_;
    std::string odom_topic_, output_topic_, replan_topic_, frame_id_;
    double res_, inflation_radius_, horizon_dist_, window_margin_;
    double z_min_, z_max_, floor_z_;
    int    max_expansions_;
    double interp_step_, v_avg_, tick_rate_hz_, replan_cooldown_;
    int    min_global_pts_;
    double release_margin_;     // avoid→free 복귀에 요구하는 추가 여유(m)
    int    hysteresis_ticks_;   // 복귀 전 깨끗해야 하는 연속 tick 수
    bool   use_prior_map_;      // false=mapless (사전맵 무시, 침범→hover+replan)

    // ── 복셀 키 (KB=2^16 offset, KM=2^17 stride) ──────────────────────────
    static constexpr int64_t KB = 65536;
    static constexpr int64_t KM = 131072;
    inline int64_t vkey(int ix, int iy, int iz) const {
        return ((int64_t)(ix + KB) * KM + (iy + KB)) * KM + (iz + KB);
    }
    inline void vdecode(int64_t k, int& ix, int& iy, int& iz) const {
        iz = static_cast<int>(k % KM) - KB; k /= KM;
        iy = static_cast<int>(k % KM) - KB; k /= KM;
        ix = static_cast<int>(k) - KB;
    }
    inline int    vidx(double w)   const { return static_cast<int>(std::floor(w / res_)); }
    inline double vcenter(int i)   const { return (i + 0.5) * res_; }

    // ── inflation 구 오프셋 ──
    std::vector<std::array<int,3>> inflate_offsets_;
    void build_inflation_offsets()
    {
        inflate_offsets_.clear();
        const int r = static_cast<int>(std::ceil(inflation_radius_ / res_));
        const double r2 = inflation_radius_ * inflation_radius_;
        for (int dx = -r; dx <= r; ++dx)
            for (int dy = -r; dy <= r; ++dy)
                for (int dz = -r; dz <= r; ++dz) {
                    double wx = dx * res_, wy = dy * res_, wz = dz * res_;
                    if (wx*wx + wy*wy + wz*wz <= r2)
                        inflate_offsets_.push_back({dx, dy, dz});
                }
        if (inflate_offsets_.empty()) inflate_offsets_.push_back({0, 0, 0});
    }

    // ── 점유격자 (inflated) ──
    std::unordered_set<int64_t> static_occ_;   // 사전 .ply (1회 빌드)
    std::unordered_set<int64_t> dynamic_occ_;  // 융합맵 (매 메시지 갱신)
    std::mutex occ_mtx_;

    // ── 상태 ──
    double p_[3] = {0, 0, 0};
    bool   has_odom_ = false;
    nav_msgs::msg::Path global_path_;
    bool   has_global_path_ = false;
    std::mutex gp_mtx_;
    rclcpp::Time last_replan_trigger_;

    // ── ① 안티-프리즈: 직전 유효(free/avoid) 경로 기억 ──
    std::vector<Vec3> last_good_path_;

    // ── free⟷avoid hysteresis 상태 ──
    bool avoiding_     = false;   // 현재 회피 모드 유지 중인지
    int  clear_streak_ = 0;       // 여유까지 깨끗했던 연속 tick 수

    // ── ROS handles ──
    rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr           global_path_sub_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr fused_map_sub_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr prior_map_sub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr       odom_sub_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr             local_path_pub_;
    rclcpp::Publisher<std_msgs::msg::Empty>::SharedPtr           replan_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr         solve_time_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr         reason_pub_;
    rclcpp::TimerBase::SharedPtr                                tick_timer_;

    // ════════════════════════════════════════════════════════════════════
    //  Callbacks
    // ════════════════════════════════════════════════════════════════════
    void odom_cb(const nav_msgs::msg::Odometry::SharedPtr msg)
    {
        p_[0] = msg->pose.pose.position.x;
        p_[1] = msg->pose.pose.position.y;
        p_[2] = msg->pose.pose.position.z;
        has_odom_ = true;
    }

    void global_path_cb(const nav_msgs::msg::Path::SharedPtr msg)
    {
        std::lock_guard<std::mutex> lk(gp_mtx_);
        global_path_     = *msg;
        has_global_path_ = !msg->poses.empty();
    }

    // PointCloud2 (x,y,z) → 복셀 키 추출 (raw, dedup)
    void parse_voxels(const sensor_msgs::msg::PointCloud2::SharedPtr& msg,
                      std::unordered_set<int64_t>& raw)
    {
        int x_off=-1, y_off=-1, z_off=-1;
        for (const auto& f : msg->fields) {
            if      (f.name == "x") x_off = static_cast<int>(f.offset);
            else if (f.name == "y") y_off = static_cast<int>(f.offset);
            else if (f.name == "z") z_off = static_cast<int>(f.offset);
        }
        if (x_off < 0 || y_off < 0 || z_off < 0) return;
        const size_t n = static_cast<size_t>(msg->width) * msg->height;
        const size_t step = msg->point_step;
        const auto& buf = msg->data;
        for (size_t i = 0; i < n; ++i) {
            const uint8_t* p = buf.data() + i * step;
            float x, y, z;
            std::memcpy(&x, p + x_off, sizeof(float));
            std::memcpy(&y, p + y_off, sizeof(float));
            std::memcpy(&z, p + z_off, sizeof(float));
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
            if (z < floor_z_) continue;   // 바닥 제거
            raw.insert(vkey(vidx(x), vidx(y), vidx(z)));
        }
    }

    // raw 복셀 → inflate → 결과 set
    void inflate_set(const std::unordered_set<int64_t>& raw,
                     std::unordered_set<int64_t>& out)
    {
        out.clear();
        out.reserve(raw.size() * inflate_offsets_.size());
        for (int64_t k : raw) {
            int ix, iy, iz; vdecode(k, ix, iy, iz);
            for (const auto& o : inflate_offsets_)
                out.insert(vkey(ix + o[0], iy + o[1], iz + o[2]));
        }
    }

    // 사전 .ply 맵 — latched 라서 보통 1회만 들어옴. 받을 때마다 재빌드(안전).
    void prior_map_cb(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
    {
        std::unordered_set<int64_t> raw;
        parse_voxels(msg, raw);
        std::unordered_set<int64_t> inflated;
        inflate_set(raw, inflated);
        {
            std::lock_guard<std::mutex> lk(occ_mtx_);
            static_occ_ = std::move(inflated);
        }
        RCLCPP_INFO(get_logger(),
            "Prior map voxelized: %zu raw → %zu inflated cells.",
            raw.size(), static_occ_.size());
    }

    // 융합맵 — 동적/시야밖 영구 장애물. 매 메시지 재빌드.
    void fused_map_cb(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
    {
        std::unordered_set<int64_t> raw;
        parse_voxels(msg, raw);
        std::unordered_set<int64_t> inflated;
        inflate_set(raw, inflated);
        std::lock_guard<std::mutex> lk(occ_mtx_);
        dynamic_occ_ = std::move(inflated);
    }

    // ── 점유 조회 (occ_mtx_ 는 호출자가 보유) ──
    inline bool occupied_cell(int ix, int iy, int iz) const
    {
        int64_t k = vkey(ix, iy, iz);
        return dynamic_occ_.count(k) || static_occ_.count(k);
    }
    inline bool occupied_world(double x, double y, double z) const
    {
        return occupied_cell(vidx(x), vidx(y), vidx(z));
    }

    // 선분 a→b 가 충돌 없는지 (res/2 샘플링)
    bool segment_free(const Vec3& a, const Vec3& b) const
    {
        double dx = b[0]-a[0], dy = b[1]-a[1], dz = b[2]-a[2];
        double L = std::sqrt(dx*dx + dy*dy + dz*dz);
        int n = std::max(1, static_cast<int>(std::ceil(L / (res_ * 0.5))));
        for (int k = 0; k <= n; ++k) {
            double t = static_cast<double>(k) / n;
            if (occupied_world(a[0]+t*dx, a[1]+t*dy, a[2]+t*dz)) return false;
        }
        return true;
    }

    // 점 p 의 margin 반경(축방향 6점)에 점유 셀이 있으면 false (caller 가 occ_mtx_ 보유)
    bool point_clear_margin(const Vec3& p, double margin) const
    {
        if (occupied_world(p[0], p[1], p[2])) return false;
        if (margin <= 0.0) return true;
        static const double dirs[6][3] = {
            {1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
        for (const auto& d : dirs)
            if (occupied_world(p[0]+d[0]*margin, p[1]+d[1]*margin, p[2]+d[2]*margin))
                return false;
        return true;
    }

    // 선분 a→b 가 margin 만큼의 추가 여유를 두고 비어있는지 (avoid→free 복귀 판정용)
    bool segment_clear_margin(const Vec3& a, const Vec3& b, double margin) const
    {
        double dx = b[0]-a[0], dy = b[1]-a[1], dz = b[2]-a[2];
        double L = std::sqrt(dx*dx + dy*dy + dz*dz);
        int n = std::max(1, static_cast<int>(std::ceil(L / (res_ * 0.5))));
        for (int k = 0; k <= n; ++k) {
            double t = static_cast<double>(k) / n;
            if (!point_clear_margin({a[0]+t*dx, a[1]+t*dy, a[2]+t*dz}, margin))
                return false;
        }
        return true;
    }

    // ════════════════════════════════════════════════════════════════════
    //  Step 1: 글로벌 경로에서 드론 앞 horizon segment 추출
    // ════════════════════════════════════════════════════════════════════
    std::vector<Vec3> extract_global_segment()
    {
        std::vector<Vec3> out;
        std::lock_guard<std::mutex> lk(gp_mtx_);
        const auto& poses = global_path_.poses;
        if (poses.size() < static_cast<size_t>(min_global_pts_)) return out;

        // 드론과 가장 가까운 점
        int start_idx = 0;
        double best = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < poses.size(); ++i) {
            const auto& pp = poses[i].pose.position;
            double dx = pp.x-p_[0], dy = pp.y-p_[1], dz = pp.z-p_[2];
            double sq = dx*dx + dy*dy + dz*dz;
            if (sq < best) { best = sq; start_idx = static_cast<int>(i); }
        }

        out.push_back({poses[start_idx].pose.position.x,
                       poses[start_idx].pose.position.y,
                       poses[start_idx].pose.position.z});
        double accum = 0.0;
        for (size_t i = start_idx + 1; i < poses.size(); ++i) {
            const auto& pa = poses[i-1].pose.position;
            const auto& pb = poses[i].pose.position;
            double dx = pb.x-pa.x, dy = pb.y-pa.y, dz = pb.z-pa.z;
            accum += std::sqrt(dx*dx + dy*dy + dz*dz);
            out.push_back({pb.x, pb.y, pb.z});
            if (accum >= horizon_dist_) break;
        }
        return out;
    }

    // carrot = segment 끝점. 점유되어 있으면 드론 쪽으로 후퇴해 free 점 선택.
    Vec3 pick_carrot(const std::vector<Vec3>& seg)
    {
        std::lock_guard<std::mutex> lk(occ_mtx_);
        for (int i = static_cast<int>(seg.size()) - 1; i >= 0; --i) {
            if (!occupied_world(seg[i][0], seg[i][1], seg[i][2]))
                return seg[i];
        }
        return seg.back();  // 전부 점유 — A* 가 실패시킬 것
    }

    // ════════════════════════════════════════════════════════════════════
    //  Step 3: 3D A* (drone → carrot), 26-연결
    // ════════════════════════════════════════════════════════════════════
    struct PQItem { double f; int64_t key; };
    struct PQCmp  { bool operator()(const PQItem& a, const PQItem& b) const { return a.f > b.f; } };

    std::vector<Vec3> astar(const Vec3& start, const Vec3& goal)
    {
        std::lock_guard<std::mutex> lk(occ_mtx_);

        const int sx = vidx(start[0]), sy = vidx(start[1]), sz = vidx(start[2]);
        const int gx = vidx(goal[0]),  gy = vidx(goal[1]),  gz = vidx(goal[2]);

        // 윈도우 경계 (drone-carrot AABB + margin), z 클램프
        const int mc = static_cast<int>(std::ceil(window_margin_ / res_));
        const int lo_x = std::min(sx, gx) - mc, hi_x = std::max(sx, gx) + mc;
        const int lo_y = std::min(sy, gy) - mc, hi_y = std::max(sy, gy) + mc;
        const int lo_z = std::max(vidx(z_min_), std::min(sz, gz) - mc);
        const int hi_z = std::min(vidx(z_max_), std::max(sz, gz) + mc);

        auto h = [&](int ix, int iy, int iz) {
            double dx = (ix-gx)*res_, dy = (iy-gy)*res_, dz = (iz-gz)*res_;
            return std::sqrt(dx*dx + dy*dy + dz*dz);
        };

        std::priority_queue<PQItem, std::vector<PQItem>, PQCmp> open;
        std::unordered_map<int64_t, double>  g;
        std::unordered_map<int64_t, int64_t> came;
        std::unordered_set<int64_t>          closed;

        const int64_t skey = vkey(sx, sy, sz);
        const int64_t gkey = vkey(gx, gy, gz);
        g[skey] = 0.0;
        open.push({h(sx, sy, sz), skey});

        int expansions = 0;
        bool found = false;
        while (!open.empty() && expansions < max_expansions_) {
            PQItem cur = open.top(); open.pop();
            if (closed.count(cur.key)) continue;
            closed.insert(cur.key);
            ++expansions;

            if (cur.key == gkey) { found = true; break; }

            int cx, cy, cz; vdecode(cur.key, cx, cy, cz);
            const double gc = g[cur.key];

            for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
            for (int dz = -1; dz <= 1; ++dz) {
                if (dx == 0 && dy == 0 && dz == 0) continue;
                int nx = cx+dx, ny = cy+dy, nz = cz+dz;
                if (nx < lo_x || nx > hi_x || ny < lo_y || ny > hi_y ||
                    nz < lo_z || nz > hi_z) continue;
                int64_t nkey = vkey(nx, ny, nz);
                if (closed.count(nkey)) continue;
                // 목표 셀은 점유여도 통과 허용(carrot 은 free 로 골랐지만 안전망)
                if (nkey != gkey && occupied_cell(nx, ny, nz)) continue;

                double step = std::sqrt((double)(dx*dx + dy*dy + dz*dz)) * res_;
                double tentative = gc + step;
                auto it = g.find(nkey);
                if (it == g.end() || tentative < it->second) {
                    g[nkey] = tentative;
                    came[nkey] = cur.key;
                    open.push({tentative + h(nx, ny, nz), nkey});
                }
            }
        }

        std::vector<Vec3> path;
        if (!found) return path;

        // 역추적 (복셀 중심)
        int64_t k = gkey;
        while (true) {
            int ix, iy, iz; vdecode(k, ix, iy, iz);
            path.push_back({vcenter(ix), vcenter(iy), vcenter(iz)});
            if (k == skey) break;
            auto it = came.find(k);
            if (it == came.end()) break;
            k = it->second;
        }
        std::reverse(path.begin(), path.end());
        return path;
    }

    // line-of-sight prune (지그재그 제거)
    std::vector<Vec3> prune(const std::vector<Vec3>& path)
    {
        std::lock_guard<std::mutex> lk(occ_mtx_);
        std::vector<Vec3> out;
        if (path.empty()) return out;
        out.push_back(path[0]);
        size_t i = 0;
        const size_t n = path.size();
        while (i + 1 < n) {
            size_t j = n - 1;
            for (; j > i + 1; --j)
                if (segment_free(path[i], path[j])) break;
            out.push_back(path[j]);
            i = j;
        }
        return out;
    }

    // ════════════════════════════════════════════════════════════════════
    //  Step 5: dense interpolate + time parameterize
    // ════════════════════════════════════════════════════════════════════
    std::vector<Vec3> dense_interpolate(const std::vector<Vec3>& wp)
    {
        std::vector<Vec3> out;
        if (wp.size() < 2) return out;
        out.push_back(wp[0]);
        for (size_t i = 1; i < wp.size(); ++i) {
            double dx = wp[i][0]-wp[i-1][0], dy = wp[i][1]-wp[i-1][1], dz = wp[i][2]-wp[i-1][2];
            double seg = std::sqrt(dx*dx + dy*dy + dz*dz);
            if (seg < 1e-9) continue;
            int n = static_cast<int>(std::ceil(seg / interp_step_));
            for (int k = 1; k <= n; ++k) {
                double t = static_cast<double>(k) / n;
                out.push_back({wp[i-1][0]+t*dx, wp[i-1][1]+t*dy, wp[i-1][2]+t*dz});
            }
        }
        return out;
    }

    nav_msgs::msg::Path parameterize_time(const std::vector<Vec3>& dense)
    {
        nav_msgs::msg::Path msg;
        msg.header.frame_id = frame_id_;
        msg.header.stamp = get_clock()->now();
        if (dense.empty()) return msg;

        rclcpp::Time t0 = get_clock()->now();
        double t_accum = 0.0;
        const double v = std::max(0.1, v_avg_);
        for (size_t i = 0; i < dense.size(); ++i) {
            if (i > 0) {
                double dx = dense[i][0]-dense[i-1][0];
                double dy = dense[i][1]-dense[i-1][1];
                double dz = dense[i][2]-dense[i-1][2];
                t_accum += std::sqrt(dx*dx + dy*dy + dz*dz) / v;
            }
            geometry_msgs::msg::PoseStamped ps;
            ps.header.frame_id = frame_id_;
            ps.header.stamp = t0 + rclcpp::Duration::from_seconds(t_accum);
            ps.pose.position.x = dense[i][0];
            ps.pose.position.y = dense[i][1];
            ps.pose.position.z = dense[i][2];
            ps.pose.orientation.w = 1.0;
            msg.poses.push_back(ps);
        }
        return msg;
    }

    void publish_reason(const char* r)
    {
        std_msgs::msg::String m; m.data = r; reason_pub_->publish(m);
    }

    // 막힘 → 글로벌 replan 트리거 (쿨다운)
    void trigger_global_replan()
    {
        rclcpp::Time now = get_clock()->now();
        if (last_replan_trigger_.nanoseconds() == 0 ||
            (now - last_replan_trigger_).seconds() >= replan_cooldown_) {
            replan_pub_->publish(std_msgs::msg::Empty());
            last_replan_trigger_ = now;
            RCLCPP_WARN(get_logger(),
                "[LocalPlanner] global path blocked → triggering global replan.");
        }
    }

    // hover hold: 드론 현재 위치 2점 path 발행 → NMPC 정지 유지
    // ① blocked 시 정지 대신: 직전 유효 경로의 "지금도 충돌 없는 앞부분" 추종
    //    (앞부분이 비었으면 그때만 hover) → ~1s 글로벌 재계획 동안 죽은듯 멈춤 방지
    void publish_blocked_fallback()
    {
        const Vec3 drone = {p_[0], p_[1], p_[2]};
        std::vector<Vec3> ahead;
        {
            std::lock_guard<std::mutex> lk(occ_mtx_);
            const auto& lp = last_good_path_;
            if (lp.size() >= 2) {
                size_t s = 0; double best = 1e18;
                for (size_t i = 0; i < lp.size(); ++i) {
                    double dx=lp[i][0]-drone[0], dy=lp[i][1]-drone[1], dz=lp[i][2]-drone[2];
                    double d=dx*dx+dy*dy+dz*dz; if (d<best){best=d;s=i;}
                }
                ahead.push_back(drone);
                Vec3 prev = drone;
                for (size_t i = s; i < lp.size(); ++i) {
                    if (!segment_free(prev, lp[i])) break;   // 막힌 구간 직전에서 멈춤
                    ahead.push_back(lp[i]); prev = lp[i];
                }
            }
        }
        if (ahead.size() >= 2) {
            auto dense = dense_interpolate(ahead);
            if (dense.size() >= 2) {
                local_path_pub_->publish(parameterize_time(dense));
                return;
            }
        }
        publish_hover();
    }

    void publish_hover()
    {
        std::vector<Vec3> hov = {{p_[0], p_[1], p_[2]}, {p_[0], p_[1], p_[2]}};
        local_path_pub_->publish(parameterize_time(hov));
    }

    // ════════════════════════════════════════════════════════════════════
    //  Tick — 10Hz
    // ════════════════════════════════════════════════════════════════════
    void tick()
    {
        if (!has_odom_) {
            RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 3000, "Waiting for odom...");
            return;
        }
        if (!has_global_path_) {
            RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 3000, "Waiting for global path...");
            return;
        }

        auto t_start = std::chrono::steady_clock::now();
        const Vec3 drone = {p_[0], p_[1], p_[2]};

        // Step 1: 글로벌 segment + carrot
        auto seg = extract_global_segment();
        if (seg.size() < 2) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000,
                "Global segment too short (size=%zu)", seg.size());
            return;
        }
        Vec3 carrot = pick_carrot(seg);

        // 드론 현재 위치를 segment 시작점으로 prepend (drone→경로 구간도 검사 대상)
        seg.insert(seg.begin(), drone);

        // Step 2: free⟷avoid 결정 (hysteresis 로 깜빡임 방지)
        //   free→avoid : corridor 막히면 즉시 (안전 우선)
        //   avoid→free : release_margin 까지 깨끗 + hysteresis_ticks 연속일 때만
        bool blocked_now;
        {
            std::lock_guard<std::mutex> lk(occ_mtx_);
            blocked_now = false;
            for (size_t i = 0; i + 1 < seg.size(); ++i)
                if (!segment_free(seg[i], seg[i+1])) { blocked_now = true; break; }
        }

        bool use_global;
        if (!avoiding_) {
            if (blocked_now) { avoiding_ = true; clear_streak_ = 0; use_global = false; }
            else             { use_global = true; }
        } else {
            bool clear_strict;
            {
                std::lock_guard<std::mutex> lk(occ_mtx_);
                clear_strict = true;
                for (size_t i = 0; i + 1 < seg.size(); ++i)
                    if (!segment_clear_margin(seg[i], seg[i+1], release_margin_)) {
                        clear_strict = false; break;
                    }
            }
            if (clear_strict && ++clear_streak_ >= hysteresis_ticks_) {
                avoiding_ = false; clear_streak_ = 0; use_global = true;
            } else {
                if (!clear_strict) clear_streak_ = 0;
                use_global = false;   // 디바운스 동안 계속 회피(A*)
            }
        }

        std::vector<Vec3> waypoints;
        const char* reason;

        if (use_global) {
            waypoints = seg;
            reason = "free";
        } else {
            // Step 3: 3D A*  (mapless 도 동일: 로컬 우회 우선, 실패 시에만 글로벌 replan)
            auto raw = astar(drone, carrot);
            if (raw.size() < 2) {
                // Step 4: 완전 막힘 → 글로벌 replan + (정지 대신) 직전 안전구간 추종
                trigger_global_replan();
                publish_blocked_fallback();
                publish_reason("blocked");
                return;
            }
            auto pruned = prune(raw);
            // 시작/끝을 실제 좌표로 교정 (복셀 중심 → 드론/carrot)
            pruned.front() = drone;
            pruned.back()  = carrot;
            waypoints = pruned;
            reason = "avoid";
        }

        // Step 5: dense + time-param
        auto dense = dense_interpolate(waypoints);
        if (dense.size() < 2) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000, "Dense interpolation empty");
            return;
        }
        last_good_path_ = dense;   // ① 안티-프리즈용 직전 유효 경로 갱신
        local_path_pub_->publish(parameterize_time(dense));

        // 진단
        auto t_end = std::chrono::steady_clock::now();
        std_msgs::msg::Float64 m;
        m.data = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        solve_time_pub_->publish(m);
        publish_reason(reason);
    }
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<LocalPlannerNode>());
    rclcpp::shutdown();
    return 0;
}
