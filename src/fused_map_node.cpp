// =============================================================================
//  fused_map_node.cpp
//
//  증거 기반(evidence-based) 3D 점유격자 — 자체 깊이 레이캐스팅
//
//  목적:
//   nvblox ESDF 는 "지금 보는" 장애물만 담아서, 시야를 벗어나면 사라진다
//   (진단으로 확인). decay/clearing 으로도 못 고침.
//   → 직접 depth 를 레이캐스트해 log-odds 점유격자를 누적한다.
//     · hit  : 표면 복셀 점유 확률 ↑
//     · miss : 카메라~표면 사이 복셀 점유 확률 ↓ (빈 공간 증거)
//     · 안 보는 복셀은 건드리지 않음 → 정적 영구 / 동적은 "빈 걸 봤을 때"만 삭제
//   타이머(수명)가 아니라 관측 증거로 지우므로 정적·동적 모두 올바름.
//
//  메모리: free 갱신은 "이미 격자에 있는(=과거 점유)" 복셀만 깎고, 순수 빈
//          공간은 저장 안 함 → 격자 크기 ~ 장애물 표면 복셀 수로 한정.
//
//  Input:
//    - /depth_camera/image_optical        (sensor_msgs/Image, 32FC1, m)
//    - /depth_camera/camera_info_optical  (sensor_msgs/CameraInfo)
//    - TF: map → camera_optical_link
//  Output:
//    - /fused_map/occupied_voxels         (sensor_msgs/PointCloud2: x,y,z,intensity=logodds)
// =============================================================================

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>

#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Vector3.h>

#include <cmath>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <chrono>

using namespace std::chrono_literals;

class FusedMapNode : public rclcpp::Node
{
public:
    FusedMapNode() : Node("fused_map_node")
    {
        // ── 파라미터 ─────────────────────────────────────────────────────
        vs_          = declare_parameter("voxel_size",      0.15);
        min_range_   = declare_parameter("min_range",       0.3);
        max_range_   = declare_parameter("max_range",       7.0);
        stride_      = declare_parameter("pixel_stride",    4);
        l_occ_       = declare_parameter("l_occ",           0.85);
        l_free_      = declare_parameter("l_free",         -0.40);
        l_max_       = declare_parameter("l_max",           3.5);
        l_min_       = declare_parameter("l_min",          -2.0);
        occ_thresh_  = declare_parameter("occ_thresh",      0.85);
        erase_thresh_= declare_parameter("erase_thresh",   -1.0);
        z_pub_min_   = declare_parameter("z_pub_min",       0.05);
        z_pub_max_   = declare_parameter("z_pub_max",       5.0);
        // ROR(반경 아웃라이어 제거): 26-이웃 중 점유가 이 값 미만이면 고립 노이즈로 보고 발행 제외 (0=off)
        min_neighbors_ = declare_parameter("min_neighbors", 3);
        map_frame_   = declare_parameter("map_frame", std::string("map"));
        double pub_hz= declare_parameter("publish_rate_hz", 5.0);
        depth_topic_ = declare_parameter("depth_topic",
                          std::string("/depth_camera/image_optical"));
        info_topic_  = declare_parameter("camera_info_topic",
                          std::string("/depth_camera/camera_info_optical"));
        out_topic_   = declare_parameter("output_topic",
                          std::string("/fused_map/occupied_voxels"));

        tf_buffer_   = std::make_unique<tf2_ros::Buffer>(get_clock());
        tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

        info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
            info_topic_, rclcpp::SensorDataQoS(),
            std::bind(&FusedMapNode::info_cb, this, std::placeholders::_1));

        depth_sub_ = create_subscription<sensor_msgs::msg::Image>(
            depth_topic_, rclcpp::SensorDataQoS(),
            std::bind(&FusedMapNode::depth_cb, this, std::placeholders::_1));

        cloud_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(
            out_topic_, rclcpp::QoS(1));

        int period_ms = static_cast<int>(1000.0 / std::max(1.0, pub_hz));
        pub_timer_ = create_wall_timer(
            std::chrono::milliseconds(period_ms),
            std::bind(&FusedMapNode::publish_cloud, this));

        RCLCPP_INFO(get_logger(),
            "fused_map_node started (evidence-based 3D occupancy).\n"
            "  depth=%s  info=%s\n"
            "  out=%s  vs=%.3f  range=[%.2f,%.2f]  stride=%d\n"
            "  l_occ=%.2f l_free=%.2f clamp[%.1f,%.1f] occ_th=%.2f",
            depth_topic_.c_str(), info_topic_.c_str(), out_topic_.c_str(),
            vs_, min_range_, max_range_, stride_,
            l_occ_, l_free_, l_min_, l_max_, occ_thresh_);
    }

private:
    // ── 파라미터 ──
    double vs_, min_range_, max_range_;
    int    stride_;
    double l_occ_, l_free_, l_max_, l_min_, occ_thresh_, erase_thresh_;
    double z_pub_min_, z_pub_max_;
    int    min_neighbors_;
    std::string map_frame_, depth_topic_, info_topic_, out_topic_;

    // ── 카메라 내부파라미터 ──
    bool   has_info_ = false;
    double fx_=0, fy_=0, cx_=0, cy_=0;

    // ── 격자 (희소 log-odds) ──
    std::unordered_map<int64_t, float> grid_;
    std::mutex grid_mtx_;

    // ── ROS ──
    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr info_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr      depth_sub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr   cloud_pub_;
    rclcpp::TimerBase::SharedPtr                                  pub_timer_;
    std::unique_ptr<tf2_ros::Buffer>                             tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener>                  tf_listener_;

    // ── 복셀 키 (M=2^17, B=2^16 → ±9.8km @0.15m) ──
    static constexpr int64_t KB = 65536;       // offset
    static constexpr int64_t KM = 131072;      // 2*KB
    inline int64_t key(int ix, int iy, int iz) const {
        return ((int64_t)(ix + KB) * KM + (iy + KB)) * KM + (iz + KB);
    }
    inline int vidx(double w) const { return static_cast<int>(std::floor(w / vs_)); }

    void info_cb(const sensor_msgs::msg::CameraInfo::SharedPtr msg)
    {
        if (has_info_) return;
        fx_ = msg->k[0]; fy_ = msg->k[4]; cx_ = msg->k[2]; cy_ = msg->k[5];
        if (fx_ > 1.0 && fy_ > 1.0) {
            has_info_ = true;
            RCLCPP_INFO(get_logger(),
                "camera_info: fx=%.1f fy=%.1f cx=%.1f cy=%.1f", fx_, fy_, cx_, cy_);
        }
    }

    inline void update_hit(int ix, int iy, int iz)
    {
        int64_t k = key(ix, iy, iz);
        float& l = grid_[k];                 // 없으면 0 으로 생성
        l = std::min(static_cast<float>(l_max_), l + static_cast<float>(l_occ_));
    }

    // free: 이미 있는(과거 점유) 복셀만 깎음. 순수 빈 공간은 저장 안 함.
    inline void update_free(int ix, int iy, int iz)
    {
        auto it = grid_.find(key(ix, iy, iz));
        if (it == grid_.end()) return;
        it->second += static_cast<float>(l_free_);
        if (it->second < static_cast<float>(erase_thresh_))
            grid_.erase(it);
        else
            it->second = std::max(static_cast<float>(l_min_), it->second);
    }

    // 3D DDA (Amanatides–Woo) : C(카메라)→P(표면). 중간=free, 끝=hit.
    void raycast(const tf2::Vector3& C, const tf2::Vector3& P, bool hit)
    {
        int ix = vidx(C.x()), iy = vidx(C.y()), iz = vidx(C.z());
        const int ex = vidx(P.x()), ey = vidx(P.y()), ez = vidx(P.z());

        const double dx = P.x() - C.x(), dy = P.y() - C.y(), dz = P.z() - C.z();
        const int sx = (dx > 0) - (dx < 0);
        const int sy = (dy > 0) - (dy < 0);
        const int sz = (dz > 0) - (dz < 0);

        const double INF = std::numeric_limits<double>::infinity();
        double tDX = (dx != 0.0) ? vs_ / std::fabs(dx) : INF;
        double tDY = (dy != 0.0) ? vs_ / std::fabs(dy) : INF;
        double tDZ = (dz != 0.0) ? vs_ / std::fabs(dz) : INF;

        auto firstBoundary = [&](int i, int s, double c, double d)->double {
            if (d == 0.0) return INF;
            double bx = (static_cast<double>(i) + (s > 0 ? 1.0 : 0.0)) * vs_;
            return (bx - c) / d;   // t in [0,1] 구간 파라미터
        };
        double tMX = firstBoundary(ix, sx, C.x(), dx);
        double tMY = firstBoundary(iy, sy, C.y(), dy);
        double tMZ = firstBoundary(iz, sz, C.z(), dz);

        const int max_steps =
            static_cast<int>(std::sqrt(dx*dx + dy*dy + dz*dz) / vs_) + 3;

        for (int step = 0; step < max_steps; ++step) {
            if (ix == ex && iy == ey && iz == ez) break;  // 끝 복셀 도달
            update_free(ix, iy, iz);
            if (tMX <= tMY && tMX <= tMZ)      { ix += sx; tMX += tDX; }
            else if (tMY <= tMZ)               { iy += sy; tMY += tDY; }
            else                               { iz += sz; tMZ += tDZ; }
        }
        if (hit) update_hit(ex, ey, ez);
    }

    void depth_cb(const sensor_msgs::msg::Image::SharedPtr msg)
    {
        if (!has_info_) return;
        if (msg->encoding != "32FC1") {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                "depth encoding '%s' (expect 32FC1) — skip", msg->encoding.c_str());
            return;
        }

        // TF: map → camera_optical_link (메시지 시각 기준, 짧은 timeout)
        geometry_msgs::msg::TransformStamped ts;
        try {
            ts = tf_buffer_->lookupTransform(
                map_frame_, msg->header.frame_id,
                msg->header.stamp, rclcpp::Duration::from_seconds(0.05));
        } catch (const std::exception& e) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000,
                "TF %s→%s 실패: %s", map_frame_.c_str(),
                msg->header.frame_id.c_str(), e.what());
            return;
        }

        const auto& q = ts.transform.rotation;
        const auto& tr = ts.transform.translation;
        tf2::Matrix3x3 R(tf2::Quaternion(q.x, q.y, q.z, q.w));
        tf2::Vector3   C(tr.x, tr.y, tr.z);

        const int W = msg->width, H = msg->height;
        const int step = msg->step;
        const auto* base = msg->data.data();

        std::lock_guard<std::mutex> lk(grid_mtx_);
        for (int v = 0; v < H; v += stride_) {
            const uint8_t* row = base + static_cast<size_t>(v) * step;
            for (int u = 0; u < W; u += stride_) {
                float z;
                std::memcpy(&z, row + static_cast<size_t>(u) * 4, sizeof(float));
                if (!std::isfinite(z) || z < min_range_) continue;
                bool hit = (z <= max_range_);
                if (!hit) z = max_range_;

                // 광학프레임(x우,y하,z전) 역투영
                double X = (u - cx_) / fx_ * z;
                double Y = (v - cy_) / fy_ * z;
                tf2::Vector3 Pcam(X, Y, z);
                tf2::Vector3 Pmap = R * Pcam + C;
                raycast(C, Pmap, hit);
            }
        }
    }

    void publish_cloud()
    {
        sensor_msgs::msg::PointCloud2 cloud;
        cloud.header.frame_id = map_frame_;
        cloud.header.stamp = get_clock()->now();

        std::vector<std::array<float,4>> pts;
        {
            std::lock_guard<std::mutex> lk(grid_mtx_);
            // ── ROR 1단계: 점유 키 집합 (logodds > occ_thresh) ──
            std::unordered_set<int64_t> occ;
            occ.reserve(grid_.size());
            for (const auto& kv : grid_)
                if (kv.second > static_cast<float>(occ_thresh_))
                    occ.insert(kv.first);

            // ── 2단계: z 범위 + 이웃 수(26-연결) 필터 ──
            //   이웃이 min_neighbors 미만이면 고립 노이즈로 보고 제외.
            pts.reserve(occ.size());
            for (const auto& kv : grid_) {
                if (kv.second <= static_cast<float>(occ_thresh_)) continue;
                int64_t k = kv.first;
                int iz = static_cast<int>(k % KM - KB); k /= KM;
                int iy = static_cast<int>(k % KM - KB); k /= KM;
                int ix = static_cast<int>(k - KB);
                float wz = static_cast<float>((iz + 0.5) * vs_);
                if (wz < z_pub_min_ || wz > z_pub_max_) continue;

                if (min_neighbors_ > 0) {
                    int cnt = 0;
                    for (int dx = -1; dx <= 1 && cnt < min_neighbors_; ++dx)
                    for (int dy = -1; dy <= 1 && cnt < min_neighbors_; ++dy)
                    for (int dz = -1; dz <= 1 && cnt < min_neighbors_; ++dz) {
                        if (dx == 0 && dy == 0 && dz == 0) continue;
                        if (occ.count(key(ix + dx, iy + dy, iz + dz))) ++cnt;
                    }
                    if (cnt < min_neighbors_) continue;   // 고립 노이즈 제거
                }

                float wx = static_cast<float>((ix + 0.5) * vs_);
                float wy = static_cast<float>((iy + 0.5) * vs_);
                pts.push_back({wx, wy, wz, kv.second});
            }
        }

        cloud.height = 1;
        cloud.width  = pts.size();
        cloud.is_dense = true;
        cloud.is_bigendian = false;
        sensor_msgs::PointCloud2Modifier mod(cloud);
        mod.setPointCloud2Fields(4,
            "x", 1, sensor_msgs::msg::PointField::FLOAT32,
            "y", 1, sensor_msgs::msg::PointField::FLOAT32,
            "z", 1, sensor_msgs::msg::PointField::FLOAT32,
            "intensity", 1, sensor_msgs::msg::PointField::FLOAT32);
        mod.resize(pts.size());
        sensor_msgs::PointCloud2Iterator<float> ix_(cloud, "x");
        sensor_msgs::PointCloud2Iterator<float> iy_(cloud, "y");
        sensor_msgs::PointCloud2Iterator<float> iz_(cloud, "z");
        sensor_msgs::PointCloud2Iterator<float> ii_(cloud, "intensity");
        for (const auto& p : pts) {
            *ix_ = p[0]; *iy_ = p[1]; *iz_ = p[2]; *ii_ = p[3];
            ++ix_; ++iy_; ++iz_; ++ii_;
        }
        cloud_pub_->publish(cloud);
    }
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<FusedMapNode>());
    rclcpp::shutdown();
    return 0;
}
