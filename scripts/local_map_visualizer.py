#!/usr/bin/env python3
"""
local_map_visualizer.py  (numpy-vectorized, optimized)

nvblox ESDF PointCloud2 를 받아 드론 주변 로컬 윈도우(반경/Z-band) +
장애물 표면 근접(distance <= max_distance) 셀만 남겨 /local_map/esdf 로
재발행하는 *시각화 전용* 노드.

이전 버전은 100k 점을 순수 파이썬(pc2.read_points) + 디버그 print 로
파싱해 원본 ESDF 속도의 절반(~2Hz)밖에 못 따라가 RViz 에서 끊겨 보였다.
이 버전은 np.frombuffer 구조화 dtype 으로 한 번에 파싱하고 디버그 print 를
제거해 원본 속도(4~9Hz)를 따라간다. 출력 메시지 포맷은 동일.
"""

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy

from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header

# PointField datatype -> numpy dtype
_PF_TO_NP = {
    PointField.INT8:    np.int8,
    PointField.UINT8:   np.uint8,
    PointField.INT16:   np.int16,
    PointField.UINT16:  np.uint16,
    PointField.INT32:   np.int32,
    PointField.UINT32:  np.uint32,
    PointField.FLOAT32: np.float32,
    PointField.FLOAT64: np.float64,
}


class LocalMapVisualizer(Node):
    def __init__(self):
        super().__init__('local_map_visualizer')

        self.declare_parameter('esdf_topic', '/nvblox_node/static_esdf_pointcloud')
        self.declare_parameter('odom_topic', '/bridge/odom')
        self.declare_parameter('out_topic',  '/local_map/esdf')
        self.declare_parameter('frame_id',   'map')
        self.declare_parameter('local_radius', 5.0)
        self.declare_parameter('z_below',      1.0)
        self.declare_parameter('z_above',      2.0)
        self.declare_parameter('max_distance', 1.5)

        self.esdf_topic   = self.get_parameter('esdf_topic').get_parameter_value().string_value
        self.odom_topic   = self.get_parameter('odom_topic').get_parameter_value().string_value
        self.out_topic    = self.get_parameter('out_topic').get_parameter_value().string_value
        self.frame_id     = self.get_parameter('frame_id').get_parameter_value().string_value
        self.local_radius = float(self.get_parameter('local_radius').value)
        self.z_below      = float(self.get_parameter('z_below').value)
        self.z_above      = float(self.get_parameter('z_above').value)
        self.max_distance = float(self.get_parameter('max_distance').value)

        self.have_pose = False
        self.px = 0.0
        self.py = 0.0
        self.pz = 0.0

        # cache the parsed input dtype (fields rarely change between msgs)
        self._cached_key = None      # (point_step, tuple(fields))
        self._cached_dtype = None

        in_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,                 # only the latest cloud matters for viz
        )
        out_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.create_subscription(Odometry, self.odom_topic, self.odom_cb, 10)
        self.create_subscription(PointCloud2, self.esdf_topic, self.esdf_cb, in_qos)
        self.pub = self.create_publisher(PointCloud2, self.out_topic, out_qos)

        self.get_logger().info(
            f"local_map_visualizer (numpy) started.\n"
            f"  esdf={self.esdf_topic} (RELIABLE, depth=1)\n"
            f"  out ={self.out_topic}\n"
            f"  R={self.local_radius:.1f}m, z=[-{self.z_below:.1f},+{self.z_above:.1f}], "
            f"d_max={self.max_distance:.2f}m"
        )

    def odom_cb(self, msg: Odometry):
        self.px = msg.pose.pose.position.x
        self.py = msg.pose.pose.position.y
        self.pz = msg.pose.pose.position.z
        self.have_pose = True

    def _input_dtype(self, msg: PointCloud2):
        """Structured numpy dtype matching the cloud layout (itemsize=point_step)."""
        key = (msg.point_step,
               tuple((f.name, f.offset, f.datatype) for f in msg.fields))
        if key == self._cached_key:
            return self._cached_dtype
        names, formats, offsets = [], [], []
        for f in msg.fields:
            np_t = _PF_TO_NP.get(f.datatype)
            if np_t is None:
                continue
            names.append(f.name)
            formats.append(np_t)
            offsets.append(f.offset)
        dt = np.dtype({'names': names, 'formats': formats,
                       'offsets': offsets, 'itemsize': msg.point_step})
        self._cached_key, self._cached_dtype = key, dt
        return dt

    def esdf_cb(self, msg: PointCloud2):
        if not self.have_pose or msg.width == 0 or msg.height == 0:
            return

        dt = self._input_dtype(msg)
        if 'x' not in dt.names:
            return
        arr = np.frombuffer(msg.data, dtype=dt)

        x = arr['x'].astype(np.float32, copy=False)
        y = arr['y'].astype(np.float32, copy=False)
        z = arr['z'].astype(np.float32, copy=False)
        has_int = 'intensity' in dt.names
        inten = (arr['intensity'].astype(np.float32, copy=False)
                 if has_int else np.zeros(x.shape[0], dtype=np.float32))

        finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        dx = x - self.px
        dy = y - self.py
        dz = z - self.pz
        mask = finite
        mask &= (dx * dx + dy * dy) <= (self.local_radius * self.local_radius)
        mask &= (dz >= -self.z_below) & (dz <= self.z_above)
        if has_int:
            abs_d = np.abs(inten)
            mask &= abs_d < 999.0
            mask &= abs_d <= self.max_distance

        if not np.any(mask):
            self._publish(np.empty((0, 4), dtype=np.float32), msg.header.stamp)
            return

        out = np.empty((int(np.sum(mask)), 4), dtype=np.float32)
        out[:, 0] = x[mask]
        out[:, 1] = y[mask]
        out[:, 2] = z[mask]
        out[:, 3] = inten[mask]
        self._publish(out, msg.header.stamp)

    def _publish(self, buf: np.ndarray, stamp):
        """buf: (n,4) float32 [x,y,z,intensity]."""
        n = buf.shape[0]
        header = Header()
        header.stamp = stamp
        header.frame_id = self.frame_id

        cloud = PointCloud2()
        cloud.header       = header
        cloud.height       = 1
        cloud.width        = n
        cloud.fields = [
            PointField(name='x',         offset=0,  datatype=PointField.FLOAT32, count=1),
            PointField(name='y',         offset=4,  datatype=PointField.FLOAT32, count=1),
            PointField(name='z',         offset=8,  datatype=PointField.FLOAT32, count=1),
            PointField(name='intensity', offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        cloud.is_bigendian = False
        cloud.point_step   = 16
        cloud.row_step     = 16 * n
        cloud.is_dense     = True
        cloud.data         = np.ascontiguousarray(buf).tobytes()
        self.pub.publish(cloud)


def main():
    rclpy.init()
    node = LocalMapVisualizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
