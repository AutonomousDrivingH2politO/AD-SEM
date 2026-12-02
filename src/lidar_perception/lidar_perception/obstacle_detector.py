import numpy as np
import open3d as o3d
import rclpy

from geometry_msgs.msg import Point
from lidar_obstacle_msgs.msg import Obstacle, ObstacleArray
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformListener, TransformException
from visualization_msgs.msg import Marker, MarkerArray

from ad_juno.cylinder_filter import MAX_UNKNOWN_RADIUS, CylinderFilter, cover_unknown


CLUSTER_COLORS = [
    (0.0, 1.0, 0.2),
    (1.0, 0.9, 0.0),
    (0.4, 0.3, 1.0),
    (0.0, 0.8, 1.0),
    (1.0, 0.2, 0.5),
]


def matrix_from_transform(transform):
    """Return R, t so p_target = R @ p_source + t."""
    q = transform.rotation
    quat = np.array([q.x, q.y, q.z, q.w], dtype=np.float64)
    norm = np.linalg.norm(quat)
    if norm < 1e-12:
        raise ValueError("Invalid TF quaternion")
    x, y, z, w = quat / norm

    rotation = np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ], dtype=np.float64)
    t = transform.translation
    translation = np.array([t.x, t.y, t.z], dtype=np.float64)
    return rotation, translation


class ObstacleDetector(Node):
    def __init__(self):
        super().__init__("obstacle_detector")

        self.declare_parameter("deskew_enabled", True)
        self.deskew_enabled = bool(self.get_parameter("deskew_enabled").value)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.sub = self.create_subscription(
            PointCloud2, "/lidar/roi", self.callback, qos_profile_sensor_data
        )
        self.cloud_pub = self.create_publisher(
            PointCloud2, "/lidar/obstacles", qos_profile_sensor_data
        )
        self.box_pub = self.create_publisher(MarkerArray, "/lidar/boxes", 10)
        self.objects_pub = self.create_publisher(ObstacleArray, "/lidar/objects", 1)
        self.pin_filter = CylinderFilter()

        self.scan_parts = []  # list of (timestamp_ns, xyz, header)
        self.scan_window_ns = 200_000_000
        self.last_stamp_ns = None
        self.frame_count = 0
        self.get_logger().info(f"Deskew enabled: {self.deskew_enabled}")

    def callback(self, msg):
        stamp_ns = (
            msg.header.stamp.sec * 1_000_000_000
            + msg.header.stamp.nanosec
        )
        points = point_cloud2.read_points_numpy(
            msg, field_names=["x", "y", "z"], skip_nans=True
        ).astype(np.float64)

        if self.last_stamp_ns is not None and stamp_ns < self.last_stamp_ns:
            self.get_logger().warn("Simulation time reset: clearing scan buffer")
            self.scan_parts.clear()
            self.tf_buffer.clear()
        self.last_stamp_ns = stamp_ns

        if len(points):
            self.scan_parts.append((stamp_ns, points, msg.header))
        if not self.scan_parts:
            return

        first_time = self.scan_parts[0][0]
        if stamp_ns - first_time < self.scan_window_ns:
            return

        # Freeze one ~200 ms window and allow TF a little time to arrive.
        end_idx = next(
            (i for i, part in enumerate(self.scan_parts)
             if part[0] - first_time >= self.scan_window_ns),
            None,
        )
        if end_idx is None:
            return

        window = self.scan_parts[:end_idx + 1]
        reference_header = window[-1][2]

        if self.deskew_enabled:
            try:
                transforms = [
                    self.tf_buffer.lookup_transform(
                        "odom", part[2].frame_id,
                        Time.from_msg(part[2].stamp)
                    )
                    for part in window
                ]
            except TransformException as exc:
                # Never silently use a different timestamp (e.g. latest TF).
                # Wait for a later callback; drop outdated data after 1 s.
                if stamp_ns - window[-1][0] > 1_000_000_000:
                    self.get_logger().warn(f"Dropping window: TF unavailable: {exc}")
                    del self.scan_parts[:end_idx + 1]
                return

            rotations_translations = [
                matrix_from_transform(t.transform) for t in transforms
            ]
            ref_r, ref_t = rotations_translations[-1]
            corrected = []
            for (_, xyz, _), (rot, pos) in zip(window, rotations_translations):
                points_odom = xyz @ rot.T + pos
                points_ref = (points_odom - ref_t) @ ref_r
                corrected.append(points_ref)
            combined = np.concatenate(corrected, axis=0)
            motion = max(
                np.linalg.norm(pos - ref_t)
                for _, pos in rotations_translations
            )
        else:
            combined = np.concatenate([part[1] for part in window], axis=0)
            motion = 0.0

        del self.scan_parts[:end_idx + 1]
        self.frame_count += 1
        if self.frame_count % 10 == 0:
            self.get_logger().info(
                f"Deskew={self.deskew_enabled} | scan parts={len(window)} "
                f"| motion across window={motion:.3f} m"
            )

        self.process_cloud(combined, reference_header)

    def clear_boxes(self):
        markers = MarkerArray()
        marker = Marker()
        marker.action = Marker.DELETEALL
        markers.markers.append(marker)
        return markers

    def process_cloud(self, xyz, header):
        if len(xyz) < 100:
            self.box_pub.publish(self.clear_boxes())
            return

        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(xyz)
        # Keep the existing voxel grid but retain the raw returns for the pin fit.
        voxel_size = 0.15
        sampled, _, source_rows = cloud.voxel_down_sample_and_trace(
            voxel_size, cloud.get_min_bound() - voxel_size / 2.0,
            cloud.get_max_bound() + voxel_size / 2.0,
        )
        samples = np.asarray(sampled.points)

        candidates = samples[samples[:, 2] < -0.5]
        if len(candidates) < 100:
            self.get_logger().warn("Not enough ground candidates")
            self.box_pub.publish(self.clear_boxes())
            return

        ground_cloud = o3d.geometry.PointCloud()
        ground_cloud.points = o3d.utility.Vector3dVector(candidates)
        plane, _ = ground_cloud.segment_plane(
            distance_threshold=0.18, ransac_n=3, num_iterations=150
        )
        normal = np.asarray(plane[:3])
        norm = np.linalg.norm(normal)
        if norm < 1e-12 or abs(normal[2]) / norm < 0.9:
            self.get_logger().warn("Ground plane not horizontal")
            self.box_pub.publish(self.clear_boxes())
            return

        distances = np.abs(samples @ normal + plane[3]) / norm
        # With a downward-tilted LiDAR, distant road points can be high in sensor Z.
        obstacle_voxels = np.flatnonzero(distances >= 0.18)
        obstacles = samples[obstacle_voxels]

        obstacle_msg = point_cloud2.create_cloud_xyz32(
            header, obstacles.astype(np.float32)
        )
        self.cloud_pub.publish(obstacle_msg)

        # Fit in a ground-level frame; publish the center back in the scan frame.
        direction = np.copysign(1.0, normal[2]) / norm
        normal = normal * direction
        ground_origin = -plane[3] * direction * normal
        forward = np.array([1.0, 0.0, 0.0]) - normal[0] * normal
        forward /= np.linalg.norm(forward)
        ground_basis = np.column_stack((forward, np.cross(normal, forward), normal))

        markers = self.clear_boxes()
        objects = ObstacleArray(header=header)
        labels = np.full(len(obstacles), -1)
        if len(obstacles) >= 10:
            obs_cloud = o3d.geometry.PointCloud()
            obs_cloud.points = o3d.utility.Vector3dVector(obstacles)
            labels = np.asarray(obs_cloud.cluster_dbscan(eps=0.7, min_points=10))
        num_clusters = max(0, int(labels.max()) + 1) if len(labels) else 0

        for cluster_id in range(num_clusters):
            members = labels == cluster_id
            cluster = obstacles[members]
            rows = np.concatenate([source_rows[i] for i in obstacle_voxels[members]])
            level_points = (xyz[rows] - ground_origin) @ ground_basis
            fit = self.pin_filter.classify_cluster(level_points)
            circles = (fit,)
            if fit.label == "unknown" and fit.radius > MAX_UNKNOWN_RADIUS:
                circles = cover_unknown(level_points)
            for circle in circles:
                location = np.asarray(circle.center) @ ground_basis.T + ground_origin
                objects.obstacles.append(Obstacle(
                    center=Point(x=float(location[0]), y=float(location[1]), z=float(location[2])),
                    radius=circle.radius, label=circle.label,
                ))
            if len(cluster) < 10:
                continue
            minimum, maximum = cluster.min(axis=0), cluster.max(axis=0)
            center = (minimum + maximum) / 2.0
            size = maximum - minimum

            box = Marker()
            box.header = header
            box.ns = "lidar_obstacles"
            box.id = cluster_id
            box.type = Marker.CUBE
            box.action = Marker.ADD
            box.pose.position.x = float(center[0])
            box.pose.position.y = float(center[1])
            box.pose.position.z = float(center[2])
            box.pose.orientation.w = 1.0
            box.scale.x = max(float(size[0]), 0.05)
            box.scale.y = max(float(size[1]), 0.05)
            box.scale.z = max(float(size[2]), 0.05)
            box.color.r, box.color.g, box.color.b = 1.0, 0.4, 0.0
            box.color.a = 0.12
            markers.markers.append(box)

            r, g, b = CLUSTER_COLORS[cluster_id % len(CLUSTER_COLORS)]
            points_marker = Marker()
            points_marker.header = header
            points_marker.ns = "dbscan_clusters"
            points_marker.id = cluster_id
            points_marker.type = Marker.POINTS
            points_marker.action = Marker.ADD
            points_marker.pose.orientation.w = 1.0
            points_marker.scale.x = 0.15
            points_marker.scale.y = 0.15
            points_marker.color.r = r
            points_marker.color.g = g
            points_marker.color.b = b
            points_marker.color.a = 1.0
            points_marker.points = [
                Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
                for p in cluster
            ]
            markers.markers.append(points_marker)

            if self.frame_count % 10 == 0:
                self.get_logger().info(
                    f"Cluster {cluster_id}: {len(cluster)} points | "
                    f"center={center.round(2)} | size={size.round(2)}"
                )

        # DBSCAN noise still represents returns above the ground; keep each occupied voxel.
        for i in obstacle_voxels[labels < 0]:
            points = (xyz[np.asarray(source_rows[i])] - ground_origin) @ ground_basis
            minimum, maximum = points.min(axis=0), points.max(axis=0)
            center = ((minimum + maximum) / 2.0) @ ground_basis.T + ground_origin
            objects.obstacles.append(Obstacle(
                center=Point(x=float(center[0]), y=float(center[1]), z=float(center[2])),
                radius=float(np.linalg.norm(maximum[:2] - minimum[:2]) / 2.0), label="unknown",
            ))
        self.objects_pub.publish(objects)
        self.box_pub.publish(markers)
        if self.frame_count % 10 == 0:
            self.get_logger().info(
                f"Non-ground: {len(obstacles)} | Clusters: {num_clusters}"
            )


def main(args=None):
    rclpy.init(args=args)
    node = ObstacleDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
