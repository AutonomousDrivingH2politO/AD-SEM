"""Find the visible sides of upright cylinders in RoboSense point clouds."""

from collections import deque
from dataclasses import asdict, dataclass
from math import isfinite, pi, radians, tan
from time import monotonic

import numpy as np
import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py.point_cloud2 import dtype_from_fields
from tf2_ros import Buffer, TransformException, TransformListener
from tf2_sensor_msgs.tf2_sensor_msgs import transform_points


VOXEL_SIZE = 0.06
XYZ_FIELDS = ("x", "y", "z")
TF_WAIT_SECONDS = 0.3
TF_RETRY_SECONDS = 0.02
MAX_PENDING_CLOUDS = 8


@dataclass(frozen=True)
class CylinderFilter:
    """Geometry thresholds in meters, with angles in degrees."""

    radius: float = 0.225
    height: float = 1.10
    ground_z: float = 0.0
    ground_clearance: float = 0.08
    max_range: float = 15.0
    radius_tolerance: float = 0.10
    height_tolerance: float = 0.15
    surface_tolerance: float = 0.04
    cluster_distance: float = 0.20
    vertical_beam_spacing_degrees: float = 1.33
    min_visible_height: float = 0.18
    min_arc_degrees: float = 70.0
    min_cluster_points: int = 12

    def __post_init__(self):
        for name, value in asdict(self).items():
            if not isfinite(value) or (name != "ground_z" and value <= 0):
                raise ValueError(f"{name} must be finite and positive (ground_z may be negative)")
        if self.radius_tolerance >= self.radius:
            raise ValueError("radius_tolerance must be less than radius")
        if self.ground_clearance + self.min_visible_height > self.height:
            raise ValueError("ground_clearance + min_visible_height must fit within height")
        if self.cluster_distance < VOXEL_SIZE:
            raise ValueError(f"cluster_distance must be at least {VOXEL_SIZE} m")
        if self.vertical_beam_spacing_degrees >= 90:
            raise ValueError("vertical_beam_spacing_degrees must be below 90")
        if self.min_arc_degrees >= 360 or self.min_cluster_points < 3:
            raise ValueError("min_arc_degrees must be below 360 and min_cluster_points at least 3")

    def hits(self, points, sensor_xy=(0.0, 0.0)):
        """Return input indices of cylinder hits, with XYZ in the vehicle frame."""
        x, y, z = points.T
        # Match the Juno footprint in nav2_local_costmap.yaml.
        on_vehicle = (-0.443 <= x) & (x <= 2.445) & (np.abs(y) <= 0.608)
        # shortcut: assume a flat road; use a local ground model if slopes cause misses.
        rows = np.flatnonzero(
            np.isfinite(points).all(axis=1)
            & (z > self.ground_z + self.ground_clearance)
            & (np.hypot(x, y) <= self.max_range)
            & ~on_vehicle
        )
        if len(rows) < self.min_cluster_points:
            return rows[:0]

        roi = points[rows]
        _, representatives, voxel = np.unique(
            np.floor(roi / VOXEL_SIZE), axis=0, return_index=True, return_inverse=True
        )
        samples = roi[representatives]
        neighbors = self._neighbors(samples, sensor_xy)
        graph = csr_matrix(
            (np.ones(len(neighbors), dtype=bool), (neighbors[:, 0], neighbors[:, 1])),
            shape=(len(samples), len(samples)),
        )
        _, labels = connected_components(graph, directed=False)
        counts = np.bincount(labels)
        ends = counts.cumsum()
        order = np.argsort(labels)
        roi_labels = labels[voxel]
        hits = np.zeros(len(roi), dtype=bool)
        rng = np.random.default_rng(0)
        max_z = self.ground_z + self.height + self.height_tolerance
        max_width = 2.0 * (self.radius + self.radius_tolerance + self.surface_tolerance)

        # shortcut: touching objects form one cluster; split clusters if this causes misses.
        for label in np.flatnonzero(counts >= self.min_cluster_points):
            cluster = samples[order[ends[label] - counts[label]:ends[label]]]
            if np.ptp(cluster[:, :2], axis=0).max() > max_width + self.cluster_distance:
                continue
            fit = self._fit_circle(cluster, rng)
            if fit is None:
                continue

            center, radius = fit
            indices = np.flatnonzero(roi_labels == label)
            offsets = roi[indices, :2] - center
            surface = np.abs(np.linalg.norm(offsets, axis=1) - radius) <= self.surface_tolerance
            hits[indices[surface & (roi[indices, 2] <= max_z)]] = True
        return rows[hits]

    def _neighbors(self, samples, sensor_xy):
        """Find nearby samples while allowing for wider vertical beam gaps at range."""
        distance = self.cluster_distance
        sensor_range = np.linalg.norm(samples[:, :2] - sensor_xy, axis=1)
        # Leave room for the variation in spacing with elevation and sensor pitch.
        beam_gap = 1.1 * sensor_range * tan(radians(self.vertical_beam_spacing_degrees))
        vertical_distance = np.maximum(distance, beam_gap)
        scaled = samples.astype(float, copy=True)
        scaled[:, 2] *= distance / vertical_distance.max()
        pairs = cKDTree(scaled).query_pairs(distance, output_type="ndarray")
        a, b = pairs.T
        delta = samples[a].astype(float) - samples[b]
        delta[:, 2] *= distance / np.maximum(vertical_distance[a], vertical_distance[b])
        return pairs[np.einsum("ij,ij->i", delta, delta) <= distance ** 2]

    def _fit_circle(self, cluster, rng):
        """Fit a diameter-constrained circle to the projected visible surface."""
        xy = cluster[:, :2]
        origin = xy.mean(axis=0)
        xy = xy - origin
        a, b, c = xy[rng.integers(len(xy), size=(96, 3))].transpose(1, 0, 2)
        u, v = b - a, c - a
        det = 2.0 * (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
        valid = np.abs(det) > 1e-6
        a, u, v, det = a[valid], u[valid], v[valid], det[valid]
        u_sq, v_sq = (u * u).sum(axis=1), (v * v).sum(axis=1)
        offsets = np.column_stack((
            u_sq * v[:, 1] - v_sq * u[:, 1],
            u[:, 0] * v_sq - v[:, 0] * u_sq,
        )) / det[:, None]
        radii = np.linalg.norm(offsets, axis=1)
        valid = np.abs(radii - self.radius) <= self.radius_tolerance
        if not valid.any():
            return None

        centers = a[valid] + offsets[valid]
        residuals = np.abs(
            np.linalg.norm(xy[None, :, :] - centers[:, None, :], axis=2) - radii[valid, None]
        )
        inliers = residuals <= self.surface_tolerance
        support = inliers.sum(axis=1)
        best = support.argmax()
        min_support = max(self.min_cluster_points, 0.65 * len(xy))
        if support[best] < min_support:
            return None

        # Refit on the inliers to avoid relying on the radius from just three hits.
        surface = xy[inliers[best]]
        design = np.column_stack((2.0 * surface, np.ones(len(surface))))
        solution, _, rank, _ = np.linalg.lstsq(design, (surface * surface).sum(axis=1), rcond=None)
        center = solution[:2]
        radius_squared = center @ center + solution[2]
        if rank < 3 or radius_squared <= 0:
            return None
        radius = np.sqrt(radius_squared)
        if abs(radius - self.radius) > self.radius_tolerance:
            return None

        offsets = xy - center
        errors = np.linalg.norm(offsets, axis=1) - radius
        inliers = np.abs(errors) <= self.surface_tolerance
        if inliers.sum() < min_support:
            return None

        z = cluster[inliers, 2]
        max_z = self.ground_z + self.height + self.height_tolerance
        if np.ptp(z) < self.min_visible_height or z.max() > max_z:
            return None

        surface = offsets[inliers]
        angles = np.arctan2(surface[:, 1], surface[:, 0])
        order = np.argsort(angles)
        angles = angles[order]
        gaps = np.diff(np.append(angles, angles[0] + 2.0 * pi))
        gap = gaps.argmax()
        visible_arc = 2.0 * pi - gaps[gap]
        if visible_arc < radians(self.min_arc_degrees):
            return None

        # Start just after the largest gap so each visible face is contiguous.
        ordered_surface = surface[np.roll(order, -(gap + 1))]
        if _fits_corner(ordered_surface, offsets, errors, self.surface_tolerance):
            return None
        return center + origin, radius


def _fits_corner(surface, points, circle_errors, tolerance):
    """Reject two near-perpendicular faces if they fit much better than a circle."""
    min_side = max(4, len(surface) // 6)
    if len(surface) < 2 * min_side:
        return False

    # Score both models on the whole cluster and cap the cost of outliers, e.g. lid hits.
    max_cost = tolerance ** 2
    circle_cost = np.minimum(circle_errors ** 2, max_cost).sum()
    for split in np.linspace(min_side, len(surface) - min_side, 13, dtype=int):
        a, b = surface[:split], surface[split:]
        origins = np.stack((a.mean(axis=0), b.mean(axis=0)))
        a, b = a - origins[0], b - origins[1]
        _, axes = np.linalg.eigh([a.T @ a, b.T @ b])
        normals = axes[:, :, 0]
        if abs(normals[0] @ normals[1]) >= 0.5:
            continue
        distances = np.einsum("ijk,ik->ij", points - origins[:, None, :], normals)
        corner_cost = np.minimum(np.square(distances).min(axis=0), max_cost).sum()
        if corner_cost < 0.75 * circle_cost:
            return True
    return False


def _read_cloud(cloud):
    """Read XYZ and keep a view of each source record, including extra fields."""
    if (cloud.row_step < cloud.width * cloud.point_step
            or len(cloud.data) != cloud.row_step * cloud.height):
        raise ValueError("PointCloud2 row_step or data length is invalid")

    fields = [field for field in cloud.fields if field.name in XYZ_FIELDS]
    if len(fields) != 3 or {field.name for field in fields} != set(XYZ_FIELDS) or any(
        field.count != 1 or field.datatype not in (PointField.FLOAT32, PointField.FLOAT64)
        for field in fields
    ):
        raise ValueError("PointCloud2 must have separate floating-point x, y and z fields")

    dtype = dtype_from_fields(fields, point_step=cloud.point_step)
    dtype = dtype.newbyteorder(">" if cloud.is_bigendian else "<")
    records = np.ndarray(
        (cloud.height, cloud.width),
        dtype=f"V{cloud.point_step}",
        buffer=cloud.data,
        strides=(cloud.row_step, cloud.point_step),
    )
    coordinates = records.view(dtype)
    points = np.column_stack([coordinates[field].ravel() for field in XYZ_FIELDS])
    return records, points


class LidarCylinderDetector(Node):
    """Publish the source hits that match the cylinder geometry."""

    def __init__(self):
        super().__init__("lidar_cylinder_detector")
        defaults = {
            "input_topic": "/rslidar_points",
            "output_topic": "/lidar/cylinder_hits",
            "geometry_frame": "base_link",
            **asdict(CylinderFilter()),
        }
        parameters = self.declare_parameters("", [
            (name, value, ParameterDescriptor(read_only=True))
            for name, value in defaults.items()
        ])
        settings = {parameter.name: parameter.value for parameter in parameters}
        input_topic = settings.pop("input_topic")
        output_topic = settings.pop("output_topic")
        self.geometry_frame = settings.pop("geometry_frame")
        if not self.geometry_frame or self.geometry_frame.startswith("/"):
            raise ValueError("geometry_frame must be a nonempty TF frame without a leading slash")
        if self.resolve_topic_name(input_topic) == self.resolve_topic_name(output_topic):
            raise ValueError("input_topic and output_topic must differ")

        self.geometry = CylinderFilter(**settings)
        self.tf_buffer = Buffer(node=self)
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.pending_clouds = deque(maxlen=MAX_PENDING_CLOUDS)
        self.tf_retry = self.create_timer(
            TF_RETRY_SECONDS, self._publish_pending, clock=Clock(clock_type=ClockType.STEADY_TIME)
        )
        self.publisher = self.create_publisher(PointCloud2, output_topic, 1)
        self.subscription = self.create_subscription(
            PointCloud2, input_topic, self._on_cloud, qos_profile_sensor_data
        )

    def _on_cloud(self, cloud):
        try:
            records, points = _read_cloud(cloud)
        except ValueError as exc:
            self.get_logger().warning(f"Skipping invalid cloud: {exc}", throttle_duration_sec=5.0)
            return

        rows = np.flatnonzero(np.isfinite(points).all(axis=1))
        deadline = monotonic() + TF_WAIT_SECONDS
        self.pending_clouds.append((deadline, cloud, records, rows, points[rows]))
        self._publish_pending()

    def _publish_pending(self):
        """Process scans in arrival order, giving late TF a short time to catch up."""
        while self.pending_clouds:
            deadline, cloud, records, rows, points = self.pending_clouds[0]
            if monotonic() >= deadline:
                self.pending_clouds.popleft()
                self.get_logger().warning(
                    f"Timed out waiting for TF from {cloud.header.frame_id} to "
                    f"{self.geometry_frame} at the cloud timestamp",
                    throttle_duration_sec=5.0,
                )
                continue

            transform = None
            try:
                if cloud.header.frame_id != self.geometry_frame and len(points):
                    transform = self.tf_buffer.lookup_transform(
                        self.geometry_frame, cloud.header.frame_id,
                        Time.from_msg(cloud.header.stamp)
                    ).transform
            except TransformException:
                return
            except ValueError as exc:
                self.get_logger().warning(
                    f"Skipping cloud with invalid timestamp: {exc}", throttle_duration_sec=5.0
                )
            else:
                self._publish_hits(cloud, records, rows, points, transform)
            self.pending_clouds.popleft()

    def _publish_hits(self, cloud, records, rows, points, transform):
        sensor_xy = (0.0, 0.0)
        if transform is not None:
            points = transform_points(points, transform)
            sensor_xy = (transform.translation.x, transform.translation.y)
        hits = rows[self.geometry.hits(points, sensor_xy)]
        data = records[np.unravel_index(hits, records.shape)].tobytes()
        self.publisher.publish(PointCloud2(
            header=cloud.header,
            height=1,
            width=len(hits),
            fields=cloud.fields,
            is_bigendian=cloud.is_bigendian,
            point_step=cloud.point_step,
            row_step=len(data),
            data=data,
            is_dense=cloud.is_dense,
        ))


def main(args=None):
    """Run the detector until ROS shuts down."""
    rclpy.init(args=args)
    node = None
    try:
        node = LidarCylinderDetector()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
