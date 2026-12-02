"""Find the visible sides of upright cylinders in RoboSense point clouds."""

from collections import deque
from dataclasses import asdict
from time import monotonic

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from lidar_obstacle_msgs.msg import Obstacle, ObstacleArray
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py.point_cloud2 import dtype_from_fields
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformException, TransformListener
from tf2_sensor_msgs.tf2_sensor_msgs import transform_points


from ad_juno import cylinder_filter


XYZ_FIELDS = ("x", "y", "z")
TF_WAIT_SECONDS = 0.3
TF_RETRY_SECONDS = 0.02
MAX_PENDING_CLOUDS = 8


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
    """Publish clustered obstacles and an optional cloud of source pin hits."""

    def __init__(self):
        super().__init__("lidar_cylinder_detector")
        defaults = {
            "input_topic": "/rslidar_points",
            "output_topic": "/lidar/cylinder_hits",
            "objects_topic": "/lidar/objects",
            "geometry_frame": "base_link",
            **asdict(cylinder_filter.CylinderFilter()),
        }
        descriptions = {
            "ground_z": (
                "Ground elevation in meters in geometry_frame. Set from the measured vehicle "
                "geometry and calibrated LiDAR mount TF. Zero assumes a ground-level frame."
            ),
            "footprint_min_x": "Rear x boundary in meters; match the vehicle costmap footprint.",
            "footprint_max_x": "Front x boundary in meters; match the vehicle costmap footprint.",
            "footprint_half_width": "Half-width in meters; match the vehicle costmap footprint.",
            "min_pin_top_height": "Minimum observed top above ground_z in meters for a pin.",
            "min_unknown_points": "Minimum number of returns in an unknown obstacle cluster.",
            "max_unknown_radius": (
                "Maximum published radius in meters for an unknown obstacle; "
                f"at least {cylinder_filter.VOXEL_SIZE / 2} m (half the voxel size)."
            ),
        }
        parameters = self.declare_parameters("", [
            (name, value, ParameterDescriptor(read_only=True,
                                              description=descriptions.get(name, "")))
            for name, value in defaults.items()
        ])
        settings = {parameter.name: parameter.value for parameter in parameters}
        input_topic = settings.pop("input_topic")
        output_topic = settings.pop("output_topic")
        objects_topic = settings.pop("objects_topic")
        self.geometry_frame = settings.pop("geometry_frame")
        if not self.geometry_frame or self.geometry_frame.startswith("/"):
            raise ValueError("geometry_frame must be a nonempty TF frame without a leading slash")
        topics = [self.resolve_topic_name(topic) for topic in (input_topic, objects_topic)]
        if output_topic:
            topics.append(self.resolve_topic_name(output_topic))
        if len(topics) != len(set(topics)):
            raise ValueError("input_topic, objects_topic and output_topic must differ")

        self.geometry = cylinder_filter.CylinderFilter(**settings)
        if cylinder_filter.crop_and_voxelize is None:
            self.get_logger().warning("LiDAR crop/voxel backend: NumPy fallback")
        else:
            self.get_logger().info("LiDAR crop/voxel backend: native C++")
        self.tf_buffer = Buffer(node=self)
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.pending_clouds = deque(maxlen=MAX_PENDING_CLOUDS)
        self.tf_retry = self.create_timer(
            TF_RETRY_SECONDS, self._publish_pending, clock=Clock(clock_type=ClockType.STEADY_TIME)
        )
        self.objects_publisher = self.create_publisher(ObstacleArray, objects_topic, 1)
        self.publisher = (
            self.create_publisher(PointCloud2, output_topic, 1) if output_topic else None
        )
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
                self._publish_obstacles(cloud, records, rows, points, transform)
            self.pending_clouds.popleft()

    def _publish_obstacles(self, cloud, records, rows, points, transform):
        sensor_xy = (0.0, 0.0)
        if transform is not None:
            points = transform_points(points, transform)
            sensor_xy = (transform.translation.x, transform.translation.y)
        obstacles, hits = self.geometry.detect(
            points, sensor_xy, include_hits=self.publisher is not None
        )
        self.objects_publisher.publish(ObstacleArray(
            header=Header(stamp=cloud.header.stamp, frame_id=self.geometry_frame),
            obstacles=[
                Obstacle(center=Point(x=obj.center[0], y=obj.center[1], z=obj.center[2]),
                         radius=obj.radius, label=obj.label)
                for obj in obstacles
            ],
        ))
        if self.publisher is None:
            return

        hits = rows[hits]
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
