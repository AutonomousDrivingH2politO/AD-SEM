"""Exercise the ROS point-cloud interface of the cylinder detector."""

import time
from copy import deepcopy
from unittest.mock import Mock
from uuid import uuid4

import numpy as np
import pytest
import rclpy
from cylinder_samples import cylinder
from geometry_msgs.msg import TransformStamped
from lidar_obstacle_msgs.msg import ObstacleArray
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from tf2_ros import TransformBroadcaster

from ad_juno import lidar_cylinder_detector
from ad_juno.lidar_cylinder_detector import LidarCylinderDetector


GROUND_Z = -0.35


@pytest.fixture
def isolated_ros(request):
    """Keep test traffic off the production cloud and TF topics."""
    namespace = f"/cylinder_detector_test_{uuid4().hex}"
    args = ["--ros-args", "-r", f"__ns:={namespace}", "-p", f"ground_z:={GROUND_Z}"]
    args += ["-p", "footprint_max_x:=3.0"]
    for topic in ("/rslidar_points", "/lidar/cylinder_hits", "/lidar/objects", "/tf", "/tf_static",
                  "/rosout", "/parameter_events"):
        args += ["-r", f"{topic}:={namespace}{topic}"]
    for override in getattr(request, "param", ()):
        args += ["-p", override]
    rclpy.init(args=args)
    try:
        yield args
    finally:
        rclpy.shutdown()


def wait_until(executor, condition):
    """Wait for DDS discovery or an expected message."""
    deadline = time.monotonic() + 5.0
    while not condition() and time.monotonic() < deadline:
        executor.spin_once(timeout_sec=0.05)
    assert condition()


@pytest.mark.parametrize("late_tf", [False, True], ids=["available_tf", "late_tf"])
def test_detector_uses_scan_time_tf_and_preserves_source_hits(late_tf, monkeypatch, isolated_ros):
    """Use scan-time TF and preserve source records when TF arrives before or after a scan."""
    executor = SingleThreadedExecutor()
    detector = LidarCylinderDetector()
    peer = Node("peer", cli_args=isolated_ros, use_global_arguments=False)
    executor.add_node(detector)
    executor.add_node(peer)
    received = []
    received_objects = []
    publisher = peer.create_publisher(PointCloud2, "/rslidar_points", qos_profile_sensor_data)
    peer.create_subscription(PointCloud2, "/lidar/cylinder_hits", received.append, 1)
    peer.create_subscription(ObstacleArray, "/lidar/objects", received_objects.append, 1)
    broadcaster = TransformBroadcaster(peer)

    try:
        angle = 0.55
        cos, sin = np.cos(angle), np.sin(angle)
        rotation = np.array([[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]])
        translation = np.array([1.2, 0.05, 1.3])
        stamp = Time(seconds=42, nanoseconds=10).to_msg()
        transform = TransformStamped(
            header=Header(frame_id="base_link", stamp=stamp), child_frame_id="rslidar"
        )
        transform.transform.translation.x = float(translation[0])
        transform.transform.translation.y = float(translation[1])
        transform.transform.translation.z = float(translation[2])
        transform.transform.rotation.y = float(np.sin(angle / 2.0))
        transform.transform.rotation.w = float(np.cos(angle / 2.0))
        earlier = deepcopy(transform)
        earlier.header.stamp.sec -= 1
        earlier.transform.translation.z -= 3.0
        newer = deepcopy(transform)
        newer.header.stamp.sec += 1
        newer.transform.translation.z += 3.0
        available = [earlier] if late_tf else [transform, newer]

        wait_until(executor, lambda: broadcaster.pub_tf.get_subscription_count() > 0
                   and publisher.get_subscription_count() > 0
                   and detector.publisher.get_subscription_count() > 0
                   and detector.objects_publisher.get_subscription_count() > 0)
        broadcaster.sendTransform(available)
        wait_until(executor, lambda: all(
            detector.tf_buffer.can_transform(
                "base_link", "rslidar", Time.from_msg(tf.header.stamp)
            )
            for tf in available
        ))

        points = cylinder() + [0.0, 0.0, GROUND_Z]
        fields = [
            PointField(name=name, offset=4 * i, datatype=PointField.FLOAT32, count=1)
            for i, name in enumerate(("x", "y", "z", "intensity"))
        ]
        # A barrier, a stray return and a vehicle hit beside the ground hits.
        height, width, point_step, padding = 8, 19, 16, 8
        first_row = np.column_stack((points[:width, :2], np.full(width, GROUND_Z)))
        first_row[1] = [10.5, -1.0, GROUND_Z + 0.09]
        first_row[2] = [2.8, 0.0, GROUND_Z + 0.6]
        first_row[3:10] = [[9.5, y, 0.4] for y in np.linspace(1.0, 1.6, 7)]
        xyz = (np.vstack((first_row, points)) - translation) @ rotation
        xyz[0] = np.nan
        rows = np.column_stack((xyz, np.arange(len(xyz)))).astype(">f4")
        row_step = width * point_step + padding
        padded_data = b"".join(row.tobytes() + b"\0" * padding for row in np.split(rows, height))
        cloud = PointCloud2(
            header=Header(frame_id="rslidar", stamp=stamp), height=height, width=width,
            fields=fields, is_bigendian=True, point_step=point_step,
            row_step=row_step, data=padded_data, is_dense=False,
        )

        on_cloud = Mock(wraps=detector.subscription.callback)
        publish = Mock(wraps=detector.publisher.publish)
        monkeypatch.setattr(detector.subscription, "callback", on_cloud)
        monkeypatch.setattr(detector.publisher, "publish", publish)
        publisher.publish(cloud)
        if late_tf:
            wait_until(executor, lambda: on_cloud.called)
            assert on_cloud.call_args.args[0].header == cloud.header
            publish.assert_not_called()
            assert not received_objects
            broadcaster.sendTransform(newer)
        wait_until(executor, lambda: len(received) == len(received_objects) == 1)
        output = received.pop()
        assert output.header == cloud.header
        assert output.fields == fields
        assert output.is_bigendian
        assert (output.height, output.width) == (1, len(points))
        assert output.row_step == len(points) * point_step
        assert bytes(output.data) == rows[width:].tobytes()
        objects = received_objects.pop()
        assert objects.header == Header(frame_id="base_link", stamp=stamp)
        pin, *unknowns = sorted(objects.obstacles, key=lambda obj: obj.center.x)
        assert pin.label == "pin"
        assert pin.center.x == pytest.approx(5.0, abs=0.02)
        assert pin.center.y == pytest.approx(0.0, abs=0.02)
        assert pin.radius == pytest.approx(0.225, abs=0.02)
        assert len(unknowns) > 1
        assert all(obj.label == "unknown" and obj.radius <= 0.25 for obj in unknowns)
        assert [obj.center.x for obj in unknowns] == pytest.approx([9.5] * len(unknowns))

        header = Header(frame_id="base_link", stamp=stamp)
        cloud = point_cloud2.create_cloud_xyz32(header, [[4.0, 0.0, GROUND_Z]])
        publisher.publish(cloud)
        wait_until(executor, lambda: len(received) == len(received_objects) == 1)
        assert received[0].header == header
        assert received[0].width == received[0].row_step == 0
        assert not received[0].data
        assert received_objects[0].header == header
        assert not received_objects[0].obstacles
    finally:
        executor.shutdown()
        peer.destroy_node()
        detector.destroy_node()


@pytest.mark.parametrize(
    "isolated_ros", [("min_unknown_points:=140", "max_unknown_radius:=0.075")], indirect=True,
)
def test_unknown_limits_apply_to_published_obstacles(isolated_ros):
    """Drop undersupported unknowns and cover a barrier without filtering its neighboring pin."""
    executor = SingleThreadedExecutor()
    detector = LidarCylinderDetector()
    peer = Node("peer", cli_args=isolated_ros, use_global_arguments=False)
    executor.add_node(detector)
    executor.add_node(peer)
    received = []
    publisher = peer.create_publisher(PointCloud2, "/rslidar_points", qos_profile_sensor_data)
    peer.create_subscription(ObstacleArray, "/lidar/objects", received.append, 1)
    try:
        pin = cylinder() + [0.0, 0.0, GROUND_Z]
        sparse = [[8.0, -1.02, 0.2], [8.0, -1.0, 0.2], [8.0, -0.98, 0.2]]
        samples = np.array([[9.5, 1.0, 0.4], [9.5, 1.18, 0.4], [9.5, 1.36, 0.4]])
        barrier = np.repeat(samples, 50, axis=0)
        assert len(pin) < 140 <= len(barrier)
        header = Header(frame_id="base_link", stamp=Time(seconds=42).to_msg())
        cloud = point_cloud2.create_cloud_xyz32(header, np.vstack((pin, sparse, barrier)))

        wait_until(executor, lambda: publisher.get_subscription_count() > 0
                   and detector.objects_publisher.get_subscription_count() > 0)
        publisher.publish(cloud)
        wait_until(executor, lambda: len(received) == 1)

        assert received[0].header == header
        published_pin, *unknowns = sorted(received[0].obstacles, key=lambda obj: obj.center.x)
        assert published_pin.label == "pin"
        assert published_pin.radius == pytest.approx(0.225, abs=0.02)
        assert len(unknowns) > 1
        assert all(obj.label == "unknown" and obj.radius <= 0.075 for obj in unknowns)
        assert [obj.center.x for obj in unknowns] == pytest.approx([9.5] * len(unknowns))
        y = np.linspace(samples[0, 1], samples[-1, 1], 101)
        distances = np.abs(y[:, None] - np.array([obj.center.y for obj in unknowns]))
        assert (distances <= [obj.radius for obj in unknowns]).any(axis=1).all()
    finally:
        executor.shutdown()
        peer.destroy_node()
        detector.destroy_node()


def test_detector_limits_waiting_scans_and_drops_expired_ones(monkeypatch, isolated_ros):
    """Bound the backlog and avoid publishing stale scans even after TF catches up."""
    detector = LidarCylinderDetector()
    clock = Mock(return_value=100.0)
    monkeypatch.setattr(lidar_cylinder_detector, "monotonic", clock)
    publish = Mock()
    monkeypatch.setattr(detector.publisher, "publish", publish)
    header = Header(frame_id="rslidar", stamp=Time(seconds=42).to_msg())
    cloud = point_cloud2.create_cloud_xyz32(header, cylinder() + [0.0, 0.0, GROUND_Z])

    try:
        limit = lidar_cylinder_detector.MAX_PENDING_CLOUDS
        for _ in range(limit + 2):
            detector._on_cloud(cloud)
        assert len(detector.pending_clouds) == limit

        clock.return_value += lidar_cylinder_detector.TF_WAIT_SECONDS + 0.01
        transform = TransformStamped(
            header=Header(frame_id="base_link", stamp=header.stamp), child_frame_id=header.frame_id
        )
        transform.transform.rotation.w = 1.0
        detector.tf_buffer.set_transform_static(transform, "test")
        detector._publish_pending()
        publish.assert_not_called()
        assert not detector.pending_clouds

        detector._on_cloud(cloud)
        publish.assert_called_once()
        assert publish.call_args.args[0].width == cloud.width
    finally:
        detector.destroy_node()
