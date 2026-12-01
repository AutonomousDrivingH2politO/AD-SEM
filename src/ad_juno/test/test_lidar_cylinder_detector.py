"""Exercise partial cylinder geometry and the ROS point-cloud interface."""

import time
from copy import deepcopy
from unittest.mock import Mock
from uuid import uuid4

import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from tf2_ros import TransformBroadcaster

from ad_juno import lidar_cylinder_detector
from ad_juno.lidar_cylinder_detector import CylinderFilter, LidarCylinderDetector


def cylinder(x=5.0, y=0.0, radius=0.225, bottom=0.32, top=0.92, arc=110.0, layers=7):
    """Generate a noisy partial view of a cylinder's side."""
    angles, z = np.meshgrid(
        np.deg2rad(np.linspace(180.0 - arc / 2.0, 180.0 + arc / 2.0, 19)),
        np.linspace(bottom, top, layers),
    )
    points = np.column_stack((x + radius * np.cos(angles.ravel()),
                              y + radius * np.sin(angles.ravel()), z.ravel()))
    return points + np.random.default_rng(42).normal(0.0, 0.003, points.shape)


def test_finds_two_partial_cylinders_and_prunes_vehicle():
    """Keep side hits for both obstacles and exclude vehicle returns."""
    targets = np.vstack((cylinder(), cylinder(x=8.0, y=2.0)))
    vehicle = cylinder(x=1.5)
    stray = [[5.0, 0.0, 0.6], [np.nan, 0.0, 0.5]]
    cloud = np.vstack((targets, vehicle, stray))
    np.testing.assert_array_equal(CylinderFilter().hits(cloud), np.arange(len(targets)))


def test_prunes_ground_hits_close_to_a_cylinder():
    """Exclude the low row even when it could join the detected cylinder."""
    points = cylinder(bottom=0.04, top=0.75, layers=8)
    expected = np.flatnonzero(points[:, 2] > 0.08)
    np.testing.assert_array_equal(CylinderFilter().hits(points), expected)


def test_rejects_a_cylinder_above_the_maximum_height():
    """Reject the tall cluster but accept its lower surface alone."""
    # Keep layers 0.10 m apart so the tall surface stays in one cluster.
    tall = cylinder(bottom=0.25, top=1.75, layers=16)
    within_height = tall[tall[:, 2] < 1.20]
    geometry = CylinderFilter()
    np.testing.assert_array_equal(geometry.hits(within_height), np.arange(len(within_height)))
    assert geometry.hits(tall).size == 0


def test_rejects_a_matching_cylinder_beyond_maximum_range():
    """Keep the nearer cylinder and exclude the identical distant surface."""
    near = cylinder(x=14.5)
    far = near + [2.0, 0.0, 0.0]
    hits = CylinderFilter().hits(np.vstack((near, far)))
    np.testing.assert_array_equal(hits, np.arange(len(near)))


def test_finds_cylinder_near_the_target_radius():
    """Treat 0.45 m as the diameter; accept a 0.24 m radius."""
    points = cylinder(radius=0.24)
    np.testing.assert_array_equal(CylinderFilter().hits(points), np.arange(len(points)))


def test_finds_cylinder_across_separated_lidar_rings():
    """Keep side hits even when adjacent vertical beams are over 0.20 m apart."""
    distance, radius, sensor_height = 10.0, 0.225, 1.45
    azimuth = np.deg2rad(0.2 * np.arange(-15, 16))
    elevation = np.deg2rad(-25.0 + 1.33 * np.arange(32))
    discriminant = radius**2 - (distance * np.sin(azimuth))**2
    intersects = discriminant >= 0.0
    azimuth = azimuth[intersects]
    # The nearer solution is the first intersection in the horizontal plane.
    ranges = distance * np.cos(azimuth) - np.sqrt(discriminant[intersects])
    x, y = ranges * np.cos(azimuth), ranges * np.sin(azimuth)
    z = sensor_height + np.tan(elevation)[:, None] * ranges
    rings, beams = np.nonzero((0.0 <= z) & (z <= 1.10))
    points = np.column_stack((x[beams], y[beams], z[rings, beams]))
    assert len(points) == 65
    np.testing.assert_array_equal(CylinderFilter().hits(points), np.arange(len(points)))


@pytest.mark.parametrize("points", [
    cylinder(radius=0.45),
    cylinder(top=0.85, bottom=0.78),
    cylinder(arc=36.0),
    np.random.default_rng(2).uniform([3.0, -3.0, 0.15], [12.0, 3.0, 1.0], size=(30, 3)),
])
def test_rejects_nonmatching_surfaces(points):
    """Reject the wrong radius, height, arc, and isolated noise."""
    assert CylinderFilter().hits(points).size == 0


def test_rejects_a_wall():
    """Reject a noisy short wall that is small enough to reach the circle fit."""
    y, z = np.meshgrid(np.linspace(-0.4, 0.4, 18), np.linspace(0.15, 1.1, 13))
    wall = np.column_stack((np.full(y.size, 4.0), y.ravel(), z.ravel()))
    wall += np.random.default_rng(8).normal(0.0, 0.012, wall.shape)
    assert CylinderFilter().hits(wall).size == 0


def test_rejects_a_box_corner():
    """Reject the two visible faces of a square box at a 45-degree angle."""
    face_extent = 0.60 / np.sqrt(2)
    y, z = np.meshgrid(np.linspace(-face_extent, face_extent, 37), np.linspace(0.15, 1.05, 10))
    corner = np.column_stack((4.0 + np.abs(y.ravel()), y.ravel(), z.ravel()))
    assert CylinderFilter().hits(corner).size == 0


@pytest.fixture
def isolated_ros():
    """Keep test traffic off the production cloud and TF topics."""
    namespace = f"/cylinder_detector_test_{uuid4().hex}"
    args = ["--ros-args", "-r", f"__ns:={namespace}"]
    for topic in ("/rslidar_points", "/lidar/cylinder_hits", "/tf", "/tf_static",
                  "/rosout", "/parameter_events"):
        args += ["-r", f"{topic}:={namespace}{topic}"]
    rclpy.init(args=args)
    try:
        yield args
    finally:
        rclpy.shutdown()


@pytest.mark.parametrize("late_tf", [False, True], ids=["available_tf", "late_tf"])
def test_detector_uses_scan_time_tf_and_preserves_source_hits(late_tf, monkeypatch, isolated_ros):
    """Use scan-time TF and preserve source records when TF arrives before or after a scan."""
    executor = SingleThreadedExecutor()
    detector = LidarCylinderDetector()
    peer = Node("peer", cli_args=isolated_ros, use_global_arguments=False)
    executor.add_node(detector)
    executor.add_node(peer)
    received = []
    publisher = peer.create_publisher(PointCloud2, "/rslidar_points", qos_profile_sensor_data)
    peer.create_subscription(PointCloud2, "/lidar/cylinder_hits", received.append, 1)
    broadcaster = TransformBroadcaster(peer)

    def wait_until(condition):
        deadline = time.monotonic() + 5.0
        while not condition() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.05)
        assert condition()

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

        wait_until(lambda: broadcaster.pub_tf.get_subscription_count() > 0
                   and publisher.get_subscription_count() > 0
                   and detector.publisher.get_subscription_count() > 0)
        broadcaster.sendTransform(available)
        wait_until(lambda: all(
            detector.tf_buffer.can_transform(
                "base_link", "rslidar", Time.from_msg(tf.header.stamp)
            )
            for tf in available
        ))

        points = cylinder()
        fields = [
            PointField(name=name, offset=4 * i, datatype=PointField.FLOAT32, count=1)
            for i, name in enumerate(("x", "y", "z", "intensity"))
        ]
        # A nonmatching row before the cylinder and padding at the end of each row.
        height, width, point_step, padding = 8, 19, 16, 8
        z_ground = np.column_stack((points[:width, :2], np.zeros(width)))
        xyz = (np.vstack((z_ground, points)) - translation) @ rotation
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
            wait_until(lambda: on_cloud.called)
            assert on_cloud.call_args.args[0].header == cloud.header
            publish.assert_not_called()
            broadcaster.sendTransform(newer)
        wait_until(lambda: len(received) == 1)
        output = received.pop()
        assert output.header == cloud.header
        assert output.fields == fields
        assert output.is_bigendian
        assert (output.height, output.width) == (1, len(points))
        assert output.row_step == len(points) * point_step
        assert bytes(output.data) == rows[width:].tobytes()

        header = Header(frame_id="base_link", stamp=stamp)
        cloud = point_cloud2.create_cloud_xyz32(header, [[4.0, 0.0, 0.0]])
        publisher.publish(cloud)
        wait_until(lambda: len(received) == 1)
        assert received[0].header == header
        assert received[0].width == received[0].row_step == 0
        assert not received[0].data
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
    cloud = point_cloud2.create_cloud_xyz32(header, cylinder())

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
