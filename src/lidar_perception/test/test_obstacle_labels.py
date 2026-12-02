# Copyright 2026 AutonomousDrivingH2politO
# SPDX-License-Identifier: Apache-2.0

"""Exercise labels through the team CARLA ROI and obstacle detector."""

from math import cos, radians, sin
from time import monotonic
from uuid import uuid4

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from lidar_obstacle_msgs.msg import ObstacleArray
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from visualization_msgs.msg import Marker, MarkerArray

from ad_juno.roi_filter_bafe import RoiFilterBafe
from lidar_perception.obstacle_detector import ObstacleDetector


def _scene():
    x, y = np.meshgrid(np.linspace(2.0, 17.0, 90), np.linspace(-4.0, 4.0, 50))
    ground = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))

    angle, height = np.meshgrid(np.deg2rad(np.linspace(120, 240, 36)),
                                np.linspace(0.25, 1.10, 25))
    pin = np.column_stack((8.0 + 0.225 * np.cos(angle.ravel()),
                           0.225 * np.sin(angle.ravel()), height.ravel()))
    angle, height = np.meshgrid(np.linspace(0, 2 * np.pi, 40),
                                np.linspace(0.19, 0.6, 14))
    radius = 0.30 * (1.0 - height.ravel() / 0.65)
    cone = np.column_stack((6.0 + radius * np.cos(angle.ravel()),
                            -2.0 + radius * np.sin(angle.ravel()), height.ravel()))

    y, z = np.meshgrid(np.linspace(-1.0, 1.0, 30), np.linspace(0.25, 1.15, 15))
    wall = np.column_stack((np.full(y.size, 13.0), y.ravel(), z.ravel()))
    touching_pin = pin + (4.8, 0.0, 0.0)
    x, z = np.meshgrid(np.linspace(4.0, 14.0, 101), np.linspace(0.25, 1.15, 10))
    barrier = np.column_stack((x.ravel(), np.full(x.size, 3.0), z.ravel()))
    scene = np.vstack((ground, pin, cone, wall, touching_pin, barrier, [[15.0, -3.0, 0.6]]))
    return ground, scene


def test_team_roi_publishes_all_obstacles_with_labels():
    """Keep unknown points and old outputs while fitting raw pin returns in the road plane."""
    namespace = f"/team_lidar_test_{uuid4().hex}"
    args = ["--ros-args", "-r", f"__ns:={namespace}"]
    for topic in ("/carla/ego/lidar/point_cloud", "/lidar/roi", "/lidar/objects",
                  "/lidar/obstacles", "/lidar/boxes", "/tf", "/tf_static", "/rosout",
                  "/parameter_events"):
        args += ["-r", f"{topic}:={namespace}{topic}"]

    rclpy.init(args=args)
    executor = SingleThreadedExecutor()
    roi, detector, peer = RoiFilterBafe(), ObstacleDetector(), Node("peer")
    for node in (roi, detector, peer):
        executor.add_node(node)
    try:
        frame_id = "emx"
        source = peer.create_publisher(
            PointCloud2, "/carla/ego/lidar/point_cloud", qos_profile_sensor_data
        )
        clouds, boxes, objects = [], [], []
        peer.create_subscription(PointCloud2, "/lidar/obstacles", clouds.append,
                                 qos_profile_sensor_data)
        peer.create_subscription(MarkerArray, "/lidar/boxes", boxes.append, 10)
        peer.create_subscription(ObstacleArray, "/lidar/objects", objects.append, 10)

        ground, scene = _scene()
        pitch = radians(7)
        c, s = cos(pitch), sin(pitch)
        rotation = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        deadline = monotonic() + 5.0
        publishers = (source, roi.pub, detector.cloud_pub, detector.box_pub, detector.objects_pub)
        while not all(pub.get_subscription_count() for pub in publishers):
            assert monotonic() < deadline, "test topic subscriptions did not match"
            executor.spin_once(timeout_sec=0.02)

        for sequence, points in enumerate((scene, ground), 1):
            for ns, x in ((0, 0.0), (200_000_000, 0.8)):
                origin = np.array([x, 0.0, 1.20])
                header = Header(frame_id=frame_id, stamp=Time(seconds=sequence,
                                                              nanoseconds=ns).to_msg())
                tf = TransformStamped(header=Header(frame_id="odom", stamp=header.stamp),
                                      child_frame_id=frame_id)
                tf.transform.translation.x = x
                tf.transform.translation.z = origin[2]
                tf.transform.rotation.y = sin(pitch / 2)
                tf.transform.rotation.w = cos(pitch / 2)
                detector.tf_buffer.set_transform(tf, "test")
                sensor_points = ((points - origin) @ rotation).astype(np.float32)
                source.publish(point_cloud2.create_cloud_xyz32(header, sensor_points))

            deadline = monotonic() + 5.0
            while min(len(clouds), len(boxes), len(objects)) < sequence:
                assert monotonic() < deadline, "missing obstacle output"
                executor.spin_once(timeout_sec=0.02)
            assert objects[-1].header == clouds[-1].header == header
            assert boxes[-1].markers[0].action == Marker.DELETEALL

        assert len([item for item in objects[0].obstacles if item.label == "pin"]) == 1
        for x, y, label in ((8.0, 0.0, "pin"), (6.0, -2.0, "unknown"),
                            (13.0, 0.0, "unknown"), (15.0, -3.0, "unknown")):
            for item in objects[0].obstacles:
                center = np.array([item.center.x, item.center.y, item.center.z])
                xy = (center @ rotation.T + origin)[:2]
                if item.label == label and np.linalg.norm(xy - (x, y)) < 0.3:
                    break
            else:
                raise AssertionError(f"missing {label} at {(x, y)}")
            if label == "pin":
                assert abs(item.radius - 0.225) < 0.03

        unknowns = [item for item in objects[0].obstacles if item.label == "unknown"]
        radii = np.array([item.radius for item in unknowns])
        assert (radii <= 0.25).all()
        centers = np.array([(item.center.x, item.center.y, item.center.z) for item in unknowns])
        road_xy = (centers @ rotation.T + origin)[:, :2]
        trackside = road_xy[:, 1] > 2.0
        barrier_centers, barrier_radii = road_xy[trackside], radii[trackside]
        assert len(barrier_centers) > 1
        assert (barrier_centers[:, 1] - barrier_radii > 0.0).all()
        span = np.linspace([4.0, 3.0], [14.0, 3.0], 1001)
        distances = np.linalg.norm(span[:, None, :] - barrier_centers, axis=2)
        assert (distances <= barrier_radii).any(axis=1).all()

        assert clouds[0].width > 0
        assert any(box.type == Marker.CUBE for box in boxes[0].markers if box.action == Marker.ADD)
        assert not objects[1].obstacles and clouds[1].width == 0
        assert len(boxes[1].markers) == 1
    finally:
        executor.shutdown()
        for node in (peer, detector, roi):
            node.destroy_node()
        rclpy.shutdown()
