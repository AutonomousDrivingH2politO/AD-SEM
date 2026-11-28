#!/usr/bin/env python3
"""
roi_filter_bafe.py - LiDAR region of interest with parameters.

Same as lidar_perception/roi_filter.py, but the box limits are ROS parameters. The original keeps
|y| <= 5 m, which on a 4-lane road (about 14 m wide) hides obstacles two lanes away; the CARLA
launch uses y_half 10 m.

Parameters (LiDAR frame, x forward, y left, z up):
  input_topic   /carla/ego/lidar/point_cloud
  output_topic  /lidar/roi
  x_min, x_max  0.0, 30.0   [m]
  y_half        10.0        [m]  keeps |y| <= y_half
  z_min, z_max  -2.0, 2.0   [m]  (sensor frame: a sensor tilted down sees far points at large z,
                            the CARLA launch uses -4 / 5)
  min_range     0.0         [m]  drop points closer than this (own vehicle body, sensor housing)
"""
import numpy as np
import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2


class RoiFilterBafe(Node):
    def __init__(self):
        super().__init__("roi_filter_bafe")
        any_type = ParameterDescriptor(dynamic_typing=True)  # accept 10 as well as 10.0

        def num(name, default):
            return float(self.declare_parameter(name, default, any_type).value)

        input_topic = self.declare_parameter("input_topic", "/carla/ego/lidar/point_cloud").value
        output_topic = self.declare_parameter("output_topic", "/lidar/roi").value
        self.x_min, self.x_max = num("x_min", 0.0), num("x_max", 30.0)
        self.y_half = num("y_half", 10.0)
        self.z_min, self.z_max = num("z_min", -2.0), num("z_max", 2.0)
        self.min_range = num("min_range", 0.0)

        self.sub = self.create_subscription(PointCloud2, input_topic, self.callback, qos_profile_sensor_data)
        self.pub = self.create_publisher(PointCloud2, output_topic, qos_profile_sensor_data)
        self.counter = 0
        self.get_logger().info(
            f"{input_topic} -> {output_topic} | x {self.x_min:.1f}..{self.x_max:.1f} m, "
            f"|y| <= {self.y_half:.1f} m, z {self.z_min:.1f}..{self.z_max:.1f} m, range >= {self.min_range:.1f} m")

    def callback(self, msg):
        xyz = point_cloud2.read_points_numpy(msg, field_names=["x", "y", "z"], skip_nans=True)
        mask = ((xyz[:, 0] >= self.x_min) & (xyz[:, 0] <= self.x_max)
                & (np.abs(xyz[:, 1]) <= self.y_half)
                & (xyz[:, 2] >= self.z_min) & (xyz[:, 2] <= self.z_max))
        if self.min_range > 0.0:
            mask &= (xyz ** 2).sum(axis=1) >= self.min_range ** 2
        filtered = xyz[mask].astype(np.float32)
        self.pub.publish(point_cloud2.create_cloud_xyz32(msg.header, filtered))
        self.counter += 1
        if self.counter % 30 == 0:
            self.get_logger().info(f"Input: {len(xyz)} | Output: {len(filtered)}")


def main(args=None):
    rclpy.init(args=args)
    node = RoiFilterBafe()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()