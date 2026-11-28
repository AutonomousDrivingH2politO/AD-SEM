#!/usr/bin/env python3
"""
path_planning_bafe.py - Lateral control from the segmented road mask (pure pursuit),
drop-in alternative to path_planning. Run EITHER this node OR the original one, not both.

Pipeline per segmented frame (unchanged from the original):
  mask -> BEV (utils_path.processing_mask) -> road edges (Canny)
       -> midpoint of the road on the BEV row ~7.5 m ahead
       -> lateral offset [m] -> pure pursuit steering angle [deg]

Changes compared to path_planning:
  1) uses utils_path_bafe: works with utils_path versions returning 3 or 4 values, and does
     not crash when LANE_PIXELS is not known yet (first frames)
  2) an exception in the path computation skips that frame instead of killing the node
     (the previous steering command stays active). If it fails max_consecutive_failures
     frames in a row the exception is re-raised, so the node dies loudly like the original
     instead of silently never steering.
  3) frames arriving before the first RGB image are skipped (processing_mask needs it), and
     RGB frames are resized to 1280x720 (utils_path's BEV and border mask assume that size;
     other camera resolutions used to fail on every frame)
  4) DEBUG / SHOW no longer crash (undefined 'data' variable and debug folders fixed)
"""
import math
import os
from datetime import datetime

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float64

from shared_objects.ROS_utils import Topics, SHOW
from shared_objects.utils_path_bafe import processing_mask, computing_lateral_distance

MAX_STEER_DEG = 40.0
MASK_HW = (720, 1280)  # utils_path's BEV calibration and the seg node's mask size


class PathPlanningNodeBafe(Node):
    def __init__(self):
        super().__init__('path_planning_bafe')
        self.bridge = CvBridge()
        self.counter = 0
        # Numeric parameters accept both 12 and 12.0 on the command line
        num = lambda name, default: float(self.declare_parameter(
            name, default, ParameterDescriptor(dynamic_typing=True)).value)
        self.DEBUG = self.declare_parameter('debug_save', False).value   # save frames/logs to ./DEBUG
        self.speed = num('speed', 10.0)
        self.wheelbase = num('wheelbase', 1.6)
        self.gain = num('lookahead_gain', 0.0)  # added to the longitudinal distance
        self.max_failures = max(1, int(num('max_consecutive_failures', 5)))
        self.failures = 0
        self.cv_image = None
        self.last_mask = None

        self.topic_names = Topics().topic_names

        # Publishers
        self.steer_pub = self.create_publisher(Float64, self.topic_names["steering"], 1)
        self.req_speed_pub = self.create_publisher(Float64, self.topic_names["requested_speed"], 1)
        self.goal_pub = self.create_publisher(PoseStamped, self.topic_names["goal"], 1)

        # Subscribers
        self.create_subscription(Image, self.topic_names["segmented_image"], self.image_callback, 1)
        self.create_subscription(Image, self.topic_names["RGB_image"], self.original_image_callback, 1)

        # Initial speed request (same as the original node)
        self.req_speed_pub.publish(Float64(data=self.speed))

        if self.DEBUG:
            self.logs_folder, self.output_folder, self.frames_folder = self.set_debug_folders()

    def set_debug_folders(self):
        folder = os.path.join(os.getcwd(), "DEBUG", datetime.now().strftime("%Y_%m_%d_%H_%M_%S"))
        logs_folder = os.path.join(folder, "logs")
        output_folder = os.path.join(folder, "output")
        frames_folder = os.path.join(folder, "frames")
        for d in (logs_folder, output_folder, frames_folder):
            os.makedirs(d, exist_ok=True)
        return logs_folder, output_folder, frames_folder

    def original_image_callback(self, msg):
        img = self.bridge.imgmsg_to_cv2(msg, "rgb8")
        if img.shape[:2] != MASK_HW:
            img = cv2.resize(img, MASK_HW[::-1])
        self.cv_image = img

    def image_callback(self, msg):
        if self.cv_image is None:
            # processing_mask needs one RGB frame to build its BEV border mask
            self.get_logger().warning("No RGB image yet, skipping segmented frame", throttle_duration_sec=2.0)
            return
        mask = self.bridge.imgmsg_to_cv2(msg, "mono8")
        self.last_mask = mask

        try:
            line_edges = processing_mask(mask, self.cv_image, show=False)
            lateral, longitudinal, curvature, midpoints = computing_lateral_distance(line_edges, show=False)
        except Exception as e:
            # Transient error: skip this frame, the previous steering command stays active.
            # Persistent error: re-raise so the node dies loudly (like the original) and a
            # supervisor/respawn notices, instead of silently never publishing steering.
            self.failures += 1
            self.get_logger().error(
                f"Path computation failed ({self.failures}/{self.max_failures}), frame skipped: "
                f"{type(e).__name__}: {e}")
            if self.failures >= self.max_failures:
                raise
            return
        self.failures = 0

        # Draw the target point (last) and the other midpoints for debugging
        if midpoints:
            target = midpoints[-1]
            cv2.circle(line_edges, tuple(int(v) for v in target[::-1]), 2, 255, 5)
            for pt in midpoints[:-1]:
                cv2.circle(line_edges, tuple(int(v) for v in pt[::-1]), 2, 200, 3)

        steer_deg = self.pure_pursuit_deg(lateral, longitudinal)

        if self.DEBUG:
            self.save_debug_images(line_edges, steer_deg, curvature, longitudinal)
        if SHOW:
            self.show_images(line_edges)

        self.steer_pub.publish(Float64(data=steer_deg))

    def pure_pursuit_deg(self, lateral, longitudinal):
        """
        Pure pursuit: delta = atan(2 * L * y / ld^2), with ld^2 = x^2 + y^2,
        x = longitudinal distance to the target, y = lateral offset of the target.
        +/-inf means the road was lost on one side -> full lock.
        """
        if lateral == -np.inf:
            return -MAX_STEER_DEG
        if lateral == np.inf:
            return MAX_STEER_DEG
        ld_sq = (longitudinal + self.gain) ** 2 + lateral ** 2
        return math.degrees(math.atan2(2 * self.wheelbase * lateral, ld_sq))

    def _debug_panel(self, line_edges):
        rgb = cv2.resize(self.cv_image, (540, 360))
        mask = cv2.resize(self.last_mask, (540, 360))
        edges = cv2.resize(line_edges, (540, 360))
        return np.hstack((cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                          cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR),
                          cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)))

    def save_debug_images(self, line_edges, steer_deg, curvature, longitudinal):
        cv2.imwrite(os.path.join(self.frames_folder, f"frame_{self.counter}.png"),
                    cv2.cvtColor(self.cv_image, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(self.output_folder, f"output_{self.counter}.png"), self._debug_panel(line_edges))
        with open(os.path.join(self.logs_folder, f"log_{self.counter}.txt"), "w") as f:
            f.write(f"{self.counter}: curvature: {curvature} - longitudinal_distance: {longitudinal} "
                    f"- steering_deg: {steer_deg}\n")
        self.counter += 1

    def show_images(self, line_edges):
        cv2.imshow("path_planning_bafe", self._debug_panel(line_edges))
        cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    node = PathPlanningNodeBafe()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("path_planning_bafe shutting down.")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()