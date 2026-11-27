#!/usr/bin/env python3
"""
Road segmentation node (TwinLiteNet+), drop-in alternative to seg_node.

Same inputs/outputs as the original seg_node:
  subscribes  topic_names["RGB_image"]        (sensor_msgs/Image)
  publishes   topic_names["segmented_image"]  (sensor_msgs/Image, mono8, 1280x720, 0/255)
  publishes   topic_names["model_enable"]     (std_msgs/Bool heartbeat, 1 Hz)
so path planning works unchanged. Run EITHER this node OR the original seg_node, not both.

Changes compared to seg_node:
  1) RGB input to the model (the old preprocessing swapped it to BGR)      -> utils_model_bafe
  2) new road post-processing (hysteresis, optional hole filling,
     largest component last)                                              -> road_postproc_bafe
  3) weights path and TwinLiteNet+ location are parameters (the default still points to the
     vehicle computer's path; pass -p weights:=... on other machines)
  4) frame skip and the post-processing thresholds are parameters

Parameters:
  weights               path to TwinLiteNet+ large.pth
  twinlite_root         TwinLiteNetPlus repo, used only if shared_objects.TwinLiteNetPlus is missing
  segmentation_mode     'road' or 'road_lane' (lane mask OR-ed into the road mask, as before)
  use_new_postproc      true: road_postproc_bafe, false: old preprocessing_mask (A/B test)
  fill_holes            fill holes / splitting strips inside the road (default TRUE).
                        This is what fixes patched / cracked roads: without it a road fully
                        split by a strip is still reduced to its larger half.
                        NOTE: if you will use segmentation also for obstacle avoidance, close that
                        (-p fill_holes:=false). It removes obstacles inside the road and can fill
                        narrow medians / islands / fork gore areas.
  max_hole_saturation   holes with higher mean HSV saturation are not filled (orange cones)
  p_high, p_low         hysteresis thresholds on the road probability (0.5 / 0.4)
  close_px              morphological closing kernel size in pixels (7)
  row_gaps              also fill narrow strips that split the road (true)
  max_gap_frac          max strip width as a fraction of the row's road width (0.25)
  max_hole_frac         max filled region area as a fraction of the image (0.05)
  process_every_n       process every N-th camera frame
  input_topic / output_topic   override the default topics if needed
  debug                 verbose logging

Example:
  ros2 run <pkg> seg_node_bafe --ros-args -p weights:=$HOME/Downloads/TwinLiteNetPlus_weights/large.pth \
      -p process_every_n:=1
"""
import os
import sys
import time
from argparse import Namespace

import cv2
import rclpy
import torch
from cv_bridge import CvBridge
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Bool

from shared_objects.ROS_utils import Topics, SHOW
from shared_objects.utils_model import preprocessing_mask
from shared_objects.utils_model_bafe import preprocess_twin_rgb
from shared_objects.road_postproc_bafe import postprocess_road

try:
    from shared_objects.TwinLiteNetPlus.model.model import TwinLiteNetPlus
except ModuleNotFoundError:
    TwinLiteNetPlus = None  # not vendored on this machine; loaded from twinlite_root instead

DEFAULT_WEIGHTS = ('/home/bylogix/AD-SEM/src/shared_objects/src/shared_objects/'
                   'TwinLiteNetPlus/pretrained/twinliteplus_pretrained/large.pth')
MASK_HW = (720, 1280)  # path planning's BEV calibration expects 1280x720 masks


def load_twinliteplus_class(twinlite_root):
    """Return the TwinLiteNetPlus class from shared_objects, or from the repo at twinlite_root."""
    if TwinLiteNetPlus is not None:
        return TwinLiteNetPlus
    root = os.path.expanduser(twinlite_root)
    if not os.path.isfile(os.path.join(root, 'model', 'model.py')):
        raise RuntimeError(f"TwinLiteNetPlus not found: not in shared_objects and not in twinlite_root='{root}'")
    # The repo uses 'from model import config', so its root must be on sys.path while importing.
    # Remove it afterwards so the repo's top-level files (utils.py, const.py, ...) do not
    # shadow other modules imported later.
    sys.path.insert(0, root)
    try:
        from model.model import TwinLiteNetPlus as cls
    finally:
        sys.path.remove(root)
    return cls


def load_model(weights, twinlite_root, half=False):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_twinliteplus_class(twinlite_root)(Namespace(config='large')).to(device)
    model.load_state_dict(torch.load(os.path.expanduser(weights), map_location=device))
    model.eval()
    if half:
        model.half()
    return model, device


class SegNodeBafe(Node):
    def __init__(self):
        super().__init__('seg_node_bafe')
        self.bridge = CvBridge()
        topic_names = Topics().topic_names

        p = lambda name, default: self.declare_parameter(name, default).value
        # Numeric parameters accept both 120 and 120.0 on the command line
        # (a double parameter overridden with an int would otherwise fail at startup in Humble).
        num = lambda name, default: float(self.declare_parameter(
            name, default, ParameterDescriptor(dynamic_typing=True)).value)
        weights = p('weights', DEFAULT_WEIGHTS)
        twinlite_root = p('twinlite_root', '~/TwinLiteNetPlus')
        self.segmentation_mode = p('segmentation_mode', 'road_lane')
        self.use_new_postproc = p('use_new_postproc', True)
        # NOTE: if you will use segmentation also for obstacle avoidance, close that (-p fill_holes:=false)
        self.fill_holes = p('fill_holes', True)
        self.max_hole_saturation = num('max_hole_saturation', 80.0)
        self.p_high = num('p_high', 0.5)
        self.p_low = num('p_low', 0.4)
        self.close_px = int(num('close_px', 7))
        self.row_gaps = p('row_gaps', True)
        self.max_gap_frac = num('max_gap_frac', 0.25)
        self.max_hole_frac = num('max_hole_frac', 0.05)
        self.process_every_n = max(1, int(num('process_every_n', 9)))
        self.half = p('half', False)
        input_topic = p('input_topic', topic_names['RGB_image'])
        output_topic = p('output_topic', topic_names['segmented_image'])
        self.debug = p('debug', False)

        self.model, self.device = load_model(weights, twinlite_root, self.half)
        self.get_logger().info(
            f"Model loaded on {self.device} | mode={self.segmentation_mode} "
            f"new_postproc={self.use_new_postproc} fill_holes={self.fill_holes} "
            f"max_hole_saturation={self.max_hole_saturation} p_high={self.p_high} p_low={self.p_low} "
            f"every_n={self.process_every_n}")
        if self.fill_holes:
            self.get_logger().warning(
                "fill_holes is ON: obstacles inside the road (pedestrians, grey cars) are removed from the "
                "mask, and narrow medians / traffic islands / fork gore areas can be filled. "
                "If you will use segmentation also for obstacle avoidance, close that (-p fill_holes:=false).")
        elif self.use_new_postproc:
            self.get_logger().info("fill_holes is OFF: a road fully split by a crack strip is still reduced "
                                   "to its larger half (same as the old code).")

        self.seg_img_pub = self.create_publisher(Image, output_topic, 10)
        self.model_enable_pub = self.create_publisher(Bool, topic_names['model_enable'], 10)
        self.create_subscription(Image, input_topic, self.image_callback, 10)

        # Heartbeat: tells the rest of the stack that the model is up (same as the original node).
        self.enable_msg = Bool()
        self.enable_msg.data = True
        self.model_enable_pub.publish(self.enable_msg)
        self.create_timer(1.0, lambda: self.model_enable_pub.publish(self.enable_msg))

        self.count = 0
        self.get_logger().info(f"Listening on {input_topic}, publishing {output_topic}")

    def image_callback(self, msg):
        self.count += 1
        if self.count % self.process_every_n != 0:
            return
        try:
            rgb = self.bridge.imgmsg_to_cv2(msg, 'rgb8')
        except Exception as e:
            self.get_logger().error(f"CvBridge error: {e}")
            return

        t0 = time.time()
        input_tensor, dw, dh = preprocess_twin_rgb(rgb, 'twinplus', half=self.half)
        with torch.no_grad():
            seg_road, seg_lane = self.model(input_tensor)
        t_model = time.time() - t0

        if self.use_new_postproc:
            mask = postprocess_road(
                seg_road,
                out_hw=MASK_HW,
                # same rounding as letterbox() uses for (top, bottom) and (left, right) padding
                pad_tb=(int(round(dh - 0.1)), int(round(dh + 0.1))),
                pad_lr=(int(round(dw - 0.1)), int(round(dw + 0.1))),
                p_high=self.p_high,
                p_low=self.p_low,
                close_px=self.close_px,
                fill_holes=self.fill_holes,
                max_hole_frac=self.max_hole_frac,
                row_gaps=self.row_gaps,
                max_gap_frac=self.max_gap_frac,
                # the colour image is only needed by the saturation check of the filling step
                rgb=cv2.resize(rgb, MASK_HW[::-1]) if self.fill_holes else None,
                max_hole_saturation=self.max_hole_saturation,
            )
        else:
            mask = preprocessing_mask(seg_road, dw, dh, orig_shape=rgb.shape[:2], show=SHOW, improve=True)

        if self.segmentation_mode == 'road_lane' and seg_lane is not None:
            lane_mask = preprocessing_mask(seg_lane, dw, dh, orig_shape=rgb.shape[:2], show=SHOW, improve=False)
            mask = cv2.bitwise_or(mask, lane_mask)

        try:
            out = self.bridge.cv2_to_imgmsg(mask, 'mono8')
            out.header = msg.header  # keep timestamp and frame_id
            self.seg_img_pub.publish(out)
        except Exception as e:
            self.get_logger().error(f"Error publishing segmented image: {e}")

        if self.debug:
            self.get_logger().info(f"model {t_model * 1000:.0f} ms | total {(time.time() - t0) * 1000:.0f} ms")


def main(args=None):
    rclpy.init(args=args)
    node = SegNodeBafe()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("seg_node_bafe shutting down.")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()