#!/usr/bin/env python3
"""
Debug/recording node: OLD vs NEW segmentation side by side, live.

For every RGB frame (live camera or ros2 bag play) it runs the model twice:
  OLD : BGR input (the original bug) + old utils_model.preprocessing_mask
  NEW : RGB input (utils_model_bafe) + road_postproc_bafe.postprocess_road
In 'road_lane' mode the lane mask is OR-ed into both, like the seg nodes do.
Defaults and post-processing parameters match seg_node_bafe (fill_holes defaults to true;
NOTE: if you will use segmentation also for obstacle avoidance, close that with -p fill_holes:=false).
Both masks go through utils_path exactly like path planning does, and the BEV row used
for steering (~7.5 m ahead), the detected edges, the chosen midpoint and the steering
angle are drawn. It does NOT publish on the topics used by the driving stack.

Published topics (view with rqt_image_view):
  /debug/compare  single 3x2 grid
                  top:    RGB      | OLD seg  | NEW seg
                  bottom: OLD BEV  | NEW BEV  | info panel
  /debug/seg_old, /debug/seg_new (mono8)
  /debug/bev_old, /debug/bev_new (bgr8)

NEW seg panel colours: white = road in both, GREEN = road only in NEW, RED = road only in OLD.
(Green/red are a diff between the two pipelines, not "what the filling step did".)
BEV panels: red = edges seen by path planning, yellow line = steering row,
white tick = vehicle centre, magenta = chosen edge pair, green dot = target midpoint.

Recording: if save_dir is set, writes compare.mp4 + steering.csv (+ PNG per frame when
save_frames:=true) into a timestamped sub-folder.

Run:
  python3 seg_compare_node_bafe.py --ros-args \
      -p weights:=$HOME/Downloads/TwinLiteNetPlus_weights/large.pth -p save_dir:=$HOME/seg_debug
"""
import csv
import math
import os
import sys
import time
from argparse import Namespace
from datetime import datetime

import cv2
import numpy as np
import rclpy
import torch
from cv_bridge import CvBridge
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image

from shared_objects.utils_model import preprocessing_mask
from shared_objects.utils_model_bafe import preprocess_twin_rgb
from shared_objects.road_postproc_bafe import postprocess_road
import shared_objects.utils_path_bafe as upb

up = upb.base  # the original utils_path module (holds the global state)
PW, PH = 640, 360  # panel size
MASK_HW = (720, 1280)


def load_twinliteplus_class(twinlite_root):
    try:
        from shared_objects.TwinLiteNetPlus.model.model import TwinLiteNetPlus
        return TwinLiteNetPlus, "shared_objects"
    except ModuleNotFoundError:
        pass
    root = os.path.expanduser(twinlite_root)
    if not os.path.isfile(os.path.join(root, "model", "model.py")):
        raise RuntimeError(f"TwinLiteNetPlus not found: {root} (check the twinlite_root parameter)")
    sys.path.insert(0, root)  # needed only while importing ('from model import config')
    try:
        from model.model import TwinLiteNetPlus
    finally:
        sys.path.remove(root)
    return TwinLiteNetPlus, root


class PathEval:
    """
    Runs utils_path like path planning does. utils_path keeps state in module globals,
    so the "previous frame" state of the OLD and NEW pipelines is stored separately and
    swapped in before each call. The pixel->metre scale (LANE_PIXELS) is shared on purpose.
    """
    KEYS = ("LATERAL_DISTANCE", "prev_curvature")

    def __init__(self, wheelbase=1.6):
        self.wheelbase = wheelbase
        self.states = {}

    def run(self, mask, rgb720, variant):
        st = self.states.setdefault(variant, {"LATERAL_DISTANCE": 0, "prev_curvature": None})
        for k in self.KEYS:
            setattr(up, k, st[k])
        out = {"edges": None, "pair": None, "lat": float("nan"), "steer": float("nan"), "err": ""}
        try:
            edges = upb.processing_mask(mask, rgb720, show=False)
            out["edges"] = edges
            lat, lon, _, _ = upb.computing_lateral_distance(edges, show=False)
            out["pair"] = upb.computing_mid_point(edges, up.Y_METERS[7.5])
            if lat == -np.inf:
                out["lat"], out["steer"] = lat, -40.0
            elif lat == np.inf:
                out["lat"], out["steer"] = lat, 40.0
            elif lat is not None:
                out["lat"] = float(lat)
                out["steer"] = math.degrees(math.atan2(2 * self.wheelbase * lat, lon ** 2 + lat ** 2))
        except Exception as e:
            out["err"] = f"{type(e).__name__}: {e}"
        finally:
            for k in self.KEYS:
                st[k] = getattr(up, k)
        return out


def label(img, text, color=(0, 255, 255)):
    cv2.rectangle(img, (0, 0), (img.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img


def seg_diff_panel(new, old):
    """white = road in both, green = only in NEW, red = only in OLD."""
    vis = np.zeros((*new.shape, 3), np.uint8)
    n, o = new > 0, old > 0
    vis[n & o] = (255, 255, 255)
    vis[n & ~o] = (0, 200, 0)
    vis[~n & o] = (0, 0, 220)
    return vis


def bev_panel(mask, ev):
    mtx, dist = up.load_camera_calib(sim=up.SIMULATION)
    bev = up.eye_bird_view(mask, mtx, dist)
    vis = cv2.cvtColor(bev, cv2.COLOR_GRAY2BGR) // 2
    h, w = bev.shape[:2]
    if ev["edges"] is not None:
        thick = cv2.dilate(ev["edges"], np.ones((5, 5), np.uint8))  # thicker so it is visible
        vis[thick > 0] = (0, 0, 255)
    y = up.Y_METERS[7.5]
    cv2.line(vis, (0, y), (w, y), (0, 255, 255), 2)
    cv2.line(vis, (w // 2, y - 25), (w // 2, y + 25), (255, 255, 255), 3)
    pair = ev["pair"]
    if isinstance(pair, tuple) and len(pair) == 2:
        x0, x1 = int(pair[0]), int(pair[1])
        for x in (x0, x1):
            cv2.circle(vis, (x, y), 9, (255, 0, 255), -1)
        cv2.circle(vis, ((x0 + x1) // 2, y), 13, (0, 255, 0), -1)
    return vis


def info_panel(lines):
    img = np.zeros((PH, PW, 3), np.uint8)
    for i, (txt, col) in enumerate(lines):
        cv2.putText(img, txt, (12, 36 + i * 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    return img


def fmt(v, unit=""):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if isinstance(v, float) and math.isinf(v):
        return "+inf" if v > 0 else "-inf"
    return f"{v:+.2f}{unit}"


class SegCompareNodeBafe(Node):
    def __init__(self):
        super().__init__("seg_compare_bafe")
        p = lambda name, default: self.declare_parameter(name, default).value
        num = lambda name, default: float(self.declare_parameter(
            name, default, ParameterDescriptor(dynamic_typing=True)).value)
        self.image_topic = p("image_topic", "/zed/zed_node/rgb/color/rect/image")
        weights = os.path.expanduser(p("weights", ""))
        twinlite_root = p("twinlite_root", "~/TwinLiteNetPlus")
        self.segmentation_mode = p("segmentation_mode", "road_lane")
        self.fill_holes = p("fill_holes", True)  # same default as seg_node_bafe
        self.max_hole_sat = num("max_hole_saturation", 80.0)
        self.pp_kwargs = dict(p_high=num("p_high", 0.5), p_low=num("p_low", 0.4),
                              close_px=int(num("close_px", 7)), row_gaps=p("row_gaps", True),
                              max_gap_frac=num("max_gap_frac", 0.25), max_hole_frac=num("max_hole_frac", 0.05))
        save_dir = p("save_dir", "")
        self.save_frames = p("save_frames", False)
        self.video_fps = num("video_fps", 4.0)

        if not weights or not os.path.isfile(weights):
            raise RuntimeError(f"'weights' parameter is not a valid file: '{weights}'")
        cls, src = load_twinliteplus_class(twinlite_root)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = cls(Namespace(config="large")).to(self.device)
        self.model.load_state_dict(torch.load(weights, map_location=self.device))
        self.model.eval()
        self.get_logger().info(f"Model loaded ({src}) on {self.device}")

        self.bridge = CvBridge()
        self.path = PathEval()
        self.frame = 0

        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Image, self.image_topic, self.cb, qos)
        self.pub = {k: self.create_publisher(Image, f"/debug/{k}", 1)
                    for k in ("compare", "seg_old", "seg_new", "bev_old", "bev_new")}

        self.out_dir = None
        self.writer = None
        self.csv_file = None
        if save_dir:
            self.out_dir = os.path.join(os.path.expanduser(save_dir), datetime.now().strftime("%Y%m%d_%H%M%S"))
            os.makedirs(os.path.join(self.out_dir, "frames") if self.save_frames else self.out_dir, exist_ok=True)
            self.csv_file = open(os.path.join(self.out_dir, "steering.csv"), "w", newline="")
            self.csv = csv.writer(self.csv_file)
            self.csv.writerow(["frame", "stamp", "steer_old", "steer_new", "lat_m_old", "lat_m_new",
                               "mask_diff_pct", "err_old", "err_new"])
            self.get_logger().info(f"Recording to: {self.out_dir}")
        self.get_logger().info(f"Listening on {self.image_topic} -> open /debug/compare in rqt_image_view")

    def cb(self, msg):
        t0 = time.time()
        rgb = self.bridge.imgmsg_to_cv2(msg, "rgb8")
        rgb720 = cv2.resize(rgb, MASK_HW[::-1]) if rgb.shape[:2] != MASK_HW else rgb

        with torch.no_grad():
            # OLD reproduces the original bug: the model gets BGR
            t_old, dw, dh = preprocess_twin_rgb(np.ascontiguousarray(rgb[:, :, ::-1]), "twinplus")
            t_new, _, _ = preprocess_twin_rgb(rgb, "twinplus")
            seg_old, lane_old = self.model(t_old)
            seg_new, lane_new = self.model(t_new)

        m_old = preprocessing_mask(seg_old, dw, dh, orig_shape=rgb.shape[:2], improve=True)
        m_new = postprocess_road(seg_new, out_hw=MASK_HW,
                                 pad_tb=(int(round(dh - 0.1)), int(round(dh + 0.1))),
                                 pad_lr=(int(round(dw - 0.1)), int(round(dw + 0.1))),
                                 fill_holes=self.fill_holes,
                                 rgb=rgb720 if self.fill_holes else None,
                                 max_hole_saturation=self.max_hole_sat, **self.pp_kwargs)
        if self.segmentation_mode == "road_lane":  # same lane OR as the seg nodes
            m_old = cv2.bitwise_or(m_old, preprocessing_mask(lane_old, dw, dh, orig_shape=rgb.shape[:2], improve=False))
            m_new = cv2.bitwise_or(m_new, preprocessing_mask(lane_new, dw, dh, orig_shape=rgb.shape[:2], improve=False))

        ev_new = self.path.run(m_new, rgb720, "new")  # NEW first: the shared scale comes from the cleaner mask
        ev_old = self.path.run(m_old, rgb720, "old")
        diff_pct = 100.0 * float(np.mean((m_old > 0) != (m_new > 0)))
        dt = (time.time() - t0) * 1000

        bgr = cv2.cvtColor(rgb720, cv2.COLOR_RGB2BGR)
        bev_old = bev_panel(m_old, ev_old)
        bev_new = bev_panel(m_new, ev_new)
        rs = lambda im: cv2.resize(im, (PW, PH))
        top = np.hstack([label(rs(bgr), f"#{self.frame} RGB"),
                         label(rs(cv2.cvtColor(m_old, cv2.COLOR_GRAY2BGR)), "OLD seg"),
                         label(rs(seg_diff_panel(m_new, m_old)), "NEW seg (green=only new, red=only old)")])
        info = [
            (f"frame: {self.frame}", (255, 255, 255)),
            (f"OLD  steer {fmt(ev_old['steer'], ' deg')}  lat {fmt(ev_old['lat'], ' m')}", (0, 165, 255)),
            (f"NEW  steer {fmt(ev_new['steer'], ' deg')}  lat {fmt(ev_new['lat'], ' m')}", (0, 255, 0)),
            (f"mask diff: {diff_pct:.1f}%", (255, 255, 255)),
            (f"fill_holes={self.fill_holes}  sat<={self.max_hole_sat:.0f}", (200, 200, 200)),
            (f"time: {dt:.0f} ms", (200, 200, 200)),
        ]
        if ev_old["err"]:
            info.append((("OLD error: " + ev_old["err"])[:48], (0, 0, 255)))
        if ev_new["err"]:
            info.append((("NEW error: " + ev_new["err"])[:48], (0, 0, 255)))
        bot = np.hstack([label(rs(bev_old), f"OLD BEV  steer={fmt(ev_old['steer'], ' deg')}"),
                         label(rs(bev_new), f"NEW BEV  steer={fmt(ev_new['steer'], ' deg')}"),
                         info_panel(info)])
        grid = np.vstack([top, bot])

        def publish(key, img, enc):
            m = self.bridge.cv2_to_imgmsg(img, enc)
            m.header = msg.header
            self.pub[key].publish(m)

        publish("compare", grid, "bgr8")
        publish("seg_old", m_old, "mono8")
        publish("seg_new", m_new, "mono8")
        publish("bev_old", bev_old, "bgr8")
        publish("bev_new", bev_new, "bgr8")

        if self.out_dir:
            if self.writer is None:
                self.writer = cv2.VideoWriter(os.path.join(self.out_dir, "compare.mp4"),
                                              cv2.VideoWriter_fourcc(*"mp4v"), self.video_fps,
                                              (grid.shape[1], grid.shape[0]))
            self.writer.write(grid)
            if self.save_frames:
                cv2.imwrite(os.path.join(self.out_dir, "frames", f"{self.frame:05d}.png"), grid)
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            self.csv.writerow([self.frame, f"{stamp:.3f}", ev_old["steer"], ev_new["steer"],
                               ev_old["lat"], ev_new["lat"], f"{diff_pct:.2f}", ev_old["err"], ev_new["err"]])
        self.frame += 1

    def close(self):
        if self.writer is not None:
            self.writer.release()
        if self.csv_file is not None:
            self.csv_file.close()
        if self.out_dir:
            self.get_logger().info(f"Saved: {self.out_dir} ({self.frame} frames)")


def main(args=None):
    rclpy.init(args=args)
    node = SegCompareNodeBafe()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()