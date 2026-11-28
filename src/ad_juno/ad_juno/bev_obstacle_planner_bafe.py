#!/usr/bin/env python3
"""
bev_obstacle_planner_bafe.py - Camera + LiDAR bird's-eye-view (BEV) fusion with an
obstacle-aware local planner and pure pursuit steering.

What it does, every planning cycle (timer, default 10 Hz):
  1) ROAD layer: the camera road mask (topic_names['segmented_image'], mono8 0/255, e.g. from
     seg_node_bafe) is projected onto a METRIC ground grid using the camera intrinsics and
     mount (flat-ground assumption). Cells outside the camera view, and the bottom
     mask_ignore_bottom_px rows (ego hood), are "unknown".
  2) OBSTACLE layer (and occlusion): LiDAR non-ground points (/lidar/obstacles from obstacle_detector) or
     cluster boxes (/lidar/boxes) are moved from the LiDAR frame to the vehicle frame and
     drawn into the same grid as dots / boxes, then inflated with a square kernel by the
     vehicle half width + a safety margin. Behind each LiDAR obstacle (as seen from the camera)
     camera "non-road" is set to unknown: the camera cannot see the road there.
     Obstacles are anchored in odom (carla_odometry, /carla/ego/odom) at their scan time and
     moved into the current vehicle frame when planning, compensating the detector delay.
  3) PLANNER: a fan of smooth candidate paths (cubic lateral shift to endpoints at several
     distances, then straight) is checked against the grid up to check_distance. Paths that
     touch an inflated obstacle or known non-road are rejected. With an obstacle ahead, the WIDEST free gap beside it is found
     and paths ending near its centre are preferred; without obstacles, paths near the road
     centre are preferred. Clearance, consistency with the previous choice and gentle shifts
     are also scored.
  4) CONTROL: pure pursuit on the best path -> steering angle in degrees, published on
     topic_names['steering'] (same topic as the path planning nodes: run only one of them).
     If every candidate is blocked, /bev_planner/blocked is True and steering is 0.

Grid / vehicle frame (ROS convention): origin = vehicle reference point on the ground,
x forward, y LEFT, z up. Debug image: up = forward, left = left.
Steering sign follows the existing stack: POSITIVE = turn RIGHT (same as utils_path,
where a target right of the image centre gives a positive angle). Flip with steer_sign.

Outputs:
  topic_names['steering']   std_msgs/Float64   steering [deg], positive = right
  /bev_planner/blocked      std_msgs/Bool      True when no collision-free path exists
  /bev_planner/path         nav_msgs/Path      chosen path in path_frame (default "ego", RViz)
  /bev_planner/debug        sensor_msgs/Image  bgr8 BEV: road, obstacles, candidates, choice
  /bev_planner/bev          sensor_msgs/Image  bgr8 clean fused BEV map (road + obstacles, no candidates)
  /bev_planner/grid         nav_msgs/OccupancyGrid  same map in path_frame (0 road, 100 blocked, -1 unknown)

Run (CARLA, see obstacle_scenario_bafe.py):
  ros2 run ad_juno bev_obstacle_planner_bafe
"""
import math
import time
from collections import deque

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Bool, Float64
from visualization_msgs.msg import MarkerArray

from shared_objects.ROS_utils import Topics

ROAD, NON_ROAD, UNKNOWN = 1, 0, 2


class BevGrid:
    """Metric grid in the vehicle frame from x_min (behind, negative) to x_max (ahead).
    Row 0 = farthest forward, column 0 = leftmost."""

    def __init__(self, x_min, x_max, y_half, res):
        self.x_min, self.x_max, self.y_half, self.res = x_min, x_max, y_half, res
        self.rows = int(round((x_max - x_min) / res))
        self.cols = int(round(2 * y_half / res))
        r = np.arange(self.rows)
        c = np.arange(self.cols)
        self.row_x = self.x_max - (r + 0.5) * res      # x of each row centre
        self.col_y = self.y_half - (c + 0.5) * res     # y of each column centre

    def to_rc(self, x, y):
        """Metric (x, y) arrays -> integer (row, col) arrays and an in-grid mask."""
        row = np.floor((self.x_max - np.asarray(x)) / self.res).astype(int)
        col = np.floor((self.y_half - np.asarray(y)) / self.res).astype(int)
        inside = (row >= 0) & (row < self.rows) & (col >= 0) & (col < self.cols)
        return row, col, inside


def camera_to_bev_maps(grid, mask_w, mask_h, fx, fy, cx, cy, cam_x, cam_y, cam_z, pitch_down_deg):
    """
    For every BEV cell, the pixel of the camera mask that sees that ground point (z = 0).
    Returns (map_x, map_y, valid) for cv2.remap. Assumes flat ground and zero camera roll/yaw.
    """
    X, Y = np.meshgrid(grid.row_x, grid.col_y, indexing="ij")
    dx, dy, dz = X - cam_x, Y - cam_y, -cam_z
    # vehicle (x fwd, y left, z up) -> camera optical frame (x right, y down, z forward)
    xc, yc, zc = -dy, -dz * np.ones_like(X), dx
    t = math.radians(pitch_down_deg)
    yc2 = yc * math.cos(t) - zc * math.sin(t)
    zc2 = yc * math.sin(t) + zc * math.cos(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = fx * xc / zc2 + cx
        v = fy * yc2 / zc2 + cy
    valid = (zc2 > 0.1) & (u >= 0) & (u <= mask_w - 1) & (v >= 0) & (v <= mask_h - 1)
    u = np.where(valid, u, -1).astype(np.float32)
    v = np.where(valid, v, -1).astype(np.float32)
    return u, v, valid


class BevObstaclePlannerBafe(Node):
    def __init__(self):
        super().__init__("bev_obstacle_planner_bafe")
        self.bridge = CvBridge()
        tn = Topics().topic_names
        p = lambda n, d: self.declare_parameter(n, d).value
        num = lambda n, d: float(self.declare_parameter(n, d, ParameterDescriptor(dynamic_typing=True)).value)

        # --- Grid ---
        # the grid reaches behind the vehicle origin so obstacles beside the car are represented
        self.grid = BevGrid(num("bev_x_min", -4.0), num("bev_x_max", 25.0), num("bev_y_half", 8.0),
                            num("bev_res", 0.1))

        # --- Camera (defaults match obstacle_scenario_bafe.py: 1280x720, 90 deg HFOV) ---
        self.mask_topic = p("mask_topic", tn["segmented_image"])
        self.cam_hfov = num("cam_hfov_deg", 90.0)
        self.cam_x, self.cam_y, self.cam_z = num("cam_x", 1.0), num("cam_y", 0.0), num("cam_z", 1.6)
        self.cam_pitch = num("cam_pitch_down_deg", 10.0)
        # bottom rows of the mask that show the ego vehicle's hood: treated as UNKNOWN, otherwise the
        # hood is projected as "non-road" right in front of the car and blocks every path
        self.mask_ignore_bottom = int(num("mask_ignore_bottom_px", 90))
        # thin "non-road" artifacts inside the road (1-px mask lines, cracks) narrower than this are
        # closed in the BEV; otherwise the off-road margin turns each of them into a ~1 m wall
        self.road_close_m = num("road_close_m", 0.4)
        # the camera cannot see behind an obstacle: its "non-road" there may just mean "occluded".
        # Inside the shadow cone of each LiDAR obstacle (seen from the camera) camera non-road is
        # treated as UNKNOWN. Obstacles themselves still come from LiDAR.
        self.shadow_enabled = p("occlusion_shadow", True)
        self.shadow_bin = math.radians(num("shadow_bin_deg", 1.0))
        self.shadow_pad = int(num("shadow_pad_bins", 2))
        self.shadow_margin = num("shadow_margin_m", 1.0)  # start the shadow this much in front of the obstacle
        self.maps = None  # built when the first mask arrives (needs its size)
        # Do not plan (publish blocked) until a camera mask is available and while it is stale.
        # Otherwise, during the seg node start-up, the road is all "unknown" and the widest gap
        # can be on the wrong side of the road. Set false to plan on LiDAR only.
        self.require_mask = p("require_mask", True)
        self.mask_timeout = num("mask_timeout_s", 1.0)
        self.mask_time = 0.0

        # --- LiDAR (defaults match simulation/carla/config/lidar_profiles.yaml mount) ---
        # 'roi'    : raw LiDAR ROI cloud (/lidar/roi); height measured above the LOCAL road under each
        #            point, so low obstacles are found on slopes too (recommended)
        # 'points' : non-ground points of obstacle_detector (/lidar/obstacles); height above the
        #            vehicle's own ground level (misses low obstacles where the road drops ahead)
        # 'boxes'  : obstacle_detector boxes (/lidar/boxes)
        self.obstacle_source = p("obstacle_source", "roi")
        self.ground_cell = num("ground_cell_m", 0.5)      # 'roi': local ground = lowest point within
        self.ground_window = num("ground_window_m", 1.5)  #        ground_window_m around the point
        self.lidar_x, self.lidar_y, self.lidar_z = num("lidar_x", 1.5), num("lidar_y", 0.0), num("lidar_z", 1.8)
        self.lidar_flip_y = p("lidar_flip_y", False)  # set true if obstacles appear mirrored left/right
        # LiDAR tilt, CARLA convention (negative = looking down), e.g. -7 for the Juno EMX mount
        self.lidar_pitch = math.radians(num("lidar_pitch_deg", 0.0))
        self.obs_min_h, self.obs_max_h = num("obstacle_min_height", 0.25), num("obstacle_max_height", 2.5)
        # obstacles older than this are dropped; must be longer than the detector's output period
        # (in a slow simulation obstacle_detector can publish only about once per second)
        self.obs_timeout = num("obstacle_timeout_s", 2.0)

        # --- Vehicle / planner ---
        self.half_width = num("vehicle_half_width", 0.95)
        # vehicle body around its reference point (CARLA: the vehicle origin is near the body centre)
        self.front = num("vehicle_front", 2.4)
        self.rear = num("vehicle_rear", 2.4)
        # Obstacle memory (needs odom): the LiDAR only sees a cone ahead, and not the ground close to
        # the car (narrow vertical FOV). Obstacle points are kept in odom where the LiDAR cannot see
        # them now (blind zone in front, beside, behind), so the planner does not turn back into an
        # obstacle it is passing. A point is forgotten when
        #   * it is obstacle_forget_behind_m behind the rear bumper (passed), or
        #   * a newer scan looked at that place and did not see it (moving objects leave no trail), or
        #   * it is older than obstacle_memory_s (backstop)
        # With odom the memory also survives LiDAR gaps (no wipe after obstacle_timeout_s).
        self.memory_s = num("obstacle_memory_s", 20.0)
        self.forget_behind = num("obstacle_forget_behind_m", 1.0)
        # vertical blind zone: an obstacle of obstacle_min_height is seen only beyond
        # (lidar_z - obstacle_min_height) / tan(|lidar_lower_fov_deg|) ahead of the LiDAR
        # lowest beam in the vehicle frame = sensor lower FOV + mount pitch (EMX -12 + tilt -7 = -19 deg)
        self.lower_fov = math.radians(abs(num("lidar_lower_fov_deg", -13.0) + math.degrees(self.lidar_pitch)))
        self.blind_ground = num("blind_zone_ground_m", 0.25)  # max road height in the blind zone
        self.bev_draw_ego = p("bev_draw_ego", False)
        # /bev_planner/bev display only (the planner always uses the raw layers): the road is averaged
        # over frames with motion compensation, weight of the newest frame = bev_smooth
        self.bev_smooth = num("bev_smooth", 0.35)
        self.disp_road = None   # road probability per cell (NaN = unknown), display only
        self.disp_pose = None  # ego box on /bev_planner/bev (off = like utils_path)
        self.view_range = num("lidar_view_range", 30.0)         # roi_filter: 0..30 m ahead
        self.view_half_width = num("lidar_view_half_width", 5.0)  # roi_filter: |y| <= 5 m
        self.view_half_fov = math.radians(num("lidar_hfov_deg", 120.0) / 2.0)  # EMX: 120 (140 mode)
        self.margin = num("safety_margin", 0.4)
        # the path is the vehicle CENTRE line: keep it at least half a vehicle width (+ a little)
        # away from known non-road, so the whole body stays on the road
        self.offroad_margin = self.half_width + num("offroad_extra", 0.15)
        self.wheelbase = num("wheelbase", 2.9)
        self.lookahead = num("lookahead", 6.0)
        self.steer_sign = num("steer_sign", 1.0)
        self.max_steer = num("max_steer_deg", 40.0)
        self.end_dists = [8.0, 12.0, 16.0]
        # every candidate is collision-checked up to this distance (after its shift it continues
        # straight at the shifted offset), so short shifts cannot "miss" an obstacle further ahead
        self.check_dist = num("check_distance", 20.0)
        # up to 6 m: passing an obstacle that sits in our lane needs a full lane change (~4-5 m)
        max_shift = num("max_lateral_shift", 6.0)  # declare once (ROS 2 rejects a second declare)
        step = num("lateral_step", 0.25)  # fine enough to find narrow but valid gaps
        self.end_offsets = np.arange(-max_shift, max_shift + 1e-6, step)
        self.w_center, self.w_clear, self.w_prev, self.w_shift = (
            num("w_center", 1.0), num("w_clearance", 2.0), num("w_previous", 0.3), num("w_shift", 0.2))
        self.w_gap = num("w_gap", 3.0)  # pull towards the centre of the chosen free gap next to the obstacle
        self.gap_band = num("gap_band_m", 6.0)          # obstacle row depth used to find the gap
        self.gap_enough = num("gap_enough_m", 2.0)      # free width above this counts as "wide"
        self.gap_distance_w = num("gap_distance_weight", 0.15)  # per metre of sideways travel
        self.gap_keep_min = num("gap_keep_min_m", 0.3)  # keep the chosen gap while at least this wide
        self.gap_memory = None
        self.lane_hold = p("lane_hold", True)  # keep the sideways position after passing an obstacle
        self.hold_offset = 0.0
        # curved candidates so paths can follow bends (curvature 1/R, + = left); 0.05 = 20 m radius
        # up to 1/8 m: sharp enough to recover when the car ends up at an angle to the road (a slow
        # car can turn much tighter; pure pursuit with a 6 m lookahead still tracks it)
        max_k = num("max_curvature", 0.12)
        # odd count keeps k = 0 (straight); finer steps let a path follow a slanted gap (car not
        # parallel to the road) instead of being blocked
        self.curvatures = np.linspace(-max_k, max_k, int(num("curvature_count", 13)) | 1)
        # prefer paths that end parallel to the road (per unit of slope difference, ~1 per 27 deg)
        self.w_heading = num("w_heading", 2.0)
        # paths that cut across the road steeper than max_heading_deg get a large (soft) penalty: they
        # are only taken when nothing gentler is free (a car at 40 deg to the road gets boxed in)
        self.max_heading = math.tan(math.radians(num("max_heading_deg", 25.0)))
        self.w_steep = num("w_steep", 10.0)
        self.w_curv = num("w_curvature", 10.0)
        # LiDAR obstacles that are not clearly ON the road seen by the camera (curbs, poles, sidewalk,
        # oncoming lanes) are ignored for planning: a LiDAR cell is kept only if it is at least
        # obstacle_inside_road_m inside the leftmost/rightmost road cell of its row.
        # Safe: an ignored object at the road edge is camera "non-road", which the off-road margin
        # still blocks, so it cannot be driven into.
        self.ignore_offroad_obstacles = p("ignore_offroad_obstacles", True)
        self.obs_inside_margin = num("obstacle_inside_road_m", 0.3)
        self.last_log = 0.0
        self.prev_offset = 0.0

        # --- State ---
        self.road = None               # uint8 grid: ROAD / NON_ROAD / UNKNOWN
        self.obs_pts = np.zeros((0, 2))  # obstacle points (x, y): odom frame if obs_in_odom else vehicle frame
        self.obs_boxes = []            # (cx, cy, sx, sy), same frame convention as obs_pts
        self.obs_in_odom = False
        self.obs_time = 0.0
        self.scans = deque()  # (receive time, odom pose at scan, obstacle points (N, 2) in odom)
        # Motion compensation: LiDAR obstacles arrive with ~0.5-1 s delay. They are anchored in the
        # odom frame at their scan time and moved back into the CURRENT vehicle frame when planning,
        # so a moving vehicle sees them where they really are now. Without odom: no compensation.
        self.odom_hist = deque(maxlen=400)  # (t [s], x, y, yaw) in odom
        self.odom_max_dt = num("odom_max_dt_s", 0.3)

        # --- I/O ---
        self.create_subscription(Image, self.mask_topic, self.mask_cb, 1)
        if self.obstacle_source == "boxes":
            self.create_subscription(MarkerArray, p("boxes_topic", "/lidar/boxes"), self.boxes_cb, 10)
        else:
            default_topic = "/lidar/roi" if self.obstacle_source == "roi" else "/lidar/obstacles"
            self.create_subscription(PointCloud2, p("points_topic", default_topic), self.points_cb,
                                     qos_profile_sensor_data)
        self.create_subscription(Odometry, p("odom_topic", "/carla/ego/odom"), self.odom_cb, 20)
        self.steer_pub = self.create_publisher(Float64, tn["steering"], 1)
        self.blocked_pub = self.create_publisher(Bool, "/bev_planner/blocked", 1)
        self.path_pub = self.create_publisher(Path, "/bev_planner/path", 1)
        self.debug_pub = self.create_publisher(Image, "/bev_planner/debug", 1)
        self.bev_pub = self.create_publisher(Image, "/bev_planner/bev", 1)          # clean fused BEV map
        self.grid_pub = self.create_publisher(OccupancyGrid, "/bev_planner/grid", 1)  # same map for RViz
        self.path_frame = p("path_frame", "ego")  # carla_odometry publishes odom -> ego
        self.create_timer(1.0 / num("rate_hz", 10.0), self.plan)
        self.get_logger().info(
            f"BEV {self.grid.rows}x{self.grid.cols} @ {self.grid.res} m | mask: {self.mask_topic} | "
            f"obstacles: {self.obstacle_source} | steering -> {tn['steering']}")

    # ------------------------------------------------------------------ inputs
    def mask_cb(self, msg):
        mask = self.bridge.imgmsg_to_cv2(msg, "mono8")
        h, w = mask.shape
        if self.maps is None:
            fx = w / (2.0 * math.tan(math.radians(self.cam_hfov) / 2.0))
            self.maps = camera_to_bev_maps(self.grid, w, h, fx, fx, w / 2.0, h / 2.0,
                                           self.cam_x, self.cam_y, self.cam_z, self.cam_pitch)
            self.get_logger().info(f"Camera->BEV map built for {w}x{h} mask, fx={fx:.1f}")
        map_x, map_y, valid = self.maps
        valid = valid & (map_y < h - self.mask_ignore_bottom)
        bev = cv2.remap(mask, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        is_road = (valid & (bev > 127)).astype(np.uint8)
        k = 2 * int(round(self.road_close_m / (2 * self.grid.res))) + 1
        if k > 1:
            is_road = cv2.morphologyEx(is_road, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        road = np.full(bev.shape, UNKNOWN, np.uint8)
        road[valid & (is_road > 0)] = ROAD
        road[valid & (is_road == 0)] = NON_ROAD
        self.road = road
        self.mask_time = time.time()

    def odom_cb(self, msg):
        q = msg.pose.pose.orientation
        yaw = 2.0 * math.atan2(q.z, q.w)  # planar odometry (carla_odometry publishes yaw only)
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.odom_hist.append((t, msg.pose.pose.position.x, msg.pose.pose.position.y, yaw))

    def _pose_at(self, stamp):
        """Odom pose closest to stamp (header stamp of the LiDAR message), or None."""
        if not self.odom_hist:
            return None
        t = stamp.sec + stamp.nanosec * 1e-9
        best = min(self.odom_hist, key=lambda h: abs(h[0] - t))
        return best[1:] if abs(best[0] - t) <= self.odom_max_dt else None

    @staticmethod
    def _vehicle_to_odom(x, y, pose):
        px, py, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        return px + c * x - s * y, py + s * x + c * y

    @staticmethod
    def _odom_to_vehicle(x, y, pose):
        px, py, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = x - px, y - py
        return c * dx + s * dy, -s * dx + c * dy

    def _to_vehicle(self, x, y, z):
        """LiDAR frame -> vehicle frame (mount pitch, then mount position)."""
        if self.lidar_flip_y:
            y = -y
        if self.lidar_pitch:
            down = -self.lidar_pitch  # positive when the sensor looks down
            c, s = math.cos(down), math.sin(down)
            x, z = c * x + s * z, -s * x + c * z
        return x + self.lidar_x, y + self.lidar_y, z + self.lidar_z

    def points_cb(self, msg):
        xyz = point_cloud2.read_points_numpy(msg, field_names=["x", "y", "z"], skip_nans=True)
        if xyz.size == 0:
            xyz = np.zeros((0, 3))
        x, y, z = self._to_vehicle(xyz[:, 0], xyz[:, 1], xyz[:, 2])
        # returns from the ego vehicle itself (hood, mirrors) are not obstacles
        own = ((x >= -self.rear - 0.2) & (x <= self.front + 0.3) & (np.abs(y) <= self.half_width + 0.2))
        x, y, z = x[~own], y[~own], z[~own]
        h = self.height_above_local_ground(x, y, z) if self.obstacle_source == "roi" else z
        keep = (h >= self.obs_min_h) & (h <= self.obs_max_h)
        x, y = x[keep], y[keep]
        pose = self._pose_at(msg.header.stamp)
        now = time.time()
        if pose is not None:
            x, y = self._vehicle_to_odom(x, y, pose)
            self.scans.append((now, pose, np.stack([x, y], axis=1)))
            self._prune_memory(pose)
        else:
            self.scans.clear()  # no odom: no memory, vehicle-frame points only
        self.obs_in_odom = pose is not None
        self.obs_pts = np.stack([x, y], axis=1)
        self.obs_time = now

    def height_above_local_ground(self, x, y, z):
        """
        Height of each point above the road under it.
        * local ground: lowest point within ground_window_m (the road next to an obstacle); follows
          slopes and banking, unlike one ground plane. A ring of road points is its own minimum, so
          it is never taken as an obstacle.
        * blind zone: closer than lidar_z / tan(|lidar_lower_fov_deg|) the LiDAR sees no road (only
          obstacles), so there the ground is at most blind_zone_ground_m above the wheels; a near
          obstacle is then not taken as ground
        """
        if len(x) == 0:
            return z
        cell = self.ground_cell
        x0, y0 = x.min(), y.min()
        ix = np.floor((x - x0) / cell).astype(int)
        iy = np.floor((y - y0) / cell).astype(int)
        zmin = np.full((ix.max() + 1, iy.max() + 1), np.inf, np.float32)
        np.minimum.at(zmin, (ix, iy), z.astype(np.float32))
        k = max(1, int(round(self.ground_window / cell))) | 1
        ground = cv2.erode(zmin, np.ones((k, k), np.uint8))[ix, iy]  # minimum filter
        road_visible_from = self.lidar_z / max(math.tan(self.lower_fov), 1e-3)
        blind = np.hypot(x - self.lidar_x, y - self.lidar_y) < road_visible_from
        ground = np.where(blind, np.minimum(ground, self.blind_ground), ground)
        return z - ground

    def boxes_cb(self, msg):
        boxes = []
        for m in msg.markers:
            # obstacle_detector also publishes per-cluster POINTS markers (ns 'dbscan_clusters'):
            # only the CUBE boxes describe the obstacle extent
            if m.action != m.ADD or m.type != m.CUBE:
                continue
            cx, cy, cz = self._to_vehicle(m.pose.position.x, m.pose.position.y, m.pose.position.z)
            top = cz + m.scale.z / 2.0
            bottom = cz - m.scale.z / 2.0
            if top < self.obs_min_h or bottom > self.obs_max_h:
                continue
            boxes.append((cx, cy, m.scale.x, m.scale.y))
        pose = self._pose_at(msg.markers[-1].header.stamp) if msg.markers else None
        if pose is not None:  # anchor box centres in odom (box rotation is ignored)
            boxes = [(*self._vehicle_to_odom(cx, cy, pose), sx, sy) for cx, cy, sx, sy in boxes]
        self.obs_in_odom = pose is not None
        self.obs_boxes, self.obs_time = boxes, time.time()

    # ------------------------------------------------------------------ layers
    def obstacle_layers(self):
        """Returns (raw obstacle cells, inflated obstacle cells) as bool grids."""
        g = self.grid
        raw = np.zeros((g.rows, g.cols), np.uint8)
        now_pose = self.odom_hist[-1][1:] if (self.obs_in_odom and self.odom_hist) else None
        memory = now_pose is not None and self.scans and self.obstacle_source != "boxes"
        if memory or time.time() - self.obs_time <= self.obs_timeout:
            if self.obstacle_source == "boxes":
                boxes = self.obs_boxes
                if now_pose is not None:
                    boxes = [(*self._odom_to_vehicle(cx, cy, now_pose), sx, sy) for cx, cy, sx, sy in boxes]
                for cx, cy, sx, sy in boxes:
                    r0, c0, _ = g.to_rc(cx + sx / 2.0, cy + sy / 2.0)
                    r1, c1, _ = g.to_rc(cx - sx / 2.0, cy - sy / 2.0)
                    cv2.rectangle(raw, (int(c0), int(r0)), (int(c1), int(r1)), 1, -1)
            else:
                if now_pose is not None and self.scans:
                    pts = self.remembered_points()
                    px, py = self._odom_to_vehicle(pts[:, 0], pts[:, 1], now_pose)
                else:
                    px, py = self.obs_pts[:, 0], self.obs_pts[:, 1]
                r, c, inside = g.to_rc(px, py)
                raw[r[inside], c[inside]] = 1
        raw = raw.astype(bool)
        return raw, self.inflate(raw)

    def _seen_by(self, pts, pose):
        """Which odom points a scan taken at `pose` could see (inside the LiDAR view, beyond the
        vertical blind zone for an obstacle of obstacle_min_height)."""
        min_view = max(0.0, (self.lidar_z - self.obs_min_h) / max(math.tan(self.lower_fov), 1e-3))
        xv, yv = self._odom_to_vehicle(pts[:, 0], pts[:, 1], pose)
        xl, yl = xv - self.lidar_x, yv - self.lidar_y
        return ((np.hypot(xl, yl) >= min_view) & (xl <= self.view_range)
                & (np.abs(yl) <= self.view_half_width)
                & (np.abs(np.arctan2(yl, xl)) <= self.view_half_fov))

    def _prune_memory(self, pose_new):
        """A new scan arrived: older points it could see but did not report are gone (moved)."""
        for i in range(len(self.scans) - 1):
            t, pose, pts = self.scans[i]
            if len(pts):
                self.scans[i] = (t, pose, pts[~self._seen_by(pts, pose_new)])

    def remembered_points(self):
        """Obstacle points (odom) still believed to be there: the latest scan, plus older points
        that no newer scan could have seen, minus points already behind the car."""
        now = time.time()
        while len(self.scans) > 1 and (now - self.scans[0][0] > self.memory_s or not len(self.scans[0][2])):
            self.scans.popleft()
        pts = np.vstack([p for _, _, p in self.scans]) if self.scans else np.zeros((0, 2))
        if len(pts) and self.odom_hist:  # forget what is already behind the car
            xv, _ = self._odom_to_vehicle(pts[:, 0], pts[:, 1], self.odom_hist[-1][1:])
            pts = pts[xv >= -(self.rear + self.forget_behind)]
        return pts

    def inflate(self, raw):
        k = 2 * int(math.ceil((self.half_width + self.margin) / self.grid.res)) + 1
        return cv2.dilate(raw.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)  # square footprint

    def split_offroad_obstacles(self, raw_obs, road):
        """
        (kept, ignored): obstacle cells that are not at least obstacle_inside_road_m inside the
        leftmost / rightmost camera ROAD cell of their row are ignored (curbs, poles, sidewalk,
        oncoming lanes), but only on a side where that road edge was really SEEN (non-road right
        next to it). Where the row ends in unknown cells (outside the camera view: beside the car,
        outer lanes of a wide road) the obstacle is kept. Rows without road cells keep everything.
        An obstacle standing on the road has road on its sides, so it is inside the extent and kept.
        """
        g = self.grid
        road_cells = road == ROAD
        has = road_cells.sum(axis=1) >= 5
        lo = road_cells.argmax(axis=1)
        hi = g.cols - 1 - road_cells[:, ::-1].argmax(axis=1)
        rows = np.arange(g.rows)
        left_seen = has & (lo > 0) & (road[rows, np.maximum(lo - 1, 0)] == NON_ROAD)
        right_seen = has & (hi < g.cols - 1) & (road[rows, np.minimum(hi + 1, g.cols - 1)] == NON_ROAD)
        m = int(round(self.obs_inside_margin / g.res))
        cols = np.arange(g.cols)[None, :]
        outside = ((left_seen[:, None] & (cols < (lo + m)[:, None]))
                   | (right_seen[:, None] & (cols > (hi - m)[:, None])))
        return raw_obs & ~outside, raw_obs & outside

    def occlusion_shadow(self, raw_obs):
        """Cells hidden from the camera by LiDAR obstacles (and the obstacle cells themselves)."""
        g = self.grid
        if not raw_obs.any():
            return np.zeros_like(raw_obs)
        if not hasattr(self, "_cell_bearing"):
            X, Y = np.meshgrid(g.row_x, g.col_y, indexing="ij")
            self._cell_bearing = np.arctan2(Y - self.cam_y, X - self.cam_x)
            self._cell_range = np.hypot(X - self.cam_x, Y - self.cam_y)
            self._bin0 = -math.pi
            self._nbins = int(math.ceil(2 * math.pi / self.shadow_bin)) + 1
        bins = ((self._cell_bearing - self._bin0) / self.shadow_bin).astype(int)
        min_range = np.full(self._nbins, np.inf)
        np.minimum.at(min_range, bins[raw_obs], self._cell_range[raw_obs])
        # widen each obstacle's angular extent a little
        for _ in range(self.shadow_pad):
            min_range[1:] = np.minimum(min_range[1:], min_range[:-1])
            min_range[:-1] = np.minimum(min_range[:-1], min_range[1:])
        return self._cell_range >= (min_range[bins] - self.shadow_margin)

    # ------------------------------------------------------------------ planner
    def widest_gap(self, inflated, blocked_cells):
        """
        Where the vehicle CENTRE should pass the NEXT obstacle row: columns that are free (no
        inflated obstacle, not off-road) in every grid row of that obstacle band. Returns
        (centre y [m], free width [m], band x start, band x end) or (None, 0, 0, 0).

        * band = the nearest obstacle ahead of the vehicle centre plus gap_band_m metres; obstacles
          beside the car or further ahead are left to the candidate collision check (mixing them
          made the free run jump between frames)
        * choice: gaps wider than gap_enough_m count as equally wide, then the closest one to the
          current path wins (no crossing the road for a few cm); a gap that is clearly wider still
          wins when the others are narrow
        * the chosen gap is kept while it stays open (no left/right flip-flopping between frames)
        """
        g = self.grid
        rows = np.where(inflated.any(axis=1))[0]
        rows = rows[(g.row_x[rows] <= self.check_dist) & (g.row_x[rows] >= 1.0)]
        if len(rows) == 0:
            self.gap_memory = None
            return None, 0.0, 0.0, 0.0
        x_near = g.row_x[rows].min()
        rows = rows[g.row_x[rows] <= x_near + self.gap_band]
        free = ~blocked_cells[rows].any(axis=0)
        runs, start = [], None
        for c in range(g.cols + 1):
            if c < g.cols and free[c]:
                start = c if start is None else start
            elif start is not None:
                centre_col = start + (c - start - 1) / 2.0
                runs.append((float(g.y_half - (centre_col + 0.5) * g.res), (c - start) * g.res,
                             float(g.y_half - (start + 0.5) * g.res), float(g.y_half - (c - 0.5) * g.res)))
                start = None
        if not runs:
            self.gap_memory = None
            return None, 0.0, 0.0, 0.0
        x0, x1 = float(g.row_x[rows].min()), float(g.row_x[rows].max())
        chosen = None
        kept_y = self._gap_memory_in_vehicle()
        if kept_y is not None:
            for run in runs:  # y_left >= kept >= y_right, and still wide enough to drive
                if run[2] + 0.2 >= kept_y >= run[3] - 0.2 and run[1] >= self.gap_keep_min:
                    chosen = run
                    break
        if chosen is None:
            chosen = max(runs, key=lambda r: min(r[1], self.gap_enough)
                         - self.gap_distance_w * abs(r[0] - self.prev_offset))
        self._remember_gap(0.5 * (x0 + x1), chosen[0])
        return chosen[0], chosen[1], x0, x1

    def _remember_gap(self, x, y):
        pose = self.odom_hist[-1][1:] if self.odom_hist else None
        if pose is not None:
            x, y = self._vehicle_to_odom(x, y, pose)
        self.gap_memory = (x, y, pose is not None, time.time())

    def _gap_memory_in_vehicle(self):
        if self.gap_memory is None or time.time() - self.gap_memory[3] > 2.0:
            return None
        x, y, in_odom, _ = self.gap_memory
        if in_odom:
            if not self.odom_hist:
                return None
            x, y = self._odom_to_vehicle(x, y, self.odom_hist[-1][1:])
        return float(y)

    def candidates(self, xs):
        """
        All candidate paths sampled at xs: lateral shift (cubic blend to `off` at distance d)
        plus a constant-curvature term 0.5*k*x^2 so paths can follow bends.
        Returns (params [N, 3] = (off, d, k), ys [N, len(xs)]).
        """
        params, ys = [], []
        for d in self.end_dists:
            s = np.clip(xs / d, 0.0, 1.0)
            blend = 3 * s ** 2 - 2 * s ** 3
            for k in self.curvatures:
                bend = 0.5 * k * np.maximum(xs, 0.0) ** 2
                for off in self.end_offsets:
                    params.append((off, d, k))
                    ys.append(off * blend + bend)
        return np.array(params), np.array(ys)

    def plan(self):
        g = self.grid
        if self.require_mask and (self.road is None or time.time() - self.mask_time > self.mask_timeout):
            self.steer_pub.publish(Float64(data=0.0))
            self.blocked_pub.publish(Bool(data=True))
            self.publish_path(None)
            empty = np.full((g.rows, g.cols), UNKNOWN, np.uint8)
            raw_obs, inflated = self.obstacle_layers()
            self.publish_debug(empty, raw_obs, inflated, np.zeros_like(raw_obs), [], None, 0.0, True,
                               reason="WAITING for camera mask")
            self.publish_bev(empty, raw_obs, inflated, None)
            if time.time() - self.last_log > 1.0:
                self.last_log = time.time()
                self.get_logger().info("waiting for a fresh camera mask on %s (blocked until then)" % self.mask_topic)
            return
        road = self.road if self.road is not None else np.full((g.rows, g.cols), UNKNOWN, np.uint8)
        raw_obs, _ = self.obstacle_layers()
        ignored_obs = np.zeros_like(raw_obs)
        if self.ignore_offroad_obstacles:
            raw_obs, ignored_obs = self.split_offroad_obstacles(raw_obs, road)
        inflated = self.inflate(raw_obs)
        if self.shadow_enabled:
            road = road.copy()
            road[(road == NON_ROAD) & self.occlusion_shadow(raw_obs)] = UNKNOWN

        k = 2 * int(math.ceil(self.offroad_margin / g.res)) + 1
        offroad = cv2.dilate((road == NON_ROAD).astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
        blocked_cells = inflated | offroad
        # clearance [m] to the nearest raw obstacle cell
        clearance = cv2.distanceTransform((~raw_obs).astype(np.uint8), cv2.DIST_L2, 5) * g.res

        # road centre per row (mean y of road cells), NaN where the row has no road
        road_cells = road == ROAD
        counts = road_cells.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            center_y = (road_cells * g.col_y[None, :]).sum(axis=1) / counts
        center_y[counts < 5] = np.nan

        gap_target, gap_width, gap_x0, gap_x1 = self.widest_gap(inflated, blocked_cells)
        # lane hold: remember where (relative to the road centre) we pass an obstacle and keep that
        # offset afterwards, instead of swinging back to the road centre (on a wide road the centre
        # is a lane line, and swinging back puts the car at a bad angle to the next obstacle)
        if gap_target is not None and self.lane_hold:
            band_rows = (g.row_x >= gap_x0) & (g.row_x <= gap_x1) & np.isfinite(center_y)
            if band_rows.any():
                self.hold_offset = float(gap_target - center_y[band_rows].mean())
        half_width = counts * g.res / 2.0
        room = np.maximum(half_width - self.offroad_margin, 0.0)
        target_y = center_y + np.clip(self.hold_offset if self.lane_hold else 0.0, -room, room)

        # --- evaluate every candidate at once
        # from the rear of the body (x < 0, straight) to check_distance ahead: the whole vehicle
        # centre line is checked, so an obstacle beside the car blocks paths that turn into it
        xs = np.arange(-self.rear, min(self.check_dist, g.x_max - g.res), g.res)
        if getattr(self, "_cand_key", None) != len(xs):  # the family is fixed: build it once
            self._cand_key, self._cand = len(xs), self.candidates(xs)
        params, ys = self._cand
        rows = np.clip(np.floor((g.x_max - xs) / g.res).astype(int), 0, g.rows - 1)  # [M]
        cols = np.floor((g.y_half - ys) / g.res).astype(int)                 # [N, M]
        inside = (cols >= 0) & (cols < g.cols)
        cc = np.clip(cols, 0, g.cols - 1)
        hit = blocked_cells[rows[None, :], cc] & inside
        ok = ~hit.any(axis=1)

        clear = clearance[rows[None, :], cc]
        with np.errstate(invalid="ignore", divide="ignore"):
            cost_clear = np.where(inside, 1.0 / np.maximum(clear, 0.3), 0.0).sum(1) / np.maximum(inside.sum(1), 1)
            if gap_target is not None:
                # obstacle ahead: be in the middle of the widest free gap while passing it
                band = (xs >= gap_x0) & (xs <= gap_x1)
                y_pass = ys[:, band].mean(axis=1) if band.any() else ys[:, -1]
                cost_center = (self.w_gap / max(self.w_center, 1e-6)) * np.abs(y_pass - gap_target)
            else:
                # no obstacle ahead: follow the road at the held offset (road centre if lane_hold off)
                cy = target_y[rows][None, :]
                dev = np.where(inside & np.isfinite(cy), np.abs(ys - cy), np.nan)
                cost_center = np.nan_to_num(np.nanmean(dev, axis=1), nan=0.0)
        y10 = ys[:, min(len(xs) - 1, int(np.searchsorted(xs, 10.0)))]
        off, d, k = params[:, 0], params[:, 1], params[:, 2]
        # end heading vs road direction (road centre line slope 4..15 m ahead, if seen)
        cost_heading = np.zeros(len(ys))
        seen = np.isfinite(center_y) & (g.row_x >= 4.0) & (g.row_x <= 15.0)
        if seen.sum() >= 20 and self.w_heading > 0:
            road_slope = np.polyfit(g.row_x[seen], center_y[seen], 1)[0]
            i8, i12 = (int(np.searchsorted(xs, v)) for v in (8.0, 12.0))
            i12 = min(i12, len(xs) - 1)
            if i12 > i8:
                cand_slope = (ys[:, i12] - ys[:, i8]) / (xs[i12] - xs[i8])
                cost_heading = self.w_heading * np.abs(cand_slope - road_slope)
            ahead = xs >= 0.0
            slope = np.gradient(ys[:, ahead], xs[ahead], axis=1)
            steep = np.abs(slope - road_slope).max(axis=1) - self.max_heading
            cost_heading = cost_heading + self.w_steep * np.maximum(steep, 0.0)
        cost = (self.w_center * cost_center + self.w_clear * cost_clear + cost_heading
                + self.w_prev * np.abs(y10 - self.prev_offset)
                + self.w_shift * np.abs(off) / d * 8.0 + self.w_curv * np.abs(k))
        cost[~ok] = np.inf

        best = None
        if ok.any():
            i = int(np.argmin(cost))
            xs_full = np.arange(0.0, g.x_max, g.res)
            s_ = np.clip(xs_full / d[i], 0.0, 1.0)
            ys_full = off[i] * (3 * s_ ** 2 - 2 * s_ ** 3) + 0.5 * k[i] * xs_full ** 2
            best = (float(cost[i]), float(off[i]), float(d[i]), xs_full, ys_full)
        # a thinned set of candidates for the debug image
        idx_ok = np.where(ok)[0][::3]
        idx_bad = np.where(~ok)[0][::9]
        scored = [(True, xs, ys[j]) for j in idx_ok] + [(False, xs, ys[j]) for j in idx_bad]

        if best is None:
            steer, blocked = 0.0, True
        else:
            _, _, _, xs_b, ys_b = best
            self.prev_offset = float(np.interp(10.0, xs_b, ys_b))
            y_l = float(np.interp(self.lookahead, xs_b, ys_b))
            x_l = self.lookahead
            # pure pursuit: delta = atan(2 L y / ld^2); y is LEFT-positive, stack wants RIGHT-positive
            steer = -self.steer_sign * math.degrees(math.atan2(2.0 * self.wheelbase * y_l, x_l ** 2 + y_l ** 2))
            steer = float(np.clip(steer, -self.max_steer, self.max_steer))
            blocked = False

        now = time.time()
        if now - self.last_log > 1.0:
            self.last_log = now
            gap_txt = (f"chosen gap centre y={gap_target:+.2f} m (free {gap_width:.2f} m, + = left)"
                       if gap_target is not None else "no obstacle ahead: follow road centre")
            self.get_logger().info(
                f"{'BLOCKED' if blocked else f'path y at 10 m = {self.prev_offset:+.2f} m'} | "
                f"steer {steer:+.1f} deg (+ = right) | {gap_txt} | ignored off-road obstacle cells: "
                f"{int(ignored_obs.sum())}")

        self.steer_pub.publish(Float64(data=steer))
        self.blocked_pub.publish(Bool(data=blocked))
        self.publish_path(best)
        self.publish_debug(road, raw_obs, inflated, offroad, scored, best, steer, blocked, ignored=ignored_obs)
        self.publish_bev(road, raw_obs, inflated, ignored_obs, best)

    # ------------------------------------------------------------------ outputs
    def publish_path(self, best):
        msg = Path()
        msg.header.frame_id = self.path_frame
        msg.header.stamp = self.get_clock().now().to_msg()
        if best is not None:
            _, _, d, xs, ys = best
            for x, y in zip(xs[::5], ys[::5]):
                ps = PoseStamped()
                ps.header = msg.header
                ps.pose.position.x, ps.pose.position.y = float(x), float(y)
                ps.pose.orientation.w = 1.0
                msg.poses.append(ps)
        self.path_pub.publish(msg)

    def draw_ego(self, img, scale):
        g = self.grid
        r0, c0, _ = g.to_rc(self.front, self.half_width)
        r1, c1, _ = g.to_rc(-self.rear, -self.half_width)
        cv2.rectangle(img, (int(c0) * scale, int(r0) * scale), (int(c1) * scale, int(r1) * scale), (255, 255, 255), 2)

    def _display_road(self, road):
        """Road probability for the display: previous estimate moved with the odom motion, blended
        with the newest frame. Removes the frame-to-frame flicker of the camera mask."""
        g = self.grid
        cur = np.full(road.shape, np.nan, np.float32)
        cur[road == ROAD] = 1.0
        cur[road == NON_ROAD] = 0.0
        pose = self.odom_hist[-1][1:] if self.odom_hist else None
        prev = self.disp_road
        if prev is not None and pose is not None and self.disp_pose is not None:
            if not hasattr(self, "_cell_x"):
                self._cell_x, self._cell_y = np.meshgrid(g.row_x, g.col_y, indexing="ij")
            ox, oy = self._vehicle_to_odom(self._cell_x, self._cell_y, pose)
            px, py = self._odom_to_vehicle(ox, oy, self.disp_pose)
            map_r = ((g.x_max - px) / g.res - 0.5).astype(np.float32)
            map_c = ((g.y_half - py) / g.res - 0.5).astype(np.float32)
            prev = cv2.remap(prev, map_c, map_r, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                             borderValue=float("nan"))
        if prev is None:
            out = cur
        else:
            a = self.bev_smooth
            out = np.where(np.isnan(cur), prev, np.where(np.isnan(prev), cur, (1 - a) * prev + a * cur))
        self.disp_road, self.disp_pose = out.astype(np.float32), pose
        return self.disp_road

    def _road_edges(self, prob, min_run_cells=15, max_hole_m=2.5):
        """Left and right edge of the ego road, row by row from near to far, as smoothed polylines
        in grid (row, col) coordinates. Only real edges (road next to seen non-road) are returned."""
        g = self.grid
        is_road = prob > 0.5
        non_road = prob <= 0.5  # NaN compares False: unknown is neither
        sides = {"left": [], "right": []}
        prev_run = None
        for r in range(g.rows - 1, -1, -1):  # bottom (near) to top (far)
            cols = np.flatnonzero(is_road[r])
            if len(cols) < 5:
                continue
            # holes narrower than max_hole_m inside the road (obstacles, lane marks, mask noise) are
            # not road edges: runs closer than that are joined
            splits = np.flatnonzero(np.diff(cols) > int(max_hole_m / g.res))
            runs = np.split(cols, splits + 1)
            if prev_run is None:   # first row: the run closest to the vehicle centre line
                centre = g.cols / 2
                run = min(runs, key=lambda k: 0 if k[0] <= centre <= k[-1] else min(abs(k[0] - centre), abs(k[-1] - centre)))
            else:                  # next rows: the run overlapping the previous one the most
                lo_p, hi_p = prev_run
                run = max(runs, key=lambda k: min(k[-1], hi_p) - max(k[0], lo_p))
                if min(run[-1], hi_p) - max(run[0], lo_p) < 0:
                    continue
            prev_run = (run[0], run[-1])
            if run[0] > 0 and non_road[r, run[0] - 1]:
                sides["left"].append((r, run[0]))
            if run[-1] < g.cols - 1 and non_road[r, run[-1] + 1]:
                sides["right"].append((r, run[-1]))
        lines = []
        for pts in sides.values():
            seg = []
            for p in pts + [None]:
                if seg and (p is None or abs(p[0] - seg[-1][0]) > 3 or abs(p[1] - seg[-1][1]) > 6):
                    if len(seg) >= min_run_cells:
                        a = np.array(seg, np.float32)
                        k = min(15, len(a) // 2 * 2 + 1)
                        pad = np.pad(a[:, 1], k // 2, mode="edge")
                        a[:, 1] = np.convolve(pad, np.ones(k) / k, mode="valid")
                        lines.append(a)
                    seg = []
                if p is not None:
                    seg.append(p)
        return lines

    def publish_bev(self, road, raw_obs, inflated, ignored, best=None, scale=3):
        """
        Clean fused BEV outputs (display only, the planner uses the raw layers):
          /bev_planner/bev  : image, up = forward, black background. WHITE lines = left and right edge
                              of the road (camera, averaged over frames), RED dots = LiDAR obstacles
                              (one per obstacle), CYAN dots = chosen path (one per metre)
          /bev_planner/grid : OccupancyGrid in path_frame: 0 road, 100 non-road or obstacle, -1 unknown
        """
        g = self.grid
        stamp = self.get_clock().now().to_msg()
        h, w = g.rows * scale, g.cols * scale
        img = np.zeros((h, w, 3), np.uint8)
        px = lambda r, c: (int(round(c * scale + scale / 2)), int(round(r * scale + scale / 2)))
        for line in self._road_edges(self._display_road(road)):
            pts = np.array([px(r, c) for r, c in line], np.int32)
            cv2.polylines(img, [pts], False, (255, 255, 255), 2, cv2.LINE_AA)
        # obstacles: small ones (pins, barrels, cars) as one red dot, long ones (walls, guard rails)
        # in their real shape as a red band, so a wall does not turn into scattered dots
        n, labels, stats, cents = cv2.connectedComponentsWithStats(
            cv2.dilate(raw_obs.astype(np.uint8), np.ones((5, 5), np.uint8)), connectivity=8)
        for i in range(1, n):
            size_m = max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) * g.res
            if size_m <= 2.5:
                radius = int(np.clip(0.5 * size_m, 0.3, 1.2) / g.res * scale)
                cv2.circle(img, px(cents[i][1], cents[i][0]), radius, (0, 0, 255), -1, cv2.LINE_AA)
            else:
                band = cv2.resize((labels == i).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                img[band > 0] = (0, 0, 255)
        if best is not None:
            _, _, _, xs, ys = best
            step = max(1, int(round(1.0 / g.res)))  # one dot per metre
            rr, cc, inside = g.to_rc(xs[::step], ys[::step])
            for r_, c_ in zip(rr[inside], cc[inside]):
                cv2.circle(img, px(r_, c_), 4, (255, 255, 0), -1, cv2.LINE_AA)
        if self.bev_draw_ego:
            self.draw_ego(img, scale)
        msg = self.bridge.cv2_to_imgmsg(img, "bgr8")
        msg.header.stamp = stamp
        msg.header.frame_id = self.path_frame
        self.bev_pub.publish(msg)

        occ = np.full((g.rows, g.cols), -1, np.int8)
        occ[road == ROAD] = 0
        occ[road == NON_ROAD] = 100
        occ[inflated] = 100
        grid = OccupancyGrid()
        grid.header.stamp = stamp
        grid.header.frame_id = self.path_frame
        grid.info.resolution = float(g.res)
        grid.info.width = g.rows    # cells along +x (forward)
        grid.info.height = g.cols   # cells along +y (left)
        grid.info.origin.position.x = float(g.x_min)
        grid.info.origin.position.y = -float(g.y_half)
        grid.info.origin.orientation.w = 1.0
        # our grid: row 0 = farthest x, col 0 = leftmost y -> OccupancyGrid: index [y_i * width + x_i]
        grid.data = occ[::-1, ::-1].T.flatten().tolist()
        self.grid_pub.publish(grid)

    def publish_debug(self, road, raw_obs, inflated, offroad, scored, best, steer, blocked, scale=3, reason=None,
                      ignored=None):
        g = self.grid
        img = np.zeros((g.rows, g.cols, 3), np.uint8)
        img[road == UNKNOWN] = (40, 40, 40)
        img[road == ROAD] = (150, 150, 150)
        img[(road == NON_ROAD)] = (0, 0, 0)
        img[offroad & (road != NON_ROAD)] = (60, 60, 90)
        img[inflated] = (0, 140, 255)       # orange: inflated obstacle (square footprint)
        img[raw_obs] = (0, 0, 255)          # red: LiDAR obstacle cells
        if ignored is not None:
            img[ignored] = (255, 0, 200)    # purple: LiDAR cells outside the road, ignored for planning
        img = cv2.resize(img, (g.cols * scale, g.rows * scale), interpolation=cv2.INTER_NEAREST)

        def pts(xs, ys):
            r, c, inside = g.to_rc(xs, ys)
            return np.stack([c[inside] * scale + scale // 2, r[inside] * scale + scale // 2], 1).astype(np.int32)

        for ok, xs, ys in scored:
            cv2.polylines(img, [pts(xs, ys)], False, (0, 120, 0) if ok else (0, 0, 90), 1)
        if best is not None:
            _, _, _, xs, ys = best
            cv2.polylines(img, [pts(xs, ys)], False, (255, 255, 0), 3)
            y_l = float(np.interp(self.lookahead, xs, ys))
            cv2.circle(img, tuple(pts(np.array([self.lookahead]), np.array([y_l]))[0]), 6, (0, 255, 0), -1)
        self.draw_ego(img, scale)
        txt = reason or ("BLOCKED - no free path" if blocked else f"steer {steer:+.1f} deg (+ = right)")
        cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(img, txt, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255) if blocked else (0, 255, 255), 2)
        out = self.bridge.cv2_to_imgmsg(img, "bgr8")
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = self.path_frame
        self.debug_pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = BevObstaclePlannerBafe()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("bev_obstacle_planner_bafe shutting down.")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()