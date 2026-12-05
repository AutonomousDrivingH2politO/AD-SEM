#!/usr/bin/env python3
"""
obstacle_scenario_bafe.py - CARLA (0.9.16, native ROS 2) obstacle test scenario.

Based on spawn_lidar.py, plus:
  * a front RGB camera (1280x720, 90 deg HFOV, pitched down) published to ROS 2, so the
    segmentation node can produce the road mask
  * the obstacle can be shifted sideways (--obstacle-lateral) to test both directions and to
    check the LiDAR left/right convention
  * optional --drive mode: listens to the steering command of the stack (degrees,
    positive = right) and drives the ego vehicle with a simple speed controller; brakes when
    /bev_planner/blocked is True
  * the spectator camera follows the ego vehicle

Sensor mounts must match the planner parameters (bev_obstacle_planner_bafe):
  camera: x=1.0, y=0.0, z=1.6, pitch down 10 deg  -> cam_x, cam_y, cam_z, cam_pitch_down_deg
  LiDAR:  from config/lidar_profiles.yaml (x=1.5, z=1.8) -> lidar_x, lidar_y, lidar_z

Usage (CARLA server must run in ASYNCHRONOUS mode, started with --ros2):
  python3 obstacle_scenario_bafe.py                          # stationary, obstacle 15 m ahead in lane
  python3 obstacle_scenario_bafe.py --obstacle-lateral 1.0   # obstacle shifted 1 m to the right
  python3 obstacle_scenario_bafe.py --drive --speed 12       # drive with the planner's steering
  python3 obstacle_scenario_bafe.py --drive --obstacles "15:0,35:3.5,55:0"   # slalom: own lane, right lane, own lane
  python3 obstacle_scenario_bafe.py --drive --course sem --map Town04         # Shell Eco-marathon style course
  python3 obstacle_scenario_bafe.py --drive --course sem --seed 7             # same, pins moved randomly

--course sem: pin-like obstacles (Shell Eco-marathon AUC uses blue inflatable pins, 1.10 m high,
0.45 m diameter; CARLA has no such prop, a barrel/cone of similar size is used) scattered over ALL
lanes of the driving direction (4 on Town04's big roads). The pins are placed in rows: each row
blocks 1 or 2 random lanes (never all of them), and two consecutive rows always share a free lane,
so the course can always be driven. Every run is different; the seed is printed,
pass it back with --seed N to repeat a layout.
"""
import argparse
import math
import random
import signal
import time
from pathlib import Path

import carla
import yaml

CAMERA_MOUNT = dict(x=1.0, y=0.0, z=1.6, pitch=-10.0)  # CARLA: negative pitch looks down
CAMERA_SIZE = (1280, 720)
CAMERA_FOV = 90.0


PIN_BLUEPRINTS = ("static.prop.barrel", "static.prop.trafficcone01", "static.prop.constructioncone",
                  "static.prop.trafficwarning")
ID_FILE = Path("/tmp/obstacle_scenario_bafe_actors.txt")  # actors of the last run, removed at the next start


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--obstacle-distance", type=float, default=15.0, help="metres ahead along the lane")
    ap.add_argument("--obstacle-lateral", type=float, default=0.0,
                    help="sideways shift of the obstacle in metres (positive = to the RIGHT of the lane centre)")
    ap.add_argument("--obstacle-blueprint", default="vehicle.audi.tt")
    ap.add_argument("--obstacles", default="",
                    help='several parked cars: "dist:lateral,dist:lateral,..." in metres along the lane, '
                         'lateral + = RIGHT of the lane centre, e.g. "15:0,35:3.5,55:0" (overrides '
                         '--obstacle-distance/--obstacle-lateral). Keep ~20 m between cars: the ego needs '
                         'room to change lanes between them, otherwise it stops (blocked).')
    ap.add_argument("--course", choices=["sem"], default=None,
                    help="obstacle course preset: 'sem' = 8 pins in a slalom (overrides --obstacles)")
    ap.add_argument("--course-count", type=int, default=12, help="number of pins for --course")
    ap.add_argument("--course-start", type=float, default=15.0, help="distance of the first row of pins [m]")
    ap.add_argument("--course-spacing", type=float, default=20.0,
                    help="distance between rows of pins [m] (+-2 m random); below ~18 m a full lane change between rows may not fit and the car stops")
    ap.add_argument("--course-min-lanes", type=int, default=2,
                    help="the course needs at least this many lanes in the driving direction")
    ap.add_argument("--seed", type=int, default=None, help="repeat a course layout (the seed of each run is printed)")
    ap.add_argument("--pin-blueprint", default="",
                    help="CARLA prop used as a pin (default: first available of " + ", ".join(PIN_BLUEPRINTS) + ")")
    ap.add_argument("--lidar-profile", default="",
                    help="LiDAR profile yaml (default: config/lidar_profiles_emx_bafe.yaml = RoboSense EMX if "
                         "present, else config/lidar_profiles.yaml)")
    ap.add_argument("--map", default="", help="load this CARLA map first, e.g. Town04 (default: keep the current map)")
    ap.add_argument("--max-road-yaw", type=float, default=None,
                    help="max heading change [deg] allowed along the test stretch (default 8 for one car, "
                         "30 for several: long stretches are rarely perfectly straight)")
    ap.add_argument("--drive", action="store_true", help="drive the ego vehicle with the stack's steering command")
    ap.add_argument("--speed", type=float, default=10.0, help="target speed in km/h for --drive")
    ap.add_argument("--steer-topic", default="commands/KalmanAngle", help="steering topic (deg, + = right)")
    ap.add_argument("--blocked-topic", default="/bev_planner/blocked")
    ap.add_argument("--keep-old", action="store_true",
                    help="do not remove leftover test actors (hero / test_obstacle / their sensors) at start")
    return ap.parse_args()


TEST_ROLES = ("hero", "test_obstacle")
OBSTACLE_BLUEPRINTS = ("vehicle.audi.tt", "vehicle.lincoln.mkz_2020", "vehicle.nissan.patrol",
                       "vehicle.mini.cooper_s_2021")


def course_plan(args, lanes=(0.0, 3.5)):
    """
    Pins scattered over the lanes (lateral offsets of the lane centres, + = right, ego lane = 0).
    Rows of 1-2 pins; a row never blocks every lane, at least one lane stays free in two consecutive
    rows (the ego starts in lane 0), and each row blocks a lane that was free before, so the course is
    passable but the car always has to react.
    Returns [(distance, lateral), ...].
    """
    if args.seed is None:
        args.seed = random.randrange(10000)
    rng = random.Random(args.seed)
    lanes = sorted(lanes)
    n_lanes = len(lanes)
    free_prev = {lanes.index(0.0)}
    plan, d = [], args.course_start
    while len(plan) < args.course_count:
        k = min(rng.choice((1, 1, 2)) if n_lanes >= 3 else 1, args.course_count - len(plan), n_lanes - 1)
        for _ in range(200):
            blocked = set(rng.sample(range(n_lanes), k))
            free = set(range(n_lanes)) - blocked
            reachable = bool(free & free_prev)
            if reachable and blocked & free_prev:  # passable, and the ego has to react
                break
        for i in sorted(blocked):
            jitter = rng.uniform(-0.4, 0.4)
            plan.append((round(d + rng.uniform(-1.0, 1.0), 1), round(lanes[i] + jitter, 2)))
        free_prev = free
        d += args.course_spacing + rng.uniform(-2.0, 2.0)
    return sorted(plan)


def lane_offsets(wp):
    """Lateral offsets [m] of all lane centres of wp's driving direction (+ = right, wp's lane = 0)."""
    offsets = [0.0]
    for step, sign in (("get_right_lane", 1.0), ("get_left_lane", -1.0)):
        current, off = wp, 0.0
        while True:
            nxt = getattr(current, step)()
            if (nxt is None or nxt.lane_type != carla.LaneType.Driving
                    or (nxt.lane_id > 0) != (wp.lane_id > 0)):
                break
            off += sign * 0.5 * (current.lane_width + nxt.lane_width)
            offsets.append(off)
            current = nxt
    return sorted(offsets)


def obstacle_list(args, lanes=(0.0, 3.5)):
    """[(distance, lateral), ...] from --course, --obstacles, or the single --obstacle-distance/--obstacle-lateral."""
    if args.course:
        return course_plan(args, lanes)
    if not args.obstacles.strip():
        return [(args.obstacle_distance, args.obstacle_lateral)]
    out = []
    for item in args.obstacles.split(","):
        d, lat = item.split(":")
        out.append((float(d), float(lat)))
    return sorted(out)


def pin_blueprint(library, name):
    for candidate in ([name] if name else []) + list(PIN_BLUEPRINTS):
        found = library.filter(candidate)
        if len(found):
            return found[0]
    raise RuntimeError("No pin-like prop found; pass one with --pin-blueprint (see world.get_blueprint_library())")


def find_blueprint(library, name, fallback="vehicle.audi.tt"):
    try:
        return library.find(name)
    except (IndexError, RuntimeError):
        return library.find(fallback)


def destroy_actors(client, actors):
    """Destroy actors in one synchronous batch (works even if some are already gone)."""
    ids = [a.id for a in actors if a is not None]
    if ids:
        client.apply_batch_sync([carla.command.DestroyActor(i) for i in ids], True)
    return len(ids)


def cleanup_previous(client, world):
    """Remove test actors left over by earlier runs (crashed or killed scripts)."""
    actors = world.get_actors()
    vehicles = [a for a in actors.filter("vehicle.*")
                if a.attributes.get("role_name") in TEST_ROLES
                or a.attributes.get("role_name", "").startswith("lidar_npc")]
    vehicle_ids = {v.id for v in vehicles}
    sensors = [a for a in actors.filter("sensor.*")
               if (a.parent is not None and a.parent.id in vehicle_ids)
               or a.parent is None and (a.type_id.startswith("sensor.lidar") or a.type_id.startswith("sensor.camera"))]
    # props (pins) cannot always carry a role_name: use the ids saved by the last run
    props = []
    if ID_FILE.exists():
        old_ids = {int(x) for x in ID_FILE.read_text().split() if x.strip().isdigit()}
        props = [a for a in actors.filter("static.prop.*") if a.id in old_ids]
    props += [a for a in actors.filter("static.prop.*") if a.attributes.get("role_name") == "test_obstacle"
              and a not in props]
    n = destroy_actors(client, sensors + vehicles + props)
    if n:
        print(f"Removed {n} leftover test actors from earlier runs")


def straight_lane_ahead(wp, length, step=2.0, max_yaw_change=8.0, min_lanes=1):
    """True if the lane ahead of wp is a plain straight road: no junction, heading change below
    max_yaw_change degrees, a single continuation (no fork) and the same lanes in this driving
    direction (at least min_lanes, the ego lane keeping its position) over `length` metres."""
    yaw0 = wp.transform.rotation.yaw
    current = wp
    lanes0 = lane_offsets(wp)
    if len(lanes0) < min_lanes:
        return False
    for _ in range(int(length / step)):
        if min_lanes > 1 and len(lane_offsets(current)) < len(lanes0):  # a lane ends: pins could be off-road
            return False
        if current.is_junction:
            return False
        nxt = current.next(step)
        if len(nxt) != 1:
            return False
        current = nxt[0]
        dyaw = (current.transform.rotation.yaw - yaw0 + 180.0) % 360.0 - 180.0
        if abs(dyaw) > max_yaw_change:
            return False
    return not current.is_junction


def spawn_scenario(world, client, args, config, spawned):
    """Ego (hero) + one or more parked obstacles ahead along the same lane. Returns (ego, [obstacles])."""
    library = world.get_blueprint_library()
    carla_map = world.get_map()
    pins = args.course is not None
    if pins and args.seed is None:
        args.seed = random.randrange(10000)  # fixed for this run, printed at the end
    plan = obstacle_list(args)
    max_yaw = args.max_road_yaw if args.max_road_yaw is not None else (
        8.0 if len(plan) == 1 and not pins else 45.0 if pins else 30.0)

    vehicle_bp = library.find("vehicle.tesla.model3")
    vehicle_bp.set_attribute("role_name", "hero")
    vehicle_bp.set_attribute("ros_name", "ego")

    # start candidates: the map's spawn points, then points every 20 m on every driving lane (long
    # courses need long clean stretches), in a seed-dependent order
    starts = [(sp, carla_map.get_waypoint(sp.location, lane_type=carla.LaneType.Driving))
              for sp in carla_map.get_spawn_points()]
    extra = [w for w in carla_map.generate_waypoints(20.0) if w.lane_type == carla.LaneType.Driving]
    random.Random(args.seed or 0).shuffle(extra)
    for w in extra:
        t = carla.Transform(carla.Location(w.transform.location.x, w.transform.location.y,
                                           w.transform.location.z + 0.5), w.transform.rotation)
        starts.append((t, w))

    counts = [args.course_count] + [c for c in (10, 8, 6) if c < args.course_count] if pins else [None]
    for count in counts:
        if pins and count != args.course_count:
            print(f"No stretch long enough for {args.course_count} pins, trying {count} ...")
        if pins:
            args.course_count = count
        result = _place_on_first_fitting(world, client, args, library, vehicle_bp, starts, plan, pins,
                                         max_yaw, spawned)
        if result is not None:
            return result
    hint = (f" For --course sem the road needs {args.course_min_lanes}+ lanes in one direction: try Town04."
            if pins else "")
    raise RuntimeError(f"Could not place the ego and {len(plan)} obstacle(s) on a suitable lane "
                       f"(try fewer/closer obstacles or a larger --max-road-yaw).{hint}")


def _place_on_first_fitting(world, client, args, library, vehicle_bp, starts, plan, pins, max_yaw, spawned):
    for spawn_point, wp in starts:
        # check the road FIRST (no actor needed): avoid junctions, forks, sharp bends (and for the
        # course: enough lanes in this direction) along the whole test stretch
        if wp is None:
            continue
        if pins:  # pins scattered over the real lanes of this road
            lanes = lane_offsets(wp)
            if len(lanes) < args.course_min_lanes:
                continue
            plan = obstacle_list(args, lanes=lanes)
        if not straight_lane_ahead(wp, plan[-1][0] + 10.0, max_yaw_change=max_yaw,
                                   min_lanes=args.course_min_lanes if pins else 1):
            continue
        vehicle = world.try_spawn_actor(vehicle_bp, spawn_point)
        if vehicle is None:
            continue
        spawned.append(vehicle)
        obstacles = []
        for i, (dist, lateral) in enumerate(plan):
            nxt = wp.next(dist)
            if not nxt:
                break
            if pins:
                bp = pin_blueprint(library, args.pin_blueprint)
            else:
                bp = find_blueprint(library, args.obstacle_blueprint if len(plan) == 1
                                    else OBSTACLE_BLUEPRINTS[i % len(OBSTACLE_BLUEPRINTS)])
            if bp.has_attribute("role_name"):
                bp.set_attribute("role_name", "test_obstacle")
            t = nxt[0].transform
            right = t.get_right_vector()  # CARLA: right-pointing unit vector of the lane
            t.location.x += right.x * lateral
            t.location.y += right.y * lateral
            t.location.z += 0.05 if pins else 0.4
            obstacle = world.try_spawn_actor(bp, t)
            if obstacle is None:
                break
            spawned.append(obstacle)
            obstacles.append(obstacle)
        if len(obstacles) == len(plan):
            args.placed_plan = plan
            return vehicle, obstacles
        # this spawn point did not work: remove what was created here and try the next one.
        # Server-side batch destroy: actor.destroy() right after spawning (asynchronous mode, no
        # tick yet) prints "already dead" and leaves the actor in the world
        destroy_actors(client, obstacles + [vehicle])
        for a in obstacles + [vehicle]:
            spawned.remove(a)
    return None


def spawn_sensors(world, vehicle, config, spawned):
    library = world.get_blueprint_library()

    lidar_bp = library.find("sensor.lidar.ray_cast")
    lidar_bp.set_attribute("ros_name", "lidar")
    lidar_bp.set_attribute("sensor_tick", "0.0")
    lidar_bp.set_attribute("dropoff_general_rate", "0.0")
    lidar_bp.set_attribute("noise_stddev", "0.0")
    skipped = []
    for key, value in config["lidar"].items():  # after the defaults: the profile may set noise / dropoff
        if lidar_bp.has_attribute(key):
            lidar_bp.set_attribute(key, str(value))
        else:
            skipped.append(key)  # e.g. min_range_postfilter: handled by roi_filter_bafe (min_range)
    if skipped:
        print(f"LiDAR profile keys that are not CARLA attributes (ignored here): {', '.join(skipped)}")
    m = config["mount"]
    lidar_tf = carla.Transform(carla.Location(x=m["x"], y=m["y"], z=m["z"]),
                               carla.Rotation(pitch=m.get("pitch", 0.0), roll=m.get("roll", 0.0), yaw=m.get("yaw", 0.0)))
    lidar = world.spawn_actor(lidar_bp, lidar_tf, attach_to=vehicle, attachment_type=carla.AttachmentType.Rigid)
    spawned.append(lidar)
    lidar.enable_for_ros()

    cam_bp = library.find("sensor.camera.rgb")
    cam_bp.set_attribute("ros_name", "rgb_front")
    cam_bp.set_attribute("image_size_x", str(CAMERA_SIZE[0]))
    cam_bp.set_attribute("image_size_y", str(CAMERA_SIZE[1]))
    cam_bp.set_attribute("fov", str(CAMERA_FOV))
    cam_bp.set_attribute("sensor_tick", "0.05")  # 20 Hz
    cam_tf = carla.Transform(carla.Location(x=CAMERA_MOUNT["x"], y=CAMERA_MOUNT["y"], z=CAMERA_MOUNT["z"]),
                             carla.Rotation(pitch=CAMERA_MOUNT["pitch"]))
    camera = world.spawn_actor(cam_bp, cam_tf, attach_to=vehicle, attachment_type=carla.AttachmentType.Rigid)
    spawned.append(camera)
    camera.enable_for_ros()
    return lidar, camera


def watch_collisions(world, vehicle, spawned):
    """Collision sensor on the ego: every contact is printed (in Shell Eco-marathon a contact with an
    obstacle invalidates the attempt). Returns the list the events are appended to."""
    events = []
    bp = world.get_blueprint_library().find("sensor.other.collision")
    sensor = world.spawn_actor(bp, carla.Transform(), attach_to=vehicle)
    spawned.append(sensor)

    def on_hit(event):
        other = event.other_actor.type_id if event.other_actor is not None else "unknown"
        if events and time.time() - events[-1][0] < 1.0 and events[-1][1] == other:
            return  # the same contact is reported many times per second
        events.append((time.time(), other))
        print(f"!!! COLLISION with {other}")
    sensor.listen(on_hit)
    return events


def count_passed(vehicle, obstacles):
    """Obstacles that are already behind the ego's rear bumper."""
    t = vehicle.get_transform()
    fwd = t.get_forward_vector()
    n = 0
    for o in obstacles:
        loc = o.get_location()
        if (loc.x - t.location.x) * fwd.x + (loc.y - t.location.y) * fwd.y < -2.5:
            n += 1
    return n


def follow_with_spectator(world, vehicle):
    t = vehicle.get_transform()
    back = t.get_forward_vector()
    loc = t.location - back * 8.0 + carla.Location(z=4.0)
    world.get_spectator().set_transform(carla.Transform(loc, carla.Rotation(pitch=-20.0, yaw=t.rotation.yaw)))


class StackListener:
    """Minimal rclpy subscriber for the steering command and the planner's blocked flag."""

    def __init__(self, steer_topic, blocked_topic):
        import rclpy
        from std_msgs.msg import Bool, Float64
        self.rclpy = rclpy
        try:  # let THIS script handle Ctrl+C, so the CARLA actors are always cleaned up
            from rclpy.signals import SignalHandlerOptions
            rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        except (ImportError, TypeError):
            rclpy.init()
        self.node = rclpy.create_node("carla_drive_bridge_bafe")
        self.steer_deg, self.blocked, self.last_msg = 0.0, False, 0.0
        self.node.create_subscription(Float64, steer_topic, self._steer, 1)
        self.node.create_subscription(Bool, blocked_topic, self._blocked, 1)

    def _steer(self, msg):
        self.steer_deg, self.last_msg = float(msg.data), time.time()

    def _blocked(self, msg):
        self.blocked = bool(msg.data)

    def spin_once(self):
        self.rclpy.spin_once(self.node, timeout_sec=0.0)

    def close(self):
        try:
            self.node.destroy_node()
            if self.rclpy.ok():
                self.rclpy.shutdown()
        except Exception as e:  # never let ROS shutdown errors block the CARLA cleanup
            print(f"(ROS shutdown: {e})")


def main():
    args = parse_args()
    config_dir = Path(__file__).resolve().parents[1] / "config"
    profile = Path(args.lidar_profile) if args.lidar_profile else (
        config_dir / "lidar_profiles_emx_bafe.yaml" if (config_dir / "lidar_profiles_emx_bafe.yaml").exists()
        else config_dir / "lidar_profiles.yaml")
    if not profile.is_absolute() and not profile.exists():
        profile = config_dir / profile
    config = yaml.safe_load(profile.read_text())
    lc = config["lidar"]
    print(f"LiDAR profile {profile.name}: {lc['channels']} channels, {lc['points_per_second']} pts/s, "
          f"{lc['horizontal_fov']} x ({lc['upper_fov']}..{lc['lower_fov']}) deg, mount {config['mount']}")

    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)
    world = client.get_world()
    if args.map and not world.get_map().name.endswith(args.map):
        print(f"Loading map {args.map} (can take a minute)...")
        client.set_timeout(120.0)
        world = client.load_world(args.map)
        client.set_timeout(30.0)
    if world.get_settings().synchronous_mode:
        raise RuntimeError("CARLA is in synchronous mode. This script expects asynchronous mode.")

    # closing the terminal (SIGHUP) or `kill` (SIGTERM) also go through the cleanup below
    def _stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGHUP, _stop)

    if not args.keep_old:
        cleanup_previous(client, world)

    spawned = []  # every actor created by this run, destroyed in `finally`
    listener = None
    try:
        vehicle, obstacles = spawn_scenario(world, client, args, config, spawned)
        for obstacle in obstacles:
            if obstacle.type_id.startswith("vehicle."):  # props (pins) have no controls
                obstacle.apply_control(carla.VehicleControl(hand_brake=True))
        lidar, camera = spawn_sensors(world, vehicle, config, spawned)
        collisions = watch_collisions(world, vehicle, spawned)
        ID_FILE.write_text(" ".join(str(a.id) for a in spawned))
        desc = "\n  ".join(f"{i + 1}. {o.type_id.split('.')[-1]:14s} {d:5.1f} m ahead, {lat:+.2f} m sideways"
                           for i, (o, (d, lat)) in enumerate(zip(obstacles, args.placed_plan)))
        print(f"Ego {vehicle.id} | LiDAR {lidar.id}, camera {camera.id} | obstacles (sideways + = right):\n  {desc}")
        if args.course:
            print(f"Course seed {args.seed} (repeat this layout with --seed {args.seed})")
        print("Check the camera topic with: ros2 topic list | grep rgb_front")

        if not args.drive:
            vehicle.apply_control(carla.VehicleControl(hand_brake=True))
            print("Stationary mode. Ctrl+C to stop.")
            while True:
                follow_with_spectator(world, vehicle)
                time.sleep(0.1)

        listener = StackListener(args.steer_topic, args.blocked_topic)
        max_steer = vehicle.get_physics_control().wheels[0].max_steer_angle  # degrees
        print(f"Drive mode: target {args.speed} km/h, max wheel angle {max_steer:.1f} deg. Ctrl+C to stop.")
        last_print = 0.0
        finished = False
        while True:
            listener.spin_once()
            v = vehicle.get_velocity()
            speed_kmh = 3.6 * math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2)
            stale = time.time() - listener.last_msg > 1.0
            ctrl = carla.VehicleControl()
            # CARLA steer is in [-1, 1], positive = right, same sign as the stack's steering degrees
            ctrl.steer = max(-1.0, min(1.0, listener.steer_deg / max_steer))
            if listener.blocked or stale:
                ctrl.throttle, ctrl.brake = 0.0, 1.0
            else:
                err = args.speed - speed_kmh
                ctrl.throttle = max(0.0, min(0.6, 0.08 * err))
                ctrl.brake = 0.0 if err > -2.0 else min(1.0, -0.05 * err)
            vehicle.apply_control(ctrl)
            follow_with_spectator(world, vehicle)
            passed = count_passed(vehicle, obstacles)
            if passed == len(obstacles) and not finished:
                finished = True
                print(f"*** All {len(obstacles)} obstacles passed, collisions: {len(collisions)} ***")
            if time.time() - last_print > 1.0:
                last_print = time.time()
                # CARLA is left-handed (z up): positive yaw rate = clockwise seen from above = turning right
                yaw_rate = vehicle.get_angular_velocity().z
                turning = "RIGHT" if yaw_rate > 2.0 else "LEFT" if yaw_rate < -2.0 else "straight"
                state = "BRAKE (blocked)" if listener.blocked else "BRAKE (no steering msg)" if stale else "drive"
                print(f"[{state}] steer cmd {listener.steer_deg:+5.1f} deg (+ = right) -> carla steer "
                      f"{ctrl.steer:+.2f} | speed {speed_kmh:4.1f} km/h | vehicle turning {turning} "
                      f"({yaw_rate:+.1f} deg/s) | passed {passed}/{len(obstacles)} | collisions {len(collisions)}")
            time.sleep(0.05)

    except KeyboardInterrupt:
        print("Stopping simulation...")
    finally:
        # sensors first, then vehicles; done before the ROS shutdown so nothing can skip it
        n = destroy_actors(client, list(reversed(spawned)))
        print(f"Actors destroyed: {n}")
        try:
            ID_FILE.unlink()
        except OSError:
            pass
        if listener is not None:
            listener.close()


if __name__ == "__main__":
    main()