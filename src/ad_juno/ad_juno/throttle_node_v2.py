#!/usr/bin/env python3
"""
Throttle node with BOTH:
  • Speed-hysteresis control (open under `open_thresh`, close above `close_thresh`)
  • Safety timeout (force-close if speed topic goes silent for `open_timeout_sec`)
  • Optimised QoS settings (depth = 1 everywhere, BEST_EFFORT on high-rate sensors)

Topics (adapt to your shared_objects.ROS_utils.Topics mapping):
  - speed            (std_msgs/Float32) : current vehicle speed  [km/h]
  - requested_speed  (std_msgs/Float32) : live update of open_thresh
  - throttle         (std_msgs/Float32) : command to intake valve (50 = open, 0 = closed)
  - stop             (std_msgs/Bool)    : external emergency stop
  - model_enable     (std_msgs/Bool)    : perception / segmentation ready
  - engine_enable    (std_msgs/Bool)    : ECU says ICE is allowed to run
  - throttle_debug   (diagnostic_msgs/DiagnosticArray) : timestamped internal state for rosbags
"""

import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.duration import Duration
from std_msgs.msg import Float32, Bool
from shared_objects.ROS_utils import Topics


class ThrottleSafeHyst(Node):
    """ROS 2 node that opens the intake valve when speed is low and all enables are true,
    with hysteresis to avoid chattering and a watchdog timeout to prevent runaway open."""

    # --------------------------------------------------
    # Constructor
    # --------------------------------------------------
    def __init__(self):
        super().__init__("throttle_node")
        self.logger = self.get_logger()

        # ---------- Tunable parameters -----------------
        self.open_thresh = 4.0  # km/h : open when speed <= open_thresh
        self.close_thresh = 8.0  # km/h : close when speed >= close_thresh
        self.throttle_cmd_val = 60.0  # value sent when valve is open
        self.open_timeout_sec = 2.5  # safety watchdog (seconds)
        self.lockout_sec = 2.0  # FIX: seconds to stay closed after a watchdog trip
        self.check_period = 0.05  # watchdog / housekeeping period (s)
        # ------------------------------------------------

        # ---------------- Internal state ---------------
        self._stop = False
        self._model_enable = False
        self._engine_enable = True
        self._valve_open = False
        self._speed = float("nan")  # km/h, NaN until the first speed sample (debug only)
        self._throttle_cmd = 0.0  # last command sent (debug only)
        self.open_timeout_dur = Duration(seconds=self.open_timeout_sec)
        self.lockout_dur = Duration(seconds=self.lockout_sec)
        self._last_speed_ts: Duration | None = None  # reset every cb_speed call
        self._lockout_until: Duration | None = None
        # ------------------------------------------------

        # -------- QoS profiles (depth = 1) -------------
        cmd_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        speed_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        flag_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        debug_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        # ------------------------------------------------

        self.debug = (
            self.declare_parameter("debug", False).get_parameter_value().bool_value
        )
        # Independent from `debug` (console logs) so that bags always contain the state
        self.publish_debug = (
            self.declare_parameter("publish_debug", True)
            .get_parameter_value()
            .bool_value
        )

        # -------------- Publishers & subs --------------
        tn = Topics().topic_names
        self.throttle_pub = self.create_publisher(Float32, tn["throttle"], cmd_qos)

        self.create_subscription(Float32, tn["speed"], self.cb_speed, speed_qos)
        self.create_subscription(
            Float32, tn["requested_speed"], self.cb_requested_speed, flag_qos
        )
        self.create_subscription(Bool, tn["stop"], self.cb_stop, flag_qos)
        self.create_subscription(
            Bool, tn["model_enable"], self.cb_model_enable, flag_qos
        )
        self.create_subscription(
            Bool, tn["engine_enable"], self.cb_engine_enable, flag_qos
        )
        # ------------------------------------------------

        # Periodic timer to enforce timeout even if no new speed arrives
        self.create_timer(self.check_period, self.watchdog)

        if self.publish_debug:
            self.debug_pub = self.create_publisher(
                DiagnosticArray, tn["throttle_debug"], debug_qos
            )
            self.create_timer(self.check_period, self.publish_debug_state)

        self.get_logger().info("ThrottleSafeHyst node ready")
        self.get_logger().info(
            f"Engine enable: {self._engine_enable}, Model enable: {self._model_enable}"
        )

    # ==================================================
    # Subscription callbacks (update internal state)
    # ==================================================
    def cb_stop(self, msg: Bool):
        self._stop = msg.data

    def cb_model_enable(self, msg: Bool):
        self.get_logger().info("Enable received")
        self._model_enable = msg.data

    def cb_engine_enable(self, msg: Bool):
        self._engine_enable = msg.data

    def cb_requested_speed(self, msg: Float32):
        """Allow runtime update of the lower threshold; keep the gap constant."""
        self.open_thresh = float(msg.data)
        # keep close_thresh >= open_thresh + 3 km/h
        self.close_thresh = self.open_thresh + 3.0
        self.get_logger().info(
            f"Updated thresholds: open <= {self.open_thresh:.2f}  "
            f"close >= {self.close_thresh:.2f}"
        )

    # ==================================================
    # Core logic triggered by every speed sample
    # ==================================================
    def cb_speed(self, msg: Float32):
        speed = msg.data
        self._speed = speed
        now = self.get_clock().now()
        self._last_speed_ts = now  # always update, regardless of valve state

        in_lockout = self._lockout_until is not None and now < self._lockout_until

        should_open = (
            not self._valve_open
            and not self._stop
            and self._model_enable
            and self._engine_enable
            and speed <= self.open_thresh
            and not in_lockout
        )

        if should_open:
            self._valve_open = True
            self.publish_throttle(self.throttle_cmd_val)
            if self.debug:
                self.get_logger().info(
                    f"Valve OPEN  (speed={speed:.2f} <= {self.open_thresh})"
                )
            return

        should_close = self._valve_open and (
            speed >= self.close_thresh
            or self._stop
            or not self._model_enable
            or not self._engine_enable
        )

        if should_close:
            self._valve_open = False
            self.publish_throttle(0.0)
            self.get_logger().debug(
                f"Valve CLOSE (speed={speed:.2f} >= {self.close_thresh} or disable flag)"
            )  # Otherwise keep current state (inside hysteresis band).

    # ==================================================
    # Watchdog timer – closes valve on speed topic silence
    # ==================================================
    def watchdog(self):
        now = self.get_clock().now()
        # Check lockout expiry
        if self._lockout_until is not None and now >= self._lockout_until:
            self._lockout_until = None
            self.get_logger().info("Lockout expired, valve eligible to open again")

        if not self._valve_open:
            return

        # Close only if speed topic has gone silent
        if (
            self._last_speed_ts is not None
            and (now - self._last_speed_ts) >= Duration(seconds=self.open_timeout_sec)
        ):
            self._valve_open = False
            self._lockout_until = now + Duration(seconds=self.lockout_sec)
            self.publish_throttle(0.0)
            self.get_logger().warn(
                f"Speed topic silent for {self.open_timeout_sec}s → forced CLOSED"
            )

    # ==================================================
    # Helper: publish a brand-new message every time
    # ==================================================
    def publish_throttle(self, value: float):
        msg = Float32()
        msg.data = value
        self.throttle_pub.publish(msg)
        self._throttle_cmd = value
        if self.publish_debug:
            self.publish_debug_state()  # exact timestamp of every command
        if self.debug:
            self.logger.info(f"Published throttle command: {value:.2f}")
            self.logger.info(
                f"Internal state → stop: {self._stop}, model_enable: {self._model_enable}, "
                f"engine_enable: {self._engine_enable}, valve_open: {self._valve_open}"
            )

    # ==================================================
    # Helper: publish the timestamped internal state
    # ==================================================
    def publish_debug_state(self):
        now = self.get_clock().now()
        in_lockout = self._lockout_until is not None and now < self._lockout_until
        state = {
            "speed_kmh": f"{self._speed:.3f}",
            "open_thresh_kmh": f"{self.open_thresh:.3f}",
            "close_thresh_kmh": f"{self.close_thresh:.3f}",
            "throttle_cmd": f"{self._throttle_cmd:.1f}",
            # Flags as 0/1 so that they can be plotted directly
            "valve_open": str(int(self._valve_open)),
            "stop": str(int(self._stop)),
            "model_enable": str(int(self._model_enable)),
            "engine_enable": str(int(self._engine_enable)),
            "in_lockout": str(int(in_lockout)),
        }

        status = DiagnosticStatus()
        status.level = DiagnosticStatus.OK
        status.name = self.get_name()
        status.values = [KeyValue(key=k, value=v) for k, v in state.items()]

        msg = DiagnosticArray()
        msg.header.stamp = now.to_msg()
        msg.status = [status]
        self.debug_pub.publish(msg)


# ------------------------------------------------------
# Standard ROS 2 node boilerplate
# ------------------------------------------------------
def main(args=None):
    rclpy.init(args=args)
    node = ThrottleSafeHyst()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
