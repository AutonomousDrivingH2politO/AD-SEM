
import math

import carla
import rclpy

from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from tf2_ros import TransformBroadcaster


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class CarlaOdometry(Node):

    def __init__(self):
        super().__init__("carla_odometry")


        client = carla.Client("localhost", 2000)
        client.set_timeout(5.0)

        self.world = client.get_world()

        heroes = [
            actor
            for actor in self.world.get_actors().filter("vehicle.*")
            if actor.attributes.get("role_name") == "hero"
        ]

        if len(heroes) != 1:
            raise RuntimeError(
                f"Expected one hero vehicle, found {len(heroes)}"
            )

        self.ego_id = heroes[0].id

        self.odom_pub = self.create_publisher(
            Odometry, "/carla/ego/odom", 10
        )

        self.tf_broadcaster = TransformBroadcaster(self)

        self.origin = None
        self.last_frame = None
        self.last_time = None
        self.last_yaw = None

        self.timer = self.create_timer(
            0.05, self.update
        )

        self.get_logger().info(
            f"CARLA odometry started | ego ID: {self.ego_id}"
        )

    def update(self):
        snapshot = self.world.get_snapshot()
        actor = snapshot.find(self.ego_id)

        if actor is None:
            self.get_logger().warn(
                "Hero actor missing from snapshot"
            )
            return

        if snapshot.frame == self.last_frame:
            return

        t = snapshot.timestamp.elapsed_seconds
        transform = actor.get_transform()

        location = transform.location
        rotation = transform.rotation
        velocity = actor.get_velocity()

        # Initial pose defines the odom origin.
        if self.origin is None:
            self.origin = (
                location.x,
                location.y,
                location.z,
                math.radians(rotation.yaw)
            )

        x0, y0, z0, yaw0 = self.origin

        dx = location.x - x0
        dy = location.y - y0

        c0 = math.cos(yaw0)
        s0 = math.sin(yaw0)

        # CARLA left-handed coordinates -> ROS right-handed
        # odom frame is aligned with the initial ego heading.
        x = c0 * dx + s0 * dy
        y = s0 * dx - c0 * dy
        z = location.z - z0

        yaw = wrap_angle(
            -math.radians(rotation.yaw) + yaw0
        )

        # Quaternion: planar yaw rotation
        qz = math.sin(yaw / 2.0)
        qw = math.cos(yaw / 2.0)

        # Velocity expressed in the ego frame
        current_yaw = math.radians(rotation.yaw)

        c = math.cos(current_yaw)
        s = math.sin(current_yaw)

        vx = c * velocity.x + s * velocity.y
        vy = s * velocity.x - c * velocity.y

        # Angular rate from successive poses
        wz = 0.0

        if self.last_time is not None:
            dt = t - self.last_time
            if dt > 0 and self.last_yaw is not None:
                wz = wrap_angle(
                    yaw - self.last_yaw
                ) / dt

        self.last_frame = snapshot.frame
        self.last_time = t
        self.last_yaw = yaw

        # Timestamp from the CARLA simulation
        stamp_ns = int(round(t * 1_000_000_000))
        sec, nanosec = divmod(
            stamp_ns, 1_000_000_000
        )

        # Publish nav_msgs/Odometry
        odom = Odometry()

        odom.header.stamp.sec = sec
        odom.header.stamp.nanosec = nanosec
        odom.header.frame_id = "odom"
        odom.child_frame_id = "ego"

        odom.pose.pose.position.x = x
        odom.pose.pose.position.y = y
        odom.pose.pose.position.z = z

        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw

        odom.twist.twist.linear.x = vx
        odom.twist.twist.linear.y = vy
        odom.twist.twist.angular.z = wz

        self.odom_pub.publish(odom)

        # Publish odom -> ego dynamic TF
        tf_msg = TransformStamped()

        tf_msg.header = odom.header
        tf_msg.child_frame_id = "ego"

        tf_msg.transform.translation.x = x
        tf_msg.transform.translation.y = y
        tf_msg.transform.translation.z = z

        tf_msg.transform.rotation.z = qz
        tf_msg.transform.rotation.w = qw

        self.tf_broadcaster.sendTransform(tf_msg)


def main(args=None):
    rclpy.init(args=args)
    node = None

    try:
        node = CarlaOdometry()
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
