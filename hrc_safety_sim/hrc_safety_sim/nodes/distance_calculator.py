#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseArray
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32
import numpy as np
from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener


# Exact link names from iiwa_urdf.xacro (prefix="")
ROBOT_LINKS = [
    'link_0', 'link_1', 'link_2', 'link_3',
    'link_4', 'link_5', 'link_6', 'link_7', 'tool0',
]


class DistanceCalculator(Node):

    def __init__(self):
        super().__init__('distance_calculator')

        # TF listener for robot link positions
        self.tf_buffer   = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Subscribers
        self.create_subscription(
            PoseArray, '/kinect/skeleton', self.skeleton_callback, 10)
        self.create_subscription(
            JointState, '/joint_states', self.joint_states_callback, 10)

        # Publishers
        self.distance_pub  = self.create_publisher(Float32, '/safety/min_distance',   10)
        self.human_vel_pub = self.create_publisher(Float32, '/safety/human_velocity',  10)

        # State
        self.skeleton_current  = None
        self.skeleton_previous = None
        self.previous_time     = None
        self.robot_positions   = []
        self.velocity_filtered = 0.0

        # Update robot positions at 10 Hz
        self.create_timer(0.1, self.update_robot_positions)

        self.get_logger().info('Distance Calculator ready')
        self.get_logger().info(f'Monitoring links: {ROBOT_LINKS}')

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def skeleton_callback(self, msg: PoseArray):
        current_time = self.get_clock().now()

        # Compute velocity BEFORE overwriting skeleton_current
        if self.skeleton_current is not None and self.previous_time is not None:
            vel_msg      = Float32()
            vel_msg.data = float(self.compute_velocity(msg, current_time))
            self.human_vel_pub.publish(vel_msg)

        # Now shift current → previous
        self.skeleton_previous = self.skeleton_current
        self.previous_time     = current_time
        self.skeleton_current  = msg

        # Distance
        if len(self.robot_positions) > 0:
            min_dist       = self.compute_min_distance()
            dist_msg       = Float32()
            dist_msg.data  = float(min_dist)
            self.distance_pub.publish(dist_msg)

    def joint_states_callback(self, msg: JointState):
        """Trigger a robot position refresh whenever joints move."""
        pass   # handled by the 10 Hz timer

    def update_robot_positions(self):
        """Look up world→link_X for every KUKA link via TF."""
        positions = []
        for link in ROBOT_LINKS:
            try:
                tf = self.tf_buffer.lookup_transform(
                    'world', link, rclpy.time.Time())
                positions.append(np.array([
                    tf.transform.translation.x,
                    tf.transform.translation.y,
                    tf.transform.translation.z,
                ]))
            except TransformException:
                pass   # TF not ready yet — skip silently
        self.robot_positions = positions

    # ── Distance ──────────────────────────────────────────────────────────────

    def compute_min_distance(self) -> float:
        min_dist = float('inf')
        for pose in self.skeleton_current.poses:
            hp = np.array([pose.position.x,
                           pose.position.y,
                           pose.position.z])
            for rp in self.robot_positions:
                d = np.linalg.norm(hp - rp)
                if d < min_dist:
                    min_dist = d
        return min_dist

    # ── Human velocity ────────────────────────────────────────────────────────

    def compute_velocity(self, current_msg: PoseArray, current_time) -> float:
        # Use spine_mid (joint index 3) — most stable joint for velocity tracking
        # NOTE: skeleton_current is still the PREVIOUS frame at this point in the
        # callback — it has not been overwritten yet (see skeleton_callback order)
        cur  = current_msg.poses[3]
        prev = self.skeleton_current.poses[3]

        cur_pos  = np.array([cur.position.x,  cur.position.y,  cur.position.z])
        prev_pos = np.array([prev.position.x, prev.position.y, prev.position.z])

        disp = np.linalg.norm(cur_pos - prev_pos)
        dt   = (current_time - self.previous_time).nanoseconds / 1e9

        if dt > 0.001:   # guard against duplicate timestamps
            raw = min(disp / dt, 1.80)   # clamp to ISO/TS 15066 max human speed
            self.velocity_filtered = (0.6 * raw +
                                      0.4 * self.velocity_filtered)
            return self.velocity_filtered
        return self.velocity_filtered


def main(args=None):
    rclpy.init(args=args)
    node = DistanceCalculator()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
