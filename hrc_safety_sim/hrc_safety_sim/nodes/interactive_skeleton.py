#!/usr/bin/env python3
"""
interactive_skeleton.py
========================
Autonomous skeleton that approaches the robot, bounces at the RED zone,
and retreats — in a continuous loop.

Now fully controllable from skeleton_teleop in real time:
  /skeleton/paused  Bool    — pause / resume motion
  /skeleton/speed   Float32 — approach speed in m/s (changed live)

The retreat speed is always 1.5× the approach speed so the demo
cycles at a reasonable pace regardless of approach setting.
"""

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from geometry_msgs.msg import PoseArray, Pose, Point, Quaternion
from std_msgs.msg import Header, Float32, String, Bool
import numpy as np

D_GREEN        = 1.0
D_RED          = 0.45
START_X        = 2.5
STOP_X         = 0.30
DEFAULT_SPEED  = 0.08   # m/s — matches teleop default
FIXED_Y        = 0.0
TORSO_Z        = 1.0


class AutonomousSkeleton(Node):

    def __init__(self):
        super().__init__('interactive_skeleton')
        self.set_parameters([Parameter('use_sim_time',
                                        Parameter.Type.BOOL, True)])

        self.skeleton_pub = self.create_publisher(
            PoseArray, '/kinect/skeleton', 10)
        self.velocity_pub = self.create_publisher(
            Float32, '/human/velocity', 10)

        # SSM feedback (for logging)
        self.create_subscription(String,  '/safety/current_zone',
                                 self._zone_cb,   10)
        self.create_subscription(Float32, '/safety/velocity_scale',
                                 self._scale_cb,  10)
        self.create_subscription(Float32, '/safety/min_distance',
                                 self._dist_cb,   10)
        # New: dynamic s_red / s_yellow feedback from ssm_dynamic_node
        self.create_subscription(Float32, '/safety/s_red',
                                 self._sred_cb,   10)
        self.create_subscription(Float32, '/safety/s_yellow',
                                 self._syellow_cb, 10)

        # Teleop control
        self.create_subscription(Bool,    '/skeleton/paused',
                                 self._pause_cb,  10)
        self.create_subscription(Float32, '/skeleton/speed',
                                 self._speed_cb,  10)

        # State
        self.x             = float(START_X)
        self.direction     = -1.0          # -1 = approach, +1 = retreat
        self.paused        = False
        self.approach_speed = DEFAULT_SPEED
        self.dt            = 1.0 / 30.0   # 30 Hz

        # SSM feedback values (for logging only)
        self.zone      = 'GREEN'
        self.scale     = 1.0
        self.min_dist  = 999.0
        self.s_red     = D_RED
        self.s_yellow  = D_GREEN

        self.create_timer(self.dt, self._update)

        self._print_header()

    def _print_header(self):
        self.get_logger().info('=' * 60)
        self.get_logger().info('  AUTONOMOUS SKELETON')
        self.get_logger().info(f'  Default speed : {DEFAULT_SPEED} m/s')
        self.get_logger().info('  Control via skeleton_teleop:')
        self.get_logger().info('    SPACE → pause/resume')
        self.get_logger().info('    Z     → speed +0.1 m/s')
        self.get_logger().info('    S     → speed -0.1 m/s')
        self.get_logger().info('    R     → reset speed')
        self.get_logger().info('=' * 60)

    # ── Teleop callbacks ──────────────────────────────────────────────────────

    def _pause_cb(self, msg: Bool):
        if msg.data != self.paused:
            self.paused = msg.data
            state = 'PAUSED ■' if self.paused else 'RUNNING ▶'
            self.get_logger().info(
                f'Skeleton {state}  x={self.x:.2f}m  '
                f'speed={self.approach_speed:.2f}m/s')

    def _speed_cb(self, msg: Float32):
        old = self.approach_speed
        self.approach_speed = float(np.clip(msg.data, 0.05, 2.0))
        if abs(self.approach_speed - old) > 0.001:
            self.get_logger().info(
                f'Speed updated: {old:.2f} → {self.approach_speed:.2f} m/s  '
                f'| S_red(current)={self.s_red:.3f}m')

    # ── SSM feedback callbacks (logging) ─────────────────────────────────────

    def _zone_cb(self, msg: String):
        if msg.data != self.zone:
            self.zone = msg.data
            self.get_logger().info(
                f'ZONE → {self.zone:6s} | '
                f'd={self.min_dist:.3f}m  '
                f'S_red={self.s_red:.3f}m  '
                f'S_yellow={self.s_yellow:.3f}m  '
                f'scale={self.scale:.2f}  '
                f'vH={self.approach_speed:.2f}m/s')

    def _scale_cb(self, msg: Float32):  self.scale    = msg.data
    def _dist_cb(self,  msg: Float32):  self.min_dist = msg.data
    def _sred_cb(self,  msg: Float32):  self.s_red    = msg.data
    def _syellow_cb(self, msg: Float32): self.s_yellow = msg.data

    # ── Main update (30 Hz) ───────────────────────────────────────────────────

    def _update(self):
        if self.paused:
            # Keep publishing current position so RViz doesn't lose the marker
            self.skeleton_pub.publish(self._build_skeleton())
            vel = Float32(); vel.data = 0.0
            self.velocity_pub.publish(vel)
            return

        # Retreat at 1.5× approach speed so demo cycles reasonably
        retreat_speed = self.approach_speed * 1.5
        speed = self.approach_speed if self.direction < 0 else retreat_speed

        self.x += self.direction * speed * self.dt

        # Bounce at the red zone boundary
        if self.direction < 0 and self.x <= STOP_X:
            self.x = STOP_X
            self.direction = +1.0
            self.get_logger().info(
                f'RED zone reached — reversing  '
                f'(S_red={self.s_red:.3f}m  vH={self.approach_speed:.2f}m/s)')

        elif self.direction > 0 and self.x >= START_X:
            self.x = START_X
            self.direction = -1.0
            self.get_logger().info(
                f'Back at start ({START_X}m) — next approach cycle  '
                f'speed={self.approach_speed:.2f}m/s')

        self.skeleton_pub.publish(self._build_skeleton())

        vel = Float32()
        vel.data = float(speed)
        self.velocity_pub.publish(vel)

    # ── 15-joint skeleton ────────────────────────────────────────────────────

    def _build_skeleton(self) -> PoseArray:
        msg = PoseArray()
        msg.header = Header()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = 'world'

        offsets = [
            [ 0.00,  0.00,  0.35],   # head
            [ 0.00,  0.00,  0.20],   # neck
            [ 0.00,  0.00,  0.10],   # spine_shoulder
            [ 0.00,  0.00,  0.00],   # spine_mid (reference)
            [ 0.00,  0.00, -0.20],   # spine_base
            [ 0.00,  0.20,  0.15],   # shoulder_left
            [ 0.00, -0.20,  0.15],   # shoulder_right
            [ 0.00,  0.35, -0.05],   # elbow_left
            [ 0.00, -0.35, -0.05],   # elbow_right
            [ 0.00,  0.45, -0.20],   # wrist_left
            [ 0.00, -0.45, -0.20],   # wrist_right
            [ 0.00,  0.10, -0.40],   # hip_left
            [ 0.00, -0.10, -0.40],   # hip_right
            [ 0.00,  0.10, -0.85],   # knee_left
            [ 0.00, -0.10, -0.85],   # knee_right
        ]

        for off in offsets:
            p = Pose()
            p.position = Point(
                x=float(self.x  + off[0]),
                y=float(FIXED_Y + off[1]),
                z=float(TORSO_Z + off[2]))
            p.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
            msg.poses.append(p)

        return msg


def main(args=None):
    rclpy.init(args=args)
    node = AutonomousSkeleton()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
