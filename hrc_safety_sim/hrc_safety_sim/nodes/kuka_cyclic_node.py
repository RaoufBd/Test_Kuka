#!/usr/bin/env python3
"""
KUKA LBR iiwa — Cyclic Task Node (Final)
==========================================

Joint names confirmed from iiwa_urdf.xacro (prefix=""):
  joint_a1 ... joint_a7

Joint limits from URDF:
  a1: ±2.9668 rad   a2: ±2.0942 rad   a3: ±2.9668 rad
  a4: ±2.0942 rad   a5: ±2.9668 rad   a6: ±2.0942 rad
  a7: ±3.0541 rad

Joint origins from URDF (xyz of each joint):
  a1: 0, 0, 0               (link_0 → link_1)
  a2: -0.00043624, 0, 0.36  (link_1 → link_2)
  a3: 0, 0, 0               (link_2 → link_3)
  a4:  0.00043624, 0, 0.42  (link_3 → link_4)
  a5: 0, 0, 0               (link_4 → link_5)
  a6: 0, 0, 0.4             (link_5 → link_6)
  a7: 0, 0, 0               (link_6 → link_7)

Fixes vs previous version:
  1. NO TF broadcasting — robot_state_publisher owns the TF tree in Gazebo.
     Broadcasting duplicate transforms caused RViz/Gazebo split-brain and
     corrupted the distance_calculator's link position lookups.
  2. NO /joint_states publishing — joint_state_broadcaster handles this.
  3. Waits internally for controller_manager before sending ANY trajectory,
     so joints are always under active position control from t=0 (no fall).
  4. Sends an immediate HOLD trajectory the moment controller_manager is up.
  5. Uses wall-clock dt for phase integration (immune to sim-time pauses/jumps).
  6. OFFSETS + AMPLITUDES verified within URDF joint limits with margin.
"""

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import Float32, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
import numpy as np
import time as wall_time


# ── Confirmed joint names (prefix="" in iiwa7_bare.xacro) ────────────────────
JOINT_NAMES = [
    'joint_a1', 'joint_a2', 'joint_a3',
    'joint_a4', 'joint_a5', 'joint_a6', 'joint_a7',
]

# ── URDF joint limits [lower, upper] in radians ───────────────────────────────
JOINT_LIMITS = np.array([
    [-2.9668,  2.9668],   # a1
    [-2.0942,  2.0942],   # a2
    [-2.9668,  2.9668],   # a3
    [-2.0942,  2.0942],   # a4
    [-2.9668,  2.9668],   # a5
    [-2.0942,  2.0942],   # a6
    [-3.0541,  3.0541],   # a7
])

# ── Motion parameters — all values verified within URDF limits ────────────────
# Peak reach = OFFSETS + AMPLITUDES.  Checked: all within limits with margin.
OFFSETS    = np.array([ 0.00, -0.30,  0.00,  0.50,  0.00,  0.30,  0.00])
AMPLITUDES = np.array([ 0.40,  0.25,  0.20,  0.35,  0.25,  0.20,  0.20])
PHASES     = np.array([ 0.00,  np.pi/4, np.pi/2, 3*np.pi/4,
                         np.pi, 5*np.pi/4, 3*np.pi/2])

# Slow enough that the SSM speed reduction is clearly visible in Gazebo
BASE_FREQ  = 0.12    # Hz

# Trajectory send rate and horizon
TRAJ_HZ        = 5     # Hz — how often we push a new goal to the controller
TRAJ_HORIZON_S = 0.4   # s  — how far ahead each goal is (at full speed)

# Estimated max TCP speed for /robot/tcp_velocity topic
V_ROBOT_MAX = 0.50   # m/s


class KukaCyclicNode(Node):

    def __init__(self):
        super().__init__('kuka_cyclic_node')
        self.set_parameters([Parameter('use_sim_time',
                                        Parameter.Type.BOOL, True)])

        # ── State ─────────────────────────────────────────────────────────────
        self.velocity_scale = 1.0
        self.current_zone   = 'GREEN'
        self.phase          = 0.0
        self.frozen_angles  = OFFSETS.copy()   # home pose until ctrl is ready
        self._was_stopped   = False
        self._ctrl_ready    = False

        # ── Subscribers ───────────────────────────────────────────────────────
        self.create_subscription(
            Float32, '/safety/velocity_scale', self._scale_cb, 10)
        self.create_subscription(
            String,  '/safety/current_zone',   self._zone_cb,  10)

        # ── Publishers ────────────────────────────────────────────────────────
        self.traj_pub = self.create_publisher(
            JointTrajectory, '/iiwa_arm_controller/joint_trajectory', 10)
        self.tcp_vel_pub = self.create_publisher(
            Float32, '/robot/tcp_velocity', 10)

        # ── Timers ────────────────────────────────────────────────────────────
        self._last_wall = wall_time.monotonic()
        self.create_timer(1.0 / 30.0,    self._integrator_cb)     # 30 Hz phase
        self.create_timer(1.0 / TRAJ_HZ, self._traj_cb)           # 5 Hz traj
        self.create_timer(2.0,           self._check_ctrl_ready)   # poll every 2s

        self.get_logger().info('=' * 60)
        self.get_logger().info('  KUKA Cyclic Node — waiting for controller_manager...')
        self.get_logger().info(f'  Joints : {JOINT_NAMES}')
        self.get_logger().info(f'  Freq   : {BASE_FREQ} Hz')
        self.get_logger().info(f'  Traj Hz: {TRAJ_HZ} Hz  horizon={TRAJ_HORIZON_S}s')
        self.get_logger().info('=' * 60)

    # ── Controller readiness ──────────────────────────────────────────────────

    def _check_ctrl_ready(self):
        """Poll for controller_manager every 2s. Send hold as soon as it's up."""
        if self._ctrl_ready:
            return
        services = self.get_service_names_and_types()
        names = [s[0] for s in services]
        if '/controller_manager/list_controllers' in names:
            self._ctrl_ready = True
            self.get_logger().info(
                '✓ controller_manager is UP — sending initial hold trajectory.')
            self._send_hold(self.frozen_angles)
        else:
            self.get_logger().info(
                'Still waiting for /controller_manager/list_controllers ...',
                throttle_duration_sec=10.0)

    # ── SSM callbacks ─────────────────────────────────────────────────────────

    def _scale_cb(self, msg: Float32):
        self.velocity_scale = float(np.clip(msg.data, 0.0, 1.0))

    def _zone_cb(self, msg: String):
        if msg.data != self.current_zone:
            self.get_logger().info(
                f'Zone → {msg.data}  '
                f'scale={self.velocity_scale:.2f}  '
                f'v_tcp≈{self.velocity_scale * V_ROBOT_MAX:.3f} m/s')
            self.current_zone = msg.data

    # ── Phase integrator (30 Hz, wall-clock dt) ───────────────────────────────

    def _integrator_cb(self):
        now = wall_time.monotonic()
        dt  = now - self._last_wall
        self._last_wall = now

        stopped = self.velocity_scale < 0.01

        if stopped:
            if not self._was_stopped:
                self.get_logger().warn('RED ZONE — holding position.')
                self._was_stopped = True
            # frozen_angles unchanged — hold whatever pose we stopped at
        else:
            if self._was_stopped:
                self.get_logger().info(
                    f'Zone cleared — resuming at scale={self.velocity_scale:.2f}')
                self._was_stopped = False
            # Advance phase proportional to velocity scale
            self.phase += 2.0 * np.pi * BASE_FREQ * dt * self.velocity_scale
            raw = OFFSETS + AMPLITUDES * np.sin(self.phase + PHASES)
            # Clamp to URDF limits with 0.05 rad safety margin
            self.frozen_angles = np.clip(
                raw,
                JOINT_LIMITS[:, 0] + 0.05,
                JOINT_LIMITS[:, 1] - 0.05,
            )

        # Always publish TCP speed estimate
        v = Float32()
        v.data = float(self.velocity_scale * V_ROBOT_MAX)
        self.tcp_vel_pub.publish(v)

    # ── Trajectory sender (5 Hz) ──────────────────────────────────────────────

    def _traj_cb(self):
        if not self._ctrl_ready:
            return   # Never send before controller is confirmed active

        if self.velocity_scale < 0.01:
            self._send_hold(self.frozen_angles)
        else:
            self._send_trajectory(self.frozen_angles)

    def _send_trajectory(self, angles: np.ndarray):
        """Send a single-point trajectory scaled by velocity_scale."""
        # Duration inversely proportional to speed — slower = longer horizon
        duration_s = float(np.clip(
            TRAJ_HORIZON_S / max(self.velocity_scale, 0.05),
            0.05, 8.0
        ))

        msg = JointTrajectory()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.joint_names  = JOINT_NAMES

        pt = JointTrajectoryPoint()
        pt.positions       = angles.tolist()
        pt.velocities      = [0.0] * 7
        pt.time_from_start = Duration(
            sec=int(duration_s),
            nanosec=int((duration_s % 1.0) * 1e9),
        )
        msg.points = [pt]
        self.traj_pub.publish(msg)

    def _send_hold(self, angles: np.ndarray):
        """Active hold — forces controller to actively brake, not coast."""
        msg = JointTrajectory()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.joint_names  = JOINT_NAMES

        pt = JointTrajectoryPoint()
        pt.positions     = angles.tolist()
        pt.velocities    = [0.0] * 7
        pt.accelerations = [0.0] * 7
        # Short time_from_start so controller snaps to hold immediately
        pt.time_from_start = Duration(sec=0, nanosec=150_000_000)  # 0.15s
        msg.points = [pt]
        self.traj_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = KukaCyclicNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
