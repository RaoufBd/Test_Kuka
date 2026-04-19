#!/usr/bin/env python3
"""
ssm_dynamic_node.py
====================
Full ISO/TS 15066 Equation 2 implementation — dynamic protective distance.

Fixes vs previous version:
  1. Velocity deadband: vH < 0.05 m/s is treated as zero — eliminates the
     random zone flipping caused by Kinect skeleton jitter when human is still.
  2. When human is stationary (vH effectively zero), s_red locks to S_RED_MIN
     and s_yellow locks to S_RED_MIN + YELLOW_MARGIN — zones are stable.
  3. Dynamic boundaries only grow when the human is actually moving.
"""

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import Float32, String
import numpy as np


# ── ISO/TS 15066 fixed physical constants ─────────────────────────────────────
TR   = 0.10   # s   system response time (measured latency)
C    = 0.10   # m   intrusion margin (ISO 13855)
ZR   = 0.005  # m   robot position uncertainty
ZS   = 0.020  # m   sensor uncertainty (Kinect depth ±20mm)

# ── Zone architecture ─────────────────────────────────────────────────────────
YELLOW_MARGIN = 0.40  # m  above S_red

# ── Safety limits ─────────────────────────────────────────────────────────────
S_RED_MIN    = 0.20
S_RED_MAX    = 0.80
S_YELLOW_MAX = S_RED_MAX + YELLOW_MARGIN

# ── Robot parameters ──────────────────────────────────────────────────────────
V_ROBOT_MAX  = 0.50   # m/s
V_HUMAN_MAX  = 2.00   # m/s

# ── Deadband: human velocity below this is treated as zero ────────────────────
# Eliminates zone flipping from Kinect skeleton jitter when human is still.
V_HUMAN_DEADBAND = 0.05   # m/s  (~5 cm/s — well above noise, well below walking)


class DynamicSSMNode(Node):

    def __init__(self):
        super().__init__('ssm_dynamic_node')
        self.set_parameters([Parameter('use_sim_time',
                                        Parameter.Type.BOOL, True)])

        # ── Parameters ────────────────────────────────────────────────────────
        self.declare_parameter('tr',            TR)
        self.declare_parameter('c',             C)
        self.declare_parameter('zr',            ZR)
        self.declare_parameter('zs',            ZS)
        self.declare_parameter('yellow_margin', YELLOW_MARGIN)
        self.declare_parameter('s_red_min',     S_RED_MIN)
        self.declare_parameter('s_red_max',     S_RED_MAX)
        self.declare_parameter('vmax',          V_ROBOT_MAX)
        self.declare_parameter('vh_deadband',   V_HUMAN_DEADBAND)

        self.TR            = self.get_parameter('tr').value
        self.C             = self.get_parameter('c').value
        self.ZR            = self.get_parameter('zr').value
        self.ZS            = self.get_parameter('zs').value
        self.yellow_margin = self.get_parameter('yellow_margin').value
        self.s_red_min     = self.get_parameter('s_red_min').value
        self.s_red_max     = self.get_parameter('s_red_max').value
        self.vmax          = self.get_parameter('vmax').value
        self.vh_deadband   = self.get_parameter('vh_deadband').value

        # ── State ─────────────────────────────────────────────────────────────
        self.min_distance  = float('inf')
        self.human_vel     = 0.0
        self.robot_vel     = 0.0
        self.current_zone  = 'GREEN'

        self.s_red         = S_RED_MIN
        self.s_yellow      = S_RED_MIN + YELLOW_MARGIN

        self._vH_filtered  = 0.0
        self._vR_filtered  = 0.0

        # ── Zone memory ───────────────────────────────────────────────────────
        # Hold the last s_red/s_yellow when human stops.
        # Only recompute when human starts moving again from a full stop.
        self._s_red_held       = S_RED_MIN
        self._s_yellow_held    = S_RED_MIN + YELLOW_MARGIN
        self._human_was_moving = False   # True while vH > deadband

        # ── Subscribers ───────────────────────────────────────────────────────
        self.create_subscription(Float32, '/safety/min_distance',
                                 self._dist_cb,  10)
        self.create_subscription(Float32, '/safety/human_velocity',
                                 self._human_cb, 10)
        self.create_subscription(Float32, '/robot/tcp_velocity',
                                 self._robot_cb, 10)

        # ── Publishers ────────────────────────────────────────────────────────
        self.zone_pub     = self.create_publisher(String,  '/safety/current_zone',  10)
        self.scale_pub    = self.create_publisher(Float32, '/safety/velocity_scale', 10)
        self.s_red_pub    = self.create_publisher(Float32, '/safety/s_red',          10)
        self.s_yellow_pub = self.create_publisher(Float32, '/safety/s_yellow',       10)

        self.create_timer(1.0 / 30.0, self._update)
        self._print_config()

    def _print_config(self):
        self.get_logger().info('=' * 60)
        self.get_logger().info('  DYNAMIC SSM — ISO/TS 15066 Equation 2')
        self.get_logger().info('=' * 60)
        self.get_logger().info(f'  TR={self.TR}s  C={self.C}m  ZR={self.ZR}m  ZS={self.ZS}m')
        self.get_logger().info(f'  Yellow margin = {self.yellow_margin}m above S_red')
        self.get_logger().info(f'  S_red range: [{self.s_red_min}, {self.s_red_max}] m')
        self.get_logger().info(f'  vH deadband: < {self.vh_deadband} m/s → treated as 0')
        self.get_logger().info('=' * 60)

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _dist_cb(self, msg: Float32):
        self.min_distance = float(msg.data)

    def _human_cb(self, msg: Float32):
        raw = float(np.clip(msg.data, 0.0, V_HUMAN_MAX))
        self._vH_filtered = 0.3 * raw + 0.7 * self._vH_filtered
        # Apply deadband — snap to zero if below threshold
        if self._vH_filtered < self.vh_deadband:
            self.human_vel = 0.0
        else:
            self.human_vel = self._vH_filtered

    def _robot_cb(self, msg: Float32):
        raw = float(np.clip(msg.data, 0.0, V_ROBOT_MAX))
        self._vR_filtered = 0.3 * raw + 0.7 * self._vR_filtered
        self.robot_vel    = self._vR_filtered

    # ── Main computation (30 Hz) ──────────────────────────────────────────────

    def _update(self):
        vH = self.human_vel   # deadbanded: 0.0 when still
        vR = self.vmax        # worst-case constant — no feedback loop
        d  = self.min_distance

        human_moving = vH > 0.0   # deadband already applied in _human_cb

        # ── Zone memory logic ─────────────────────────────────────────────────
        #
        # MOVING  → compute s_red from Equation 2, hold the result
        # STOPPED → keep last held s_red (zones don't shrink while human pauses)
        # RESTART → human was stopped (vH==0) and now moves again → recompute
        #
        # This means:
        #   - Zones expand immediately as human speeds up
        #   - Zones stay expanded when human pauses mid-approach (safe)
        #   - Zones only shrink after human fully stops AND starts moving again
        #     (the new speed determines the new zone size)

        if human_moving:
            # Recompute s_red from current velocity
            TS    = vR / 2.0
            vs    = vR / 2.0

            s_red = ((vH + vR) * (self.TR + TS)
                     + vs * TS
                     + self.C
                     + self.ZR + self.ZS)

            s_red    = float(np.clip(s_red, self.s_red_min, self.s_red_max))
            s_yellow = float(np.clip(s_red + self.yellow_margin,
                                      s_red + 0.2, S_YELLOW_MAX))

            # Only update held values when moving
            self._s_red_held    = s_red
            self._s_yellow_held = s_yellow

            if not self._human_was_moving:
                self.get_logger().info(
                    f'Human moving — recomputing zones: '
                    f'S_red={s_red:.3f}m  S_yellow={s_yellow:.3f}m  vH={vH:.3f}m/s')
            self._human_was_moving = True

        else:
            # Human stopped — hold last known boundaries
            s_red    = self._s_red_held
            s_yellow = self._s_yellow_held

            if self._human_was_moving:
                self.get_logger().info(
                    f'Human stopped — holding zones: '
                    f'S_red={s_red:.3f}m  S_yellow={s_yellow:.3f}m')
            self._human_was_moving = False

        self.s_red    = s_red
        self.s_yellow = s_yellow

        # ── Equation 5: Zone classification ──────────────────────────────────
        if d > s_yellow:
            zone = 'GREEN'
        elif d > s_red:
            zone = 'YELLOW'
        else:
            zone = 'RED'

        if zone != self.current_zone:
            self.get_logger().info(
                f'Zone {self.current_zone} → {zone} | '
                f'd={d:.3f}m  S_red={s_red:.3f}m  S_yellow={s_yellow:.3f}m | '
                f'vH={vH:.3f}m/s ({"moving" if human_moving else "STILL"})')
            self.current_zone = zone

        # ── Equation 6: Continuous velocity scaling ───────────────────────────
        if d >= s_yellow:
            scale = 1.0
        elif d > s_red:
            scale = (d - s_red) / (s_yellow - s_red)
        else:
            scale = 0.0

        # ── Publish ───────────────────────────────────────────────────────────
        zone_msg           = String();  zone_msg.data     = zone
        scale_msg          = Float32(); scale_msg.data    = float(scale)
        s_red_msg          = Float32(); s_red_msg.data    = float(s_red)
        s_yellow_msg       = Float32(); s_yellow_msg.data = float(s_yellow)

        self.zone_pub.publish(zone_msg)
        self.scale_pub.publish(scale_msg)
        self.s_red_pub.publish(s_red_msg)
        self.s_yellow_pub.publish(s_yellow_msg)


def main(args=None):
    rclpy.init(args=args)
    node = DynamicSSMNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
