#!/usr/bin/env python3
"""
zone_visualizer.py
==================
Publishes safety zone cylinders and zone status text to RViz.

Fixes vs previous version:
  1. Uses MarkerArray (single publish per cycle) — eliminates the mixed-type
     conflict on /zone_markers that prevented RViz from subscribing.
  2. Subscribes to /safety/s_red and /safety/s_yellow from ssm_dynamic_node
     so the cylinders grow/shrink in real time with human+robot velocity.
  3. Separate topic /zone_markers_array to avoid any leftover subscribers
     on the old /zone_markers topic.

RViz: Add → MarkerArray → topic: /zone_markers
"""

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter

from std_msgs.msg import String, Float32
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA


class ZoneVisualizer(Node):

    def __init__(self):
        super().__init__('zone_visualizer')
        self.set_parameters([Parameter('use_sim_time',
                                        Parameter.Type.BOOL, True)])

        # Static fallback thresholds (used until dynamic values arrive)
        self.declare_parameter('zone_yellow_threshold', 1.0)
        self.declare_parameter('zone_red_threshold',    0.45)

        self.s_red    = self.get_parameter('zone_red_threshold').value
        self.s_yellow = self.get_parameter('zone_yellow_threshold').value
        self.current_zone = 'GREEN'

        # ── Subscribers ───────────────────────────────────────────────────
        self.create_subscription(
            String,  '/safety/current_zone', self._zone_cb,     10)

        # Dynamic boundaries from ssm_dynamic_node
        self.create_subscription(
            Float32, '/safety/s_red',        self._s_red_cb,    10)
        self.create_subscription(
            Float32, '/safety/s_yellow',     self._s_yellow_cb, 10)

        # ── Publisher — MarkerArray on a clean topic ───────────────────────
        self.marker_pub = self.create_publisher(
            MarkerArray, '/zone_markers', 10)

        # 5 Hz is plenty for visualisation
        self.create_timer(0.2, self._publish)

        self.get_logger().info('Zone Visualizer ready (MarkerArray + dynamic boundaries)')

    # ── Callbacks ─────────────────────────────────────────────────────────

    def _zone_cb(self, msg: String):
        self.current_zone = msg.data

    def _s_red_cb(self, msg: Float32):
        self.s_red = float(msg.data)

    def _s_yellow_cb(self, msg: Float32):
        self.s_yellow = float(msg.data)

    # ── Publish ───────────────────────────────────────────────────────────

    def _publish(self):
        now   = self.get_clock().now().to_msg()
        array = MarkerArray()

        # ── 1. RED zone cylinder ──────────────────────────────────────────
        m = Marker()
        m.header.frame_id = 'world'
        m.header.stamp    = now
        m.ns              = 'safety_zones'
        m.id              = 0
        m.type            = Marker.CYLINDER
        m.action          = Marker.ADD
        m.pose.position.x = 0.0
        m.pose.position.y = 0.0
        m.pose.position.z = 0.01        # centred at z=1 (covers floor→2m)
        m.pose.orientation.w = 1.0
        m.scale.x = self.s_red * 2    # diameter
        m.scale.y = self.s_red * 2
        m.scale.z = 0.02               # height
        m.color   = ColorRGBA(r=1.0, g=0.0, b=0.0, a=0.25)
        array.markers.append(m)

        # ── 2. YELLOW zone cylinder ───────────────────────────────────────
        m = Marker()
        m.header.frame_id = 'world'
        m.header.stamp    = now
        m.ns              = 'safety_zones'
        m.id              = 1
        m.type            = Marker.CYLINDER
        m.action          = Marker.ADD
        m.pose.position.x = 0.0
        m.pose.position.y = 0.0
        m.pose.position.z = 0.01 
        m.pose.orientation.w = 1.0
        m.scale.x = self.s_yellow * 2
        m.scale.y = self.s_yellow * 2
        m.scale.z = 0.02
        m.color   = ColorRGBA(r=1.0, g=1.0, b=0.0, a=0.15)
        array.markers.append(m)

        # ── 3. Zone status text ───────────────────────────────────────────
        m = Marker()
        m.header.frame_id = 'world'
        m.header.stamp    = now
        m.ns              = 'zone_status'
        m.id              = 2
        m.type            = Marker.TEXT_VIEW_FACING
        m.action          = Marker.ADD
        m.pose.position.x = 0.0
        m.pose.position.y = 0.0
        m.pose.position.z = 2.5
        m.pose.orientation.w = 1.0
        m.scale.z = 0.3
        m.text    = (f'ZONE: {self.current_zone}\n'
                     f'S_red={self.s_red:.2f}m  '
                     f'S_yellow={self.s_yellow:.2f}m')

        if self.current_zone == 'RED':
            m.color = ColorRGBA(r=1.0, g=0.0, b=0.0, a=1.0)
        elif self.current_zone == 'YELLOW':
            m.color = ColorRGBA(r=1.0, g=1.0, b=0.0, a=1.0)
        else:
            m.color = ColorRGBA(r=0.0, g=1.0, b=0.0, a=1.0)
        array.markers.append(m)

        self.marker_pub.publish(array)


def main(args=None):
    rclpy.init(args=args)
    node = ZoneVisualizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
