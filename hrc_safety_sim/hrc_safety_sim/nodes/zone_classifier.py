#!/usr/bin/env python3
"""
Zone Classifier Node
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, String

class ZoneClassifier(Node):
    def __init__(self):
        super().__init__('zone_classifier')
        
        # Declare parameters
        self.declare_parameter('zone_yellow_threshold', 1.0)
        self.declare_parameter('zone_red_threshold', 0.45)
        
        # Get parameters
        self.Syellow = self.get_parameter('zone_yellow_threshold').value
        self.Sred = self.get_parameter('zone_red_threshold').value
        
        # Subscribers
        self.distance_sub = self.create_subscription(
            Float32, '/safety/min_distance', self.distance_callback, 10)
        
        # Publishers
        self.zone_pub = self.create_publisher(String, '/safety/current_zone', 10)
        
        # State
        self.current_distance = float('inf')
        self.current_zone = 'GREEN'
        
        # Timer (10 Hz)
        self.timer = self.create_timer(0.1, self.classify_zone)
        
        self.get_logger().info('Zone Classifier ready')
        self.get_logger().info(f'  Yellow threshold: {self.Syellow:.2f} m')
        self.get_logger().info(f'  Red threshold: {self.Sred:.2f} m')
    
    def distance_callback(self, msg):
        self.current_distance = msg.data
    
    def classify_zone(self):
        """
        Zone classification:
        - GREEN:  d > Syellow
        - YELLOW: Sred < d ≤ Syellow
        - RED:    d ≤ Sred
        """
        d = self.current_distance
        
        if d > self.Syellow:
            zone = 'GREEN'
        elif d > self.Sred:
            zone = 'YELLOW'
        else:
            zone = 'RED'
        
        # Publish if changed
        if zone != self.current_zone:
            self.get_logger().info(
                f'Zone: {self.current_zone} → {zone} (d={d:.2f}m)',
                throttle_duration_sec=0.5
            )
            self.current_zone = zone
        
        zone_msg = String()
        zone_msg.data = zone
        self.zone_pub.publish(zone_msg)

def main(args=None):
    rclpy.init(args=args)
    node = ZoneClassifier()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()