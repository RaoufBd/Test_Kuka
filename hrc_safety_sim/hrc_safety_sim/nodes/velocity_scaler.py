#!/usr/bin/env python3
"""
Velocity Scaler Node
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, String

class VelocityScaler(Node):
    def __init__(self):
        super().__init__('velocity_scaler')
        
        # Declare parameters
        self.declare_parameter('zone_yellow_threshold', 1.0)
        self.declare_parameter('zone_red_threshold', 0.45)
        self.declare_parameter('robot_velocity_max', 1.3)
        
        # Get parameters
        self.Syellow = self.get_parameter('zone_yellow_threshold').value
        self.Sred = self.get_parameter('zone_red_threshold').value
        self.vmax = self.get_parameter('robot_velocity_max').value
        
        # Subscribers
        self.distance_sub = self.create_subscription(
            Float32, '/safety/min_distance', self.distance_callback, 10)
        
        # Publishers
        self.scale_pub = self.create_publisher(
            Float32, '/safety/velocity_scale', 10)
        
        # State
        self.current_distance = float('inf')
        
        # Timer (30 Hz for smooth control)
        self.timer = self.create_timer(0.033, self.compute_scale)
        
        self.get_logger().info('Velocity Scaler ready')
    
    def distance_callback(self, msg):
        self.current_distance = msg.data
    
    def compute_scale(self):
        """
        Velocity scaling (Equation 6):
        - GREEN:  scale = 1.0
        - YELLOW: scale = (d - Sred) / (Syellow - Sred)
        - RED:    scale = 0.0
        """
        d = self.current_distance
        
        if d >= self.Syellow:
            scale = 1.0
        elif d > self.Sred:
            scale = (d - self.Sred) / (self.Syellow - self.Sred)
        else:
            scale = 0.0
        
        scale_msg = Float32()
        scale_msg.data = float(scale)
        self.scale_pub.publish(scale_msg)

def main(args=None):
    rclpy.init(args=args)
    node = VelocityScaler()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()