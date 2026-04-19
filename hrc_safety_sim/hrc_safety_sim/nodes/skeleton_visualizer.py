#!/usr/bin/env python3
"""
Skeleton Visualizer Node
Publishes visual markers for RViz and Gazebo
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseArray
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA

class SkeletonVisualizer(Node):
    def __init__(self):
        super().__init__('skeleton_visualizer')
        
        # Subscribe to skeleton
        self.skeleton_sub = self.create_subscription(
            PoseArray, '/kinect/skeleton', self.skeleton_callback, 10)
        
        # Publish markers
        self.marker_pub = self.create_publisher(
            MarkerArray, '/skeleton_markers', 10)
        
        # Joint names (Kinect v2 format)
        self.joint_names = [
            'head', 'neck', 'spine_shoulder', 'spine_mid', 'spine_base',
            'shoulder_left', 'shoulder_right', 'elbow_left', 'elbow_right',
            'wrist_left', 'wrist_right', 'hip_left', 'hip_right',
            'knee_left', 'knee_right'
        ]
        
        # Skeleton connections (bones)
        self.skeleton_bones = [
            # Head to torso
            (0, 1), (1, 2), (2, 3), (3, 4),  # Head → neck → shoulders → mid → base
            # Left arm
            (2, 5), (5, 7), (7, 9),  # Shoulder → elbow → wrist
            # Right arm
            (2, 6), (6, 8), (8, 10),
            # Left leg
            (4, 11), (11, 13),  # Hip → knee
            # Right leg
            (4, 12), (12, 14),
        ]
        
        self.get_logger().info('Skeleton Visualizer ready')
    
    def skeleton_callback(self, msg):
        """Create and publish markers"""
        markers = MarkerArray()
        
        # Delete old markers
        delete_marker = Marker()
        delete_marker.action = Marker.DELETEALL
        markers.markers.append(delete_marker)
        
        # Create sphere markers for each joint
        for i, (joint_name, pose) in enumerate(zip(self.joint_names, msg.poses)):
            marker = Marker()
            marker.header.frame_id = 'world'
            marker.header.stamp = self.get_clock().now().to_msg()
            marker.ns = 'skeleton_joints'
            marker.id = i
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            
            marker.pose = pose
            
            # Joint size
            marker.scale.x = 0.08
            marker.scale.y = 0.08
            marker.scale.z = 0.08
            
            # Color (blue for human)
            marker.color = ColorRGBA(r=0.0, g=0.5, b=1.0, a=1.0)
            
            markers.markers.append(marker)
        
        # Create line markers for bones
        for bone_id, (start_idx, end_idx) in enumerate(self.skeleton_bones):
            marker = Marker()
            marker.header.frame_id = 'world'
            marker.header.stamp = self.get_clock().now().to_msg()
            marker.ns = 'skeleton_bones'
            marker.id = bone_id
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            
            # Line width
            marker.scale.x = 0.03
            
            # Color (lighter blue)
            marker.color = ColorRGBA(r=0.3, g=0.7, b=1.0, a=0.8)
            
            # Add start and end points
            marker.points.append(msg.poses[start_idx].position)
            marker.points.append(msg.poses[end_idx].position)
            
            markers.markers.append(marker)
        
        # Publish all markers
        self.marker_pub.publish(markers)

def main(args=None):
    rclpy.init(args=args)
    node = SkeletonVisualizer()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()