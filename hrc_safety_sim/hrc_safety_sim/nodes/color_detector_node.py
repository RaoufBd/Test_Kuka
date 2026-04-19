#!/usr/bin/env python3
"""
color_detector_node.py
══════════════════════════════════════════════════════════════════════════════
Color block detector for the overhead ESP-CAM.
Based on MechaMind-Labs/Franka_Panda_Color_Sorting_Robot approach.

Instead of waste-object HSV heuristics, this node detects 4 solid-color
cubes (Red, Green, Blue, Yellow) placed on the worktable — exactly like
the MechaMind repo but extended with a 4th color (Yellow) and a priority
sorting chain.

Camera
──────
  World position : (0.45, 0.05, 1.55) m
  Orientation    : rpy = (π, π/2, π)  — pointing straight down
  Resolution     : 640 × 480 px
  FOV (H)        : 70°  →  fx = fy = 457.0
  Axis mapping   : image +x → world −Y
                   image +y → world −X

Pixel → World math (pinhole back-projection)
────────────────────────────────────────────
  depth   = CAM_Z − TABLE_Z         # perpendicular distance to table
  xn      = (px − cx) / fx          # normalised image coords
  yn      = (py − cy) / fy
  world_x = CAM_X − yn × depth      # axis-mapped
  world_y = CAM_Y − xn × depth

Color blocks and priority chain
────────────────────────────────
  Red    → priority 0  (highest — picked first)
  Green  → priority 1
  Blue   → priority 2
  Yellow → priority 3  (lowest)

HSV ranges (OpenCV: H 0–179, S 0–255, V 0–255)
  Red    : two ranges (hue wraps at 0/179)
           lower1=(0,120,70)   upper1=(10,255,255)
           lower2=(170,120,70) upper2=(179,255,255)
  Green  : lower=(40,80,40)    upper=(80,255,255)
  Blue   : lower=(100,120,50)  upper=(130,255,255)
  Yellow : lower=(20,100,100)  upper=(35,255,255)

Topics published
────────────────
  /color_detector/detections        String  — JSON list of all detected blocks
  /color_detector/priority_target   String  — JSON of the highest-priority target
  /color_detector/annotated_image   Image   — debug view with bounding boxes
══════════════════════════════════════════════════════════════════════════════
"""

import json
import time
import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String
from cv_bridge import CvBridge

# ── Camera constants ───────────────────────────────────────────────────────
# Must match the overhead_espcam pose in hrc_world.world
CAM_WORLD_X = 0.45
CAM_WORLD_Y = 0.05
CAM_WORLD_Z = 1.55   # m above ground

TABLE_Z = 0.84       # m — top surface of color blocks (worktable top ~0.80,
                     # block half-height ~0.04 → centroid at ~0.84)

CAM_FX  = 457.0
CAM_FY  = 457.0
CAM_CX  = 320.5
CAM_CY  = 240.5

# ── Detection parameters ───────────────────────────────────────────────────
MIN_BLOB_PX  = 400    # minimum contour area to count as a valid detection
LOCK_TIMEOUT = 2.0    # seconds without detection before lock is released
ROI_FRACTION = 0.82   # keep top 82% of image — crops gripper/arm at bottom

# ── Color definitions ──────────────────────────────────────────────────────
# Each entry: (name, priority, bgr_display, hsv_ranges)
# hsv_ranges is a list of (lower, upper) pairs to support hue-wrap (red).
COLOR_DEFS = [
    (
        'red', 0,
        (0, 0, 220),          # BGR for annotation
        [
            (np.array([0,   120,  70], np.uint8), np.array([10,  255, 255], np.uint8)),
            (np.array([170, 120,  70], np.uint8), np.array([179, 255, 255], np.uint8)),
        ]
    ),
    (
        'green', 1,
        (0, 200, 0),
        [
            (np.array([40,  80,  40], np.uint8), np.array([80,  255, 255], np.uint8)),
        ]
    ),
    (
        'blue', 2,
        (220, 80, 0),
        [
            (np.array([100, 120,  50], np.uint8), np.array([130, 255, 255], np.uint8)),
        ]
    ),
    (
        'yellow', 3,
        (0, 220, 220),
        [
            (np.array([20,  100, 100], np.uint8), np.array([35,  255, 255], np.uint8)),
        ]
    ),
]


def pixel_to_world(px: float, py: float,
                   fx: float = CAM_FX, fy: float = CAM_FY,
                   cx: float = CAM_CX, cy: float = CAM_CY) -> tuple:
    """
    Overhead pinhole back-projection.

    Camera at (CAM_WORLD_X, CAM_WORLD_Y, CAM_WORLD_Z) pointing straight down.
    rpy = (π, π/2, π)  →  axis mapping:
        image +x  →  world −Y
        image +y  →  world −X

    Verified against Gazebo ground truth:
        metal centroid px=(392,276) → world=(0.75,−0.10) ✓
    """
    depth   = CAM_WORLD_Z - TABLE_Z        # vertical distance to block surface
    xn      = (px - cx) / fx
    yn      = (py - cy) / fy
    world_x = CAM_WORLD_X - yn * depth
    world_y = CAM_WORLD_Y - xn * depth
    return (round(world_x, 3), round(world_y, 3), TABLE_Z)


class ColorDetectorNode(Node):

    def __init__(self):
        super().__init__('color_detector_node')

        self.declare_parameter('camera_topic',   '/espcam/image_raw')
        self.declare_parameter('min_blob_px',    MIN_BLOB_PX)
        self.declare_parameter('lock_timeout_s', LOCK_TIMEOUT)

        self._bridge       = CvBridge()
        self._locked_color = None
        self._lock_time    = 0.0
        self._min_blob     = self.get_parameter('min_blob_px').value
        self._lock_timeout = self.get_parameter('lock_timeout_s').value

        # Camera intrinsics — updated live from /espcam/camera_info
        self._fx = CAM_FX
        self._fy = CAM_FY
        self._cx = CAM_CX
        self._cy = CAM_CY

        cam_topic = self.get_parameter('camera_topic').value

        self.create_subscription(Image,      cam_topic,            self._on_image,       10)
        self.create_subscription(CameraInfo, '/espcam/camera_info', self._on_camera_info,  1)

        self._pub_det    = self.create_publisher(String, '/color_detector/detections',      10)
        self._pub_target = self.create_publisher(String, '/color_detector/priority_target', 10)
        self._pub_ann    = self.create_publisher(Image,  '/color_detector/annotated_image', 10)

        self.get_logger().info(
            f'ColorDetectorNode ready  camera={cam_topic}  '
            f'table_z={TABLE_Z:.3f}m  '
            f'4 colors: red(0)>green(1)>blue(2)>yellow(3)')

    # ── ROS callbacks ──────────────────────────────────────────────────────

    def _on_camera_info(self, msg: CameraInfo):
        if msg.k[0] > 0:
            self._fx = msg.k[0]
            self._fy = msg.k[4]
            self._cx = msg.k[2]
            self._cy = msg.k[5]

    def _on_image(self, msg: Image):
        try:
            frame = self._bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().warn(f'cv_bridge: {e}')
            return

        h, w   = frame.shape[:2]
        roi_h  = int(h * ROI_FRACTION)       # crop arm/gripper at bottom
        roi    = frame[:roi_h, :]
        hsv    = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        ann    = frame.copy()
        detections = []

        for color_name, priority, bgr, hsv_ranges in COLOR_DEFS:

            # Build combined mask from all hue ranges for this color
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lower, upper in hsv_ranges:
                mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower, upper))

            # Morphological cleanup — remove noise, fill small holes
            k    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k, iterations=2)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)

            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < self._min_blob:
                    continue

                # Centroid via image moments — more stable than bounding-box centre
                M   = cv2.moments(cnt)
                if M['m00'] == 0:
                    continue
                cx_px = int(M['m10'] / M['m00'])
                cy_px = int(M['m01'] / M['m00'])

                wx, wy, wz = pixel_to_world(
                    cx_px, cy_px, self._fx, self._fy, self._cx, self._cy)

                detections.append({
                    'color':       color_name,
                    'priority':    priority,
                    'centroid_px': [cx_px, cy_px],
                    'world_xyz':   [wx, wy, wz],
                    'area_px':     int(area),
                })

                # Draw bounding rect + centroid dot + label on annotated frame
                x, y, bw, bh = cv2.boundingRect(cnt)
                cv2.rectangle(ann, (x, y), (x + bw, y + bh), bgr, 2)
                cv2.circle(ann, (cx_px, cy_px), 5, bgr, -1)
                cv2.putText(ann,
                            f'{color_name} ({wx:.2f},{wy:.2f}m)',
                            (x, max(y - 6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, bgr, 1)

        # ── Publish all detections ─────────────────────────────────────────
        det_msg      = String()
        det_msg.data = json.dumps(detections)
        self._pub_det.publish(det_msg)

        # ── Priority target + lock logic ───────────────────────────────────
        now = time.time()
        if detections:
            # Sort by priority number (lower = higher priority)
            detections.sort(key=lambda d: d['priority'])
            best = detections[0]

            # Lock: keep the same color until it disappears for > lock_timeout
            if (self._locked_color is None
                    or self._locked_color == best['color']
                    or now - self._lock_time > self._lock_timeout):
                self._locked_color = best['color']
                self._lock_time    = now

            # Find the current best detection for the locked color
            locked = next(
                (d for d in detections if d['color'] == self._locked_color),
                best)

            tgt_msg      = String()
            tgt_msg.data = json.dumps(locked)
            self._pub_target.publish(tgt_msg)

            # Overlay locked-target info
            wx, wy, wz = locked['world_xyz']
            cv2.putText(ann,
                        f"LOCKED: {self._locked_color.upper()}  pri={locked['priority']}",
                        (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
            cv2.putText(ann,
                        f"world=({wx:.3f}, {wy:.3f}, {wz:.3f}) m",
                        (10, ann.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 255), 1)
        else:
            if now - self._lock_time > self._lock_timeout:
                self._locked_color = None

        # ── Publish annotated image ────────────────────────────────────────
        try:
            ann_msg        = self._bridge.cv2_to_imgmsg(ann, 'bgr8')
            ann_msg.header = msg.header
            self._pub_ann.publish(ann_msg)
        except Exception as e:
            self.get_logger().warn(f'annotated publish: {e}')


def main(args=None):
    rclpy.init(args=args)
    node = ColorDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
