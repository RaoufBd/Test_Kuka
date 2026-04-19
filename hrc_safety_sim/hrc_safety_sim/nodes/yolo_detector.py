#!/usr/bin/env python3
"""
YOLO Detector Node — FIXED
===========================
Fixes:
  1. Forces device='cpu' to avoid OpenCV/ONNX engine conflict
  2. Runs inference in a background thread (non-blocking)
  3. Uses threading.Lock for safe frame sharing
"""

import threading
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image
from std_msgs.msg import String
import cv2
import json
import numpy as np

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

PRIORITY_CHAIN = ['plastic', 'metal', 'glass', 'paper']

BIN_POSITIONS = {
    'plastic': [0.5, -0.75,  0.93],
    'metal':   [0.5, -1.0,   0.93],
    'glass':   [0.5, -1.25,  0.93],
    'paper':   [0.5, -1.5,   0.93],
}

CONFIDENCE_THRESHOLDS = {
    'plastic': 0.40,
    'metal':   0.50,
    'glass':   0.55,
    'paper':   0.60,
}

CLASS_COLOURS = {
    'plastic': (0,   210, 255),
    'metal':   (180, 180, 180),
    'glass':   (255, 180,  30),
    'paper':   (255, 255, 255),
}

TABLE_Z = 0.80


def ros_image_to_cv2(msg):
    channels = {'rgb8': 3, 'bgr8': 3, 'mono8': 1}.get(msg.encoding, 3)
    img = np.frombuffer(msg.data, dtype=np.uint8).reshape(
        msg.height, msg.width, channels)
    if msg.encoding == 'rgb8':
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img.copy()


def cv2_to_ros_image(frame, header):
    msg          = Image()
    msg.header   = header
    msg.height   = frame.shape[0]
    msg.width    = frame.shape[1]
    msg.encoding = 'bgr8'
    msg.step     = frame.shape[1] * 3
    msg.data     = frame.tobytes()
    return msg


class YoloDetectorNode(Node):

    def __init__(self):
        super().__init__('yolo_detector')
        self.set_parameters([Parameter('use_sim_time',
                                        Parameter.Type.BOOL, True)])

        self.declare_parameter('model_path',
            '/home/raouf/ros2_ws_simulation/src/hrc_safety_sim/models/best_4classes.pt')
        self.declare_parameter('camera_topic', '/kinect/image_raw')

        model_path   = self.get_parameter('model_path').value
        camera_topic = self.get_parameter('camera_topic').value

        self.det_pub    = self.create_publisher(String, '/yolo/detections',      10)
        self.target_pub = self.create_publisher(String, '/yolo/priority_target', 10)
        self.img_pub    = self.create_publisher(Image,  '/yolo/annotated_image', 10)

        # ── Load model on CPU to avoid engine conflict ────────────────────────
        self.model       = None
        self.class_names = []

        if not YOLO_AVAILABLE:
            self.get_logger().error('ultralytics not installed!')
            return

        try:
            self.model       = YOLO(model_path)
            self.class_names = [n.lower() for n in self.model.names.values()]

            # Warm-up run on CPU — forces model to compile for CPU backend
            # This prevents the "no engine" error on first real inference
            self.get_logger().info('Warming up model on CPU...')
            dummy = np.zeros((480, 640, 3), dtype=np.uint8)
            self.model(dummy, device='cpu', verbose=False)
            self.get_logger().info('Warm-up done.')

            self.get_logger().info('=' * 55)
            self.get_logger().info('  YOLO Detector — CPU mode')
            self.get_logger().info(f'  Model   : {model_path}')
            self.get_logger().info(f'  Classes : {self.class_names}')
            self.get_logger().info(f'  Camera  : {camera_topic}')
            self.get_logger().info(f'  Priority: {PRIORITY_CHAIN}')
            self.get_logger().info('=' * 55)

        except Exception as e:
            self.get_logger().error(f'Failed to load model: {e}')
            return

        # ── Thread-safe frame queue ───────────────────────────────────────────
        self._pending_frame  = None
        self._pending_header = None
        self._frame_lock     = threading.Lock()
        self._processing     = False

        # Subscribe to camera
        self.create_subscription(Image, camera_topic, self._image_cb, 10)

        # Inference runs in a background thread — never blocks ROS callbacks
        self._inference_thread = threading.Thread(
            target=self._inference_loop, daemon=True)
        self._inference_thread.start()

        self.frame_count = 0
        self.last_target = None
        self.no_detect_frames = 0

    # ── Camera callback — just stores latest frame, never does inference ──────

    def _image_cb(self, msg: Image):
        if self.model is None:
            return
        try:
            frame = ros_image_to_cv2(msg)
        except Exception as e:
            self.get_logger().warn(f'Image conversion failed: {e}')
            return
        with self._frame_lock:
            self._pending_frame  = frame
            self._pending_header = msg.header

    # ── Inference loop — runs in background thread at ~5 Hz ──────────────────

    def _inference_loop(self):
        import time
        while rclpy.ok():
            frame  = None
            header = None
            with self._frame_lock:
                if self._pending_frame is not None:
                    frame                = self._pending_frame
                    header               = self._pending_header
                    self._pending_frame  = None
                    self._pending_header = None

            if frame is None:
                time.sleep(0.05)   # no new frame, wait 50ms
                continue

            self._run_inference(frame, header)
            time.sleep(0.05)   # cap at ~10 Hz to not overload CPU

    # ── Actual YOLO inference ─────────────────────────────────────────────────

    def _run_inference(self, frame, header):
        self.frame_count += 1

        try:
            # Force CPU device on every call
            results = self.model(frame, device='cpu', verbose=False)[0]
        except Exception as e:
            self.get_logger().warn(f'Inference failed: {e}', throttle_duration_sec=5.0)
            return

        detections = []
        annotated  = frame.copy()

        for box in results.boxes:
            cls_id     = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = self.model.names[cls_id].lower()
            threshold  = CONFIDENCE_THRESHOLDS.get(class_name, 0.50)

            if confidence < threshold:
                continue

            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            det = {
                'class':       class_name,
                'confidence':  round(confidence, 3),
                'bbox':        [x1, y1, x2, y2],
                'centroid_px': [cx, cy],
                'world_z':     TABLE_Z,
                'priority':    self._priority_index(class_name),
            }
            detections.append(det)

            colour = CLASS_COLOURS.get(class_name, (0, 255, 0))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), colour, 2)
            cv2.putText(annotated,
                        f'{class_name} {confidence:.2f}',
                        (x1, max(y1 - 8, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)

        # Priority locking
        priority_target = None
        if detections:
            self.no_detect_frames = 0
            detections.sort(key=lambda d: d['priority'])
            priority_target  = detections[0]
            self.last_target = priority_target

            x1, y1, x2, y2 = priority_target['bbox']
            colour = CLASS_COLOURS.get(priority_target['class'], (0,255,0))
            cv2.rectangle(annotated, (x1,y1), (x2,y2), colour, 4)
            cv2.putText(annotated,
                        f"TARGET: {priority_target['class'].upper()}",
                        (x1, y2 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, colour, 2)
            bin_pos = BIN_POSITIONS.get(priority_target['class'], [0,0,0])
            cv2.putText(annotated,
                        f"bin y={bin_pos[1]:.2f}m",
                        (x1, y2 + 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1)
        else:
            self.no_detect_frames += 1
            if self.no_detect_frames > 30:
                self.last_target = None

        # HUD
        detected_classes = {d['class'] for d in detections}
        for i, cls in enumerate(PRIORITY_CHAIN):
            colour = CLASS_COLOURS.get(cls, (200,200,200))
            if priority_target and priority_target['class'] == cls:
                status = '>> LOCKED'
            elif cls in detected_classes:
                status = 'detected'
            else:
                status = 'absent'
                colour = (70, 70, 70)
            cv2.putText(annotated,
                        f'{i+1}. {cls.upper():8s} {status}',
                        (8, 20 + i*22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, colour, 1)

        # Publish
        det_msg      = String()
        det_msg.data = json.dumps(detections)
        self.det_pub.publish(det_msg)

        target_msg = String()
        if self.last_target:
            out              = dict(self.last_target)
            out['bin_position'] = BIN_POSITIONS.get(
                self.last_target['class'], [0,0,0])
            target_msg.data  = json.dumps(out)
        else:
            target_msg.data  = json.dumps({'class': None})
        self.target_pub.publish(target_msg)

        try:
            self.img_pub.publish(cv2_to_ros_image(annotated, header))
        except Exception as e:
            self.get_logger().warn(f'Publish failed: {e}', throttle_duration_sec=5.0)

        if self.frame_count % 20 == 0:
            tgt = self.last_target['class'] if self.last_target else 'None'
            self.get_logger().info(
                f'Frame {self.frame_count} | target={tgt} | '
                f'dets={len(detections)}')

    def _priority_index(self, class_name):
        try:
            return PRIORITY_CHAIN.index(class_name.lower())
        except ValueError:
            return 999


def main(args=None):
    rclpy.init(args=args)
    node = YoloDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
