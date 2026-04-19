#!/usr/bin/env python3
"""
detection_viewer_node.py
Opens a live OpenCV window showing the ESP-CAM annotated feed
plus the current priority target info bar.

Subscribes:
  /color_detector/annotated_image   Image
  /color_detector/priority_target   String  JSON
"""

import json

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String


class DetectionViewerNode(Node):

    def __init__(self):
        super().__init__("detection_viewer_node")
        self._frame  = None
        self._status = "Waiting for camera..."

        self.create_subscription(Image,  "/color_detector/annotated_image", self._img_cb,    5)
        self.create_subscription(String, "/color_detector/priority_target",  self._target_cb, 10)
        # 15 Hz display timer
        self.create_timer(1.0 / 15.0, self._tick)
        self.get_logger().info("detection_viewer_node started")

    def _img_cb(self, msg):
        raw = np.frombuffer(msg.data, dtype=np.uint8)
        enc = msg.encoding.lower()
        if enc == "bgr8":
            self._frame = raw.reshape((msg.height, msg.width, 3)).copy()
        elif enc == "rgb8":
            self._frame = raw.reshape((msg.height, msg.width, 3))[:, :, ::-1].copy()

    def _target_cb(self, msg):
        try:
            data = json.loads(msg.data)
            if data is None:
                self._status = "No target detected"
            elif data.get("locked_but_missing"):
                self._status = f"HOLDING: {data['class']} (not visible)"
            else:
                cls = data.get("class", "?")
                pri = data.get("priority", "?")
                xyz = data.get("world_xyz", [0, 0, 0])
                self._status = (
                    f"TARGET: {cls.upper()}  "
                    f"pri={pri}  "
                    f"world=({xyz[0]:.2f}, {xyz[1]:.2f}, {xyz[2]:.2f}) m"
                )
        except Exception:
            self._status = msg.data[:80]

    def _tick(self):
        if self._frame is None:
            return
        frame = self._frame.copy()
        h, w = frame.shape[:2]
        # Status bar at bottom
        cv2.rectangle(frame, (0, h - 28), (w, h), (25, 25, 25), -1)
        cv2.putText(frame, self._status, (6, h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.47, (180, 220, 180), 1, cv2.LINE_AA)
        cv2.imshow("ESP-CAM  |  q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            rclpy.shutdown()

    def destroy_node(self):
        cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = DetectionViewerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
