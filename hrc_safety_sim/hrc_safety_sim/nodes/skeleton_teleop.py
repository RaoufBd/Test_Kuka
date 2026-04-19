#!/usr/bin/env python3
"""
skeleton_teleop.py
==================
Controls the autonomous skeleton in real time from any terminal.

Keys:
  SPACE  — pause / resume
  Z      — increase approach speed by 0.1 m/s
  S      — decrease approach speed by 0.1 m/s  (min 0.05 m/s)
  R      — reset speed to default (0.08 m/s)
  Ctrl+C — quit

Publishes:
  /skeleton/paused   std_msgs/Bool     pause flag
  /skeleton/speed    std_msgs/Float32  approach speed in m/s
"""

import sys
import termios
import tty
import threading
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Float32

DEFAULT_SPEED = 0.08   # m/s — matches interactive_skeleton.py default
SPEED_STEP    = 0.10   # m/s per keypress
SPEED_MIN     = 0.05   # m/s
SPEED_MAX     = 2.00   # m/s


class SkeletonTeleop(Node):

    def __init__(self):
        super().__init__('skeleton_teleop')

        self.paused = False
        self.speed  = DEFAULT_SPEED

        self.pause_pub = self.create_publisher(Bool,    '/skeleton/paused', 10)
        self.speed_pub = self.create_publisher(Float32, '/skeleton/speed',  10)

        # Publish initial state immediately
        self._publish_all()

    def _publish_all(self):
        p      = Bool();    p.data = self.paused;  self.pause_pub.publish(p)
        s      = Float32(); s.data = self.speed;   self.speed_pub.publish(s)

    def toggle_pause(self):
        self.paused = not self.paused
        self._publish_all()
        state = 'PAUSED  ■' if self.paused else 'RUNNING ▶'
        print(f'\r  {state}   speed={self.speed:.2f} m/s          ', flush=True)

    def increase_speed(self):
        self.speed = min(self.speed + SPEED_STEP, SPEED_MAX)
        self._publish_all()
        print(f'\r  speed ▲ {self.speed:.2f} m/s   {"PAUSED" if self.paused else "running"}     ',
              flush=True)

    def decrease_speed(self):
        self.speed = max(self.speed - SPEED_STEP, SPEED_MIN)
        self._publish_all()
        print(f'\r  speed ▼ {self.speed:.2f} m/s   {"PAUSED" if self.paused else "running"}     ',
              flush=True)

    def reset_speed(self):
        self.speed = DEFAULT_SPEED
        self._publish_all()
        print(f'\r  speed RESET → {self.speed:.2f} m/s              ', flush=True)

    def run(self):
        fd  = sys.stdin.fileno()
        old = termios.tcgetattr(fd)

        print('\n' + '=' * 50)
        print('  SKELETON TELEOP')
        print('=' * 50)
        print('  SPACE  →  pause / resume')
        print('  Z      →  speed +0.1 m/s')
        print('  S      →  speed -0.1 m/s')
        print('  R      →  reset speed to default')
        print('  Ctrl+C →  quit')
        print('=' * 50)
        print(f'  RUNNING ▶  speed={self.speed:.2f} m/s', flush=True)

        try:
            tty.setraw(fd)
            while rclpy.ok():
                ch = sys.stdin.read(1)
                if ch == ' ':
                    self.toggle_pause()
                elif ch in ('z', 'Z'):
                    self.increase_speed()
                elif ch in ('s', 'S'):
                    self.decrease_speed()
                elif ch in ('r', 'R'):
                    self.reset_speed()
                elif ch in ('\x03', '\x04'):   # Ctrl+C / Ctrl+D
                    break
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
            print('\nTeleop shut down.')


def main(args=None):
    rclpy.init(args=args)
    node = SkeletonTeleop()

    spin_thread = threading.Thread(
        target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
