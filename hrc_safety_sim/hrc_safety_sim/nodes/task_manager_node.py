#!/usr/bin/env python3
"""
task_manager_node.py
════════════════════════════════════════════════════════════════════════════════
HRC Color Sorting — MoveIt2 Pick & Place Task Manager
KUKA LBR iiwa 7 R800 | ROS 2 Humble | Gazebo Classic

Inspired by MechaMind-Labs/Franka_Panda_Color_Sorting_Robot (pymoveit2 style).
Adapted for the iiwa7 with SSM speed-and-separation monitoring integration.

Motion architecture
────────────────────
  All Cartesian motion goes through:
    IK  →  motion planning  →  trajectory execution
  using MoveIt2 services/actions exactly as in the MechaMind pymoveit2
  pick_and_place.py, adapted for iiwa7's raw service interface.

  Joint-space moves (home / scan pose) are published directly to the
  arm controller via JointTrajectory with zero header stamp.

SSM integration
────────────────
  /safety/current_zone    →  RED stops all motion (zone_event cleared)
  /safety/velocity_scale  →  scales vel_scale / acc_scale at every IK call
                             GREEN=1.0, YELLOW=proportional, RED=0.0
  When RED zone triggers mid-execution the trajectory is cancelled and
  replanned from current pose once the zone clears.

Color blocks and priority
──────────────────────────
  red(0) > green(1) > blue(2) > yellow(3)

Bin positions (world frame, robot base at origin)
──────────────────────────────────────────────────
  Colour    x      y      z_rim   reach_r
  ────────────────────────────────────────
  red     0.45  −0.40   0.93    0.602 m ✓
  green   0.30  −0.50   0.93    0.583 m ✓
  blue    0.10  −0.55   0.93    0.559 m ✓
  yellow −0.10  −0.55   0.93    0.559 m ✓

Pixel → World math
───────────────────
  Camera at (0.45, 0.05, 1.55), rpy=(π, π/2, π).
  Axis mapping (verified vs Gazebo ground truth):
    image +x → world −Y
    image +y → world −X
  depth   = CAM_Z − TABLE_Z
  world_x = CAM_X − yn × depth
  world_y = CAM_Y − xn × depth

State machine
─────────────
  HOMING → SCANNING → TRACKING → PICKING → PLACING → RETURNING → SCANNING

Topics subscribed
─────────────────
  /color_detector/priority_target   String   — JSON target from color detector
  /safety/current_zone              String   — GREEN / YELLOW / RED
  /safety/velocity_scale            Float32  — 0.0–1.0 speed multiplier
  /joint_states                     JointState
  /espcam/camera_info               CameraInfo

Topics published
────────────────
  /gripper_controller/commands      Float64MultiArray
  /task_manager/state               String
  /task_manager/status              String
════════════════════════════════════════════════════════════════════════════════
"""

import json
import math
import threading
import time

import rclpy
import rclpy.executors
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup, MutuallyExclusiveCallbackGroup

from std_msgs.msg import String, Float64MultiArray, Float32
from sensor_msgs.msg import JointState, CameraInfo
from geometry_msgs.msg import Pose
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration

from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import (
    Constraints, JointConstraint, RobotState,
)
from moveit_msgs.srv import GetPositionIK, GetMotionPlan

# ── Constants ─────────────────────────────────────────────────────────────────

ARM_JOINTS = ['joint_a1', 'joint_a2', 'joint_a3',
              'joint_a4', 'joint_a5', 'joint_a6', 'joint_a7']

# Joint-space poses
SCAN_POSE  = [0.00,  0.52, 0.00, -1.57, 0.00,  1.05, 0.00]
HOME_POSE  = [0.00,  0.00, 0.00, -1.57, 0.00,  1.57, 0.00]

# Gripper
GRIPPER_OPEN   = [0.04, 0.04]
GRIPPER_CLOSED = [0.00, 0.00]

# Bin world positions — all verified within iiwa7 reach (r < 0.70 m)
# Priority: red(0) > green(1) > blue(2) > yellow(3)
BIN_POSITIONS = {
    'red':    ( 0.45, -0.40, 0.93),   # bin_metal position
    'green':  ( 0.30, -0.50, 0.93),   # bin_glass position
    'blue':   ( 0.10, -0.55, 0.93),   # bin_paper position
    'yellow': (-0.10, -0.55, 0.93),   # bin_plastic position
}

# Camera — must match hrc_world.world overhead_espcam pose
CAM_WORLD_X = 0.45
CAM_WORLD_Y = 0.05
CAM_WORLD_Z = 1.55

TABLE_Z   = 0.84    # block centroid height (table top ~0.80 + half block)
MAX_REACH = 0.68    # conservative iiwa7 reach limit for IK targets

# Base velocity / acceleration scaling (multiplied by SSM velocity_scale)
BASE_VEL_SCALE = 0.35
BASE_ACC_SCALE = 0.20

# Default intrinsics
CAM_FX, CAM_FY = 457.0, 457.0
CAM_CX, CAM_CY = 320.5, 240.5


class State:
    HOMING    = 'HOMING'
    SCANNING  = 'SCANNING'
    TRACKING  = 'TRACKING'
    PICKING   = 'PICKING'
    PLACING   = 'PLACING'
    RETURNING = 'RETURNING'
    PAUSED    = 'PAUSED'
    ERROR     = 'ERROR'


class TaskManagerNode(Node):
    """
    Color sorting task manager for the iiwa7.

    Follows the MechaMind pymoveit2 pick_and_place pattern:
      1. Move to scan pose
      2. Detect highest-priority color block
      3. Compute 3D position via pinhole back-projection
      4. Pick: approach → descend → grasp → lift
      5. Place: move to bin → release → retreat
      6. Return to scan pose → repeat
    """

    def __init__(self):
        super().__init__('task_manager_node')

        # ── Parameters ────────────────────────────────────────────────────
        self.declare_parameter('approach_height', 0.15)
        self.declare_parameter('grasp_offset',    0.005)
        self.declare_parameter('lift_height',     0.20)
        self.declare_parameter('place_approach',  0.12)
        self.declare_parameter('place_retreat',   0.12)
        self.declare_parameter('confirm_frames',  6)
        self.declare_parameter('confirm_px',      15.0)
        self.declare_parameter('lock_timeout',    2.0)
        self.declare_parameter('move_group_name', 'iiwa_arm')
        self.declare_parameter('planning_time',   5.0)

        self._p = lambda n: self.get_parameter(n).value

        # ── Callback groups ───────────────────────────────────────────────
        self._cb_re  = ReentrantCallbackGroup()
        self._cb_ex  = MutuallyExclusiveCallbackGroup()

        # ── Subscribers ───────────────────────────────────────────────────
        self.create_subscription(String,    '/color_detector/priority_target',
                                 self._on_target,      10, callback_group=self._cb_re)
        self.create_subscription(String,    '/safety/current_zone',
                                 self._on_zone,        10, callback_group=self._cb_re)
        self.create_subscription(Float32,   '/safety/velocity_scale',
                                 self._on_vel_scale,   10, callback_group=self._cb_re)
        self.create_subscription(JointState,'/joint_states',
                                 self._on_joint_states,10, callback_group=self._cb_re)
        self.create_subscription(CameraInfo,'/espcam/camera_info',
                                 self._on_camera_info,  1, callback_group=self._cb_re)

        # ── Publishers ────────────────────────────────────────────────────
        self._pub_grip   = self.create_publisher(Float64MultiArray,
                                                 '/gripper_controller/commands', 10)
        self._pub_traj   = self.create_publisher(JointTrajectory,
                                                 '/iiwa_arm_controller/joint_trajectory', 10)
        self._pub_state  = self.create_publisher(String, '/task_manager/state',  10)
        self._pub_status = self.create_publisher(String, '/task_manager/status', 10)

        # ── MoveIt2 service clients ───────────────────────────────────────
        self._ik_client   = self.create_client(GetPositionIK, '/compute_ik',
                                               callback_group=self._cb_ex)
        self._plan_client = self.create_client(GetMotionPlan, '/plan_kinematic_path',
                                               callback_group=self._cb_ex)

        self.get_logger().info('Waiting for MoveIt2 services …')
        self._ik_client.wait_for_service(timeout_sec=15.0)
        self._plan_client.wait_for_service(timeout_sec=15.0)

        # ── Execute action client ─────────────────────────────────────────
        self._exec_client = ActionClient(self, ExecuteTrajectory,
                                         '/execute_trajectory',
                                         callback_group=self._cb_ex)

        # ── State ─────────────────────────────────────────────────────────
        self._state          = State.HOMING
        self._zone           = 'GREEN'
        self._vel_scale      = 1.0          # from /safety/velocity_scale
        self._target         = None
        self._target_lock    = threading.Lock()
        self._zone_event     = threading.Event()
        self._zone_event.set()
        self._joint_pos      = {}
        self._fx, self._fy   = CAM_FX, CAM_FY
        self._cx, self._cy   = CAM_CX, CAM_CY
        self._cam_recv       = False
        self._paused_state   = None
        self._confirm_buf    = []
        self._last_target_t  = time.time()

        # ── FSM thread ────────────────────────────────────────────────────
        self._fsm = threading.Thread(target=self._fsm_loop, daemon=True)
        self._fsm.start()

        self.get_logger().info('TaskManagerNode started.')

    # ══════════════════════════════════════════════════════════════════════
    # Callbacks
    # ══════════════════════════════════════════════════════════════════════

    def _on_target(self, msg: String):
        try:
            d = json.loads(msg.data)
            # Support both 'color' (new) and 'class' (legacy) key
            if 'class' in d and 'color' not in d:
                d['color'] = d['class']
            with self._target_lock:
                self._target = d
            self._last_target_t = time.time()
        except json.JSONDecodeError as e:
            self.get_logger().warn(f'Bad target JSON: {e}')

    def _on_zone(self, msg: String):
        self._zone = msg.data.strip().upper()
        if self._zone == 'RED':
            self._zone_event.clear()
            if self._state not in (State.PAUSED, State.HOMING, State.SCANNING):
                self._paused_state = self._state
                self._set_state(State.PAUSED)
                self._status('⛔ RED zone — motion paused')
        else:
            if not self._zone_event.is_set():
                self._zone_event.set()
                self._status(f'✅ Zone {self._zone} — resuming')

    def _on_vel_scale(self, msg: Float32):
        self._vel_scale = float(msg.data)

    def _on_joint_states(self, msg: JointState):
        for n, p in zip(msg.name, msg.position):
            self._joint_pos[n] = p

    def _on_camera_info(self, msg: CameraInfo):
        if not self._cam_recv and msg.k[0] > 0:
            self._fx = msg.k[0]; self._fy = msg.k[4]
            self._cx = msg.k[2]; self._cy = msg.k[5]
            self._cam_recv = True
            self.get_logger().info(
                f'Camera intrinsics: fx={self._fx:.1f} fy={self._fy:.1f} '
                f'cx={self._cx:.1f} cy={self._cy:.1f}')

    # ══════════════════════════════════════════════════════════════════════
    # Pixel → World  (MechaMind pinhole math adapted for iiwa7 camera pose)
    # ══════════════════════════════════════════════════════════════════════

    def _pixel_to_world(self, px: float, py: float) -> tuple:
        """
        Pinhole back-projection for overhead camera.
        Camera rpy=(π, π/2, π): image +x → world −Y, image +y → world −X.
        """
        depth   = CAM_WORLD_Z - TABLE_Z
        xn      = (px - self._cx) / self._fx
        yn      = (py - self._cy) / self._fy
        wx      = CAM_WORLD_X - yn * depth
        wy      = CAM_WORLD_Y - xn * depth
        wz      = TABLE_Z

        # Reachability clamp
        r = math.hypot(wx, wy)
        if r > MAX_REACH:
            self.get_logger().warn(
                f'Clamping reach: ({wx:.3f},{wy:.3f}) r={r:.3f}m > {MAX_REACH}m')
            s  = MAX_REACH / r
            wx *= s; wy *= s

        return (wx, wy, wz)

    # ══════════════════════════════════════════════════════════════════════
    # Motion helpers
    # ══════════════════════════════════════════════════════════════════════

    def _wait_safe(self, timeout=None) -> bool:
        return self._zone_event.wait(timeout=timeout)

    def _effective_vel_scale(self) -> float:
        """Combine SSM velocity scale with base scaling."""
        return max(0.05, BASE_VEL_SCALE * self._vel_scale)

    def _effective_acc_scale(self) -> float:
        return max(0.05, BASE_ACC_SCALE * self._vel_scale)

    def _send_joint_traj(self, positions: list, duration_sec: float = 4.0):
        """
        Send JointTrajectory with zero header stamp.
        Zero stamp → controller uses its own current sim time as start,
        avoids 'trajectory ends in the past' rejection.
        """
        traj = JointTrajectory()
        traj.header.stamp.sec     = 0
        traj.header.stamp.nanosec = 0
        traj.joint_names = ARM_JOINTS

        pt = JointTrajectoryPoint()
        pt.positions     = [float(p) for p in positions]
        pt.velocities    = [0.0] * 7
        pt.accelerations = [0.0] * 7
        pt.time_from_start = Duration(
            sec=int(duration_sec),
            nanosec=int((duration_sec % 1) * 1e9))

        traj.points = [pt]
        self._pub_traj.publish(traj)
        self.get_logger().info(
            f'Joint traj sent: {[f"{p:.3f}" for p in positions]} '
            f'({duration_sec:.1f}s)')

    def _wait_joint_goal(self, targets: list,
                         timeout=8.0, tol=0.05) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if not self._wait_safe(timeout=0.1):
                continue
            errs = []
            for name, tgt in zip(ARM_JOINTS, targets):
                cur = self._joint_pos.get(name)
                if cur is None:
                    break
                errs.append(abs(cur - tgt))
            else:
                if errs and max(errs) < tol:
                    return True
            time.sleep(0.05)
        self.get_logger().warn('Joint goal timeout')
        return False

    def _gripper(self, positions: list):
        msg      = Float64MultiArray()
        msg.data = [float(p) for p in positions]
        self._pub_grip.publish(msg)

    def _gripper_open(self):
        self._gripper(GRIPPER_OPEN)
        time.sleep(0.8)

    def _gripper_close(self):
        self._gripper(GRIPPER_CLOSED)
        time.sleep(0.8)

    # ── Service helper — threading.Event pattern ───────────────────────────

    def _call_service(self, client, request, timeout=10.0):
        """
        Call a ROS 2 service from the FSM daemon thread without creating
        a second executor (which would cause ExternalShutdownException).

        The MultiThreadedExecutor in main() processes the future and fires
        the done-callback which sets the threading.Event.
        """
        event  = threading.Event()
        future = client.call_async(request)
        future.add_done_callback(lambda _: event.set())

        if not event.wait(timeout=timeout):
            return None
        try:
            return future.result()
        except Exception as e:
            self.get_logger().error(f'Service error: {e}')
            return None

    # ── MoveIt2 IK ────────────────────────────────────────────────────────

    def _compute_ik(self, pose: Pose) -> list | None:
        """
        Call /compute_ik with explicit zero seed.
        Zero seed avoids 'empty JointState' error and lets KDL search freely
        — same behaviour as the successful manual service call test.
        """
        if not self._ik_client.wait_for_service(timeout_sec=3.0):
            self.get_logger().error('IK service unavailable')
            return None

        req = GetPositionIK.Request()
        req.ik_request.group_name       = self._p('move_group_name')
        req.ik_request.avoid_collisions = True
        req.ik_request.timeout.sec      = 5
        req.ik_request.pose_stamped.header.frame_id = 'world'
        req.ik_request.pose_stamped.header.stamp    = self.get_clock().now().to_msg()
        req.ik_request.pose_stamped.pose            = pose

        rs = RobotState()
        rs.joint_state.name     = ARM_JOINTS
        rs.joint_state.position = [0.0] * 7
        req.ik_request.robot_state = rs

        resp = self._call_service(self._ik_client, req, timeout=8.0)
        if resp is None:
            self.get_logger().error('IK timed out')
            return None
        if resp.error_code.val != 1:
            self.get_logger().warn(f'IK error_code={resp.error_code.val}')
            return None

        sol     = resp.solution.joint_state
        pos_map = dict(zip(sol.name, sol.position))
        return [pos_map.get(j, 0.0) for j in ARM_JOINTS]

    # ── MoveIt2 planning ──────────────────────────────────────────────────

    def _plan(self, joint_targets: list) -> object | None:
        """
        Request a motion plan from current joint state to joint_targets.
        vel_scale is multiplied by the live SSM velocity_scale so the
        robot slows down automatically in YELLOW zone.
        """
        if not self._plan_client.service_is_ready():
            if not self._plan_client.wait_for_service(timeout_sec=3.0):
                self.get_logger().error('Planning service unavailable')
                return None

        req = GetMotionPlan.Request()
        mpr = req.motion_plan_request

        mpr.group_name            = self._p('move_group_name')
        mpr.num_planning_attempts = 5
        mpr.allowed_planning_time = self._p('planning_time')
        mpr.max_velocity_scaling_factor     = self._effective_vel_scale()
        mpr.max_acceleration_scaling_factor = self._effective_acc_scale()

        mpr.start_state.joint_state.name     = ARM_JOINTS
        mpr.start_state.joint_state.position = [
            self._joint_pos.get(j, 0.0) for j in ARM_JOINTS]
        mpr.start_state.is_diff = False

        for name, pos in zip(ARM_JOINTS, joint_targets):
            jc = JointConstraint()
            jc.joint_name      = name
            jc.position        = float(pos)
            jc.tolerance_above = 0.01
            jc.tolerance_below = 0.01
            jc.weight          = 1.0
            mpr.goal_constraints.append(Constraints(joint_constraints=[jc]))

        resp = self._call_service(
            self._plan_client, req,
            timeout=self._p('planning_time') + 5.0)

        if resp is None:
            self.get_logger().error('Planning timed out')
            return None
        if resp.motion_plan_response.error_code.val != 1:
            self.get_logger().warn(
                f'Planning error_code={resp.motion_plan_response.error_code.val}')
            return None

        return resp.motion_plan_response.trajectory

    # ── MoveIt2 execution ─────────────────────────────────────────────────

    def _execute(self, traj) -> bool:
        """Execute trajectory. Cancels on RED zone and waits for clearance."""
        if not self._exec_client.wait_for_server(timeout_sec=3.0):
            self.get_logger().error('ExecuteTrajectory server unavailable')
            return False

        goal = ExecuteTrajectory.Goal()
        goal.trajectory = traj

        send_fut = self._exec_client.send_goal_async(goal)
        deadline = time.time() + 30.0
        while not send_fut.done() and time.time() < deadline:
            time.sleep(0.05)
        if not send_fut.done():
            self.get_logger().error('Goal send timed out')
            return False

        gh = send_fut.result()
        if not gh.accepted:
            self.get_logger().error('Goal rejected')
            return False

        res_fut = gh.get_result_async()
        while not res_fut.done():
            if not self._zone_event.is_set():
                self.get_logger().warn('RED zone mid-execution — cancelling')
                gh.cancel_goal_async()
                self._zone_event.wait()
                self.get_logger().info('Zone cleared — replanning')
                return False
            time.sleep(0.05)

        result = res_fut.result()
        if result.result.error_code.val != 1:
            self.get_logger().warn(
                f'Execution error_code={result.result.error_code.val}')
            return False
        return True

    # ── High-level Cartesian move ─────────────────────────────────────────

    def _move_to(self, x: float, y: float, z: float,
                 qx=0.0, qy=1.0, qz=0.0, qw=0.0,
                 retries: int = 3) -> bool:
        """
        IK → plan → execute for a Cartesian target.
        Orientation qy=1,qw=0 → gripper pointing straight down (verified).
        Retries on planning failure or RED-zone interruption.
        """
        pose = Pose()
        pose.position.x    = float(x)
        pose.position.y    = float(y)
        pose.position.z    = float(z)
        pose.orientation.x = float(qx)
        pose.orientation.y = float(qy)
        pose.orientation.z = float(qz)
        pose.orientation.w = float(qw)

        for attempt in range(retries):
            if not self._wait_safe(timeout=30.0):
                self.get_logger().error('Timed out waiting for safe zone')
                return False

            self.get_logger().info(
                f'IK attempt {attempt+1}/{retries} '
                f'target=({x:.3f},{y:.3f},{z:.3f}) '
                f'vel={self._effective_vel_scale():.2f}')

            joints = self._compute_ik(pose)
            if joints is None:
                time.sleep(0.5)
                continue

            traj = self._plan(joints)
            if traj is None:
                time.sleep(0.5)
                continue

            if self._execute(traj):
                return True

            time.sleep(0.3)

        self.get_logger().error(f'_move_to failed after {retries} retries')
        return False

    # ══════════════════════════════════════════════════════════════════════
    # State helpers
    # ══════════════════════════════════════════════════════════════════════

    def _set_state(self, s: str):
        self._state = s
        if rclpy.ok():
            m = String(); m.data = s
            self._pub_state.publish(m)
        self.get_logger().info(f'[FSM] → {s}')

    def _status(self, text: str):
        if rclpy.ok():
            m = String(); m.data = text
            self._pub_status.publish(m)
        self.get_logger().info(f'[STATUS] {text}')

    def _get_target(self):
        with self._target_lock:
            return dict(self._target) if self._target else None

    # ══════════════════════════════════════════════════════════════════════
    # FSM
    # ══════════════════════════════════════════════════════════════════════

    def _fsm_loop(self):
        self.get_logger().info('FSM: waiting 5 s for controllers …')
        time.sleep(5.0)

        self._set_state(State.HOMING)
        self._go_home()
        self._set_state(State.SCANNING)

        while rclpy.ok():
            try:
                self._step()
            except Exception as e:
                if not rclpy.ok():
                    break
                self.get_logger().error(f'FSM exception: {e}')
                import traceback
                self.get_logger().error(traceback.format_exc())
                time.sleep(2.0)
                if rclpy.ok():
                    self._set_state(State.SCANNING)

    def _step(self):
        s = self._state

        if s == State.PAUSED:
            time.sleep(0.1)
            if self._zone_event.is_set() and self._paused_state:
                self.get_logger().info(f'Resuming → {self._paused_state}')
                self._set_state(self._paused_state)
                self._paused_state = None
        elif s == State.SCANNING:
            self._do_scan()
        elif s == State.TRACKING:
            self._do_track()
        elif s == State.PICKING:
            self._do_pick()
        elif s == State.PLACING:
            self._do_place()
        elif s == State.RETURNING:
            self._do_return()
        else:
            time.sleep(0.1)

    # ══════════════════════════════════════════════════════════════════════
    # Phase implementations  (MechaMind pick_and_place style)
    # ══════════════════════════════════════════════════════════════════════

    def _go_home(self):
        self._status('Moving to home pose')
        self._send_joint_traj(HOME_POSE, duration_sec=5.0)
        self._wait_joint_goal(HOME_POSE, timeout=10.0)
        self._gripper_open()

    def _go_scan(self):
        self._status('Moving to scan pose')
        self._send_joint_traj(SCAN_POSE, duration_sec=4.0)
        self._wait_joint_goal(SCAN_POSE, timeout=8.0)

    def _do_scan(self):
        """SCANNING — move to scan pose, wait for color detector to find a block."""
        self._go_scan()
        self._gripper_open()
        self._confirm_buf = []
        self._status('Scanning — waiting for color block …')

        while self._state == State.SCANNING and rclpy.ok():
            if not self._zone_event.is_set():
                time.sleep(0.1)
                continue
            if self._get_target() is not None:
                self._set_state(State.TRACKING)
                return
            time.sleep(0.1)

    def _do_track(self):
        """
        TRACKING — confirm the block centroid is stable for N frames.
        Mirrors MechaMind's approach: only commit to a pick when the
        detected position has converged (low centroid jitter).
        """
        needed     = self._p('confirm_frames')
        px_thresh  = self._p('confirm_px')
        lock_to    = self._p('lock_timeout')

        self._status('Tracking — confirming block stability …')
        self._confirm_buf = []

        while self._state == State.TRACKING and rclpy.ok():
            if not self._zone_event.is_set():
                time.sleep(0.1)
                continue

            if time.time() - self._last_target_t > lock_to:
                self._status('Block lost — back to scan')
                self._set_state(State.SCANNING)
                return

            tgt = self._get_target()
            if tgt is None:
                time.sleep(0.05)
                continue

            cx, cy = tgt.get('centroid_px', [320, 240])
            self._confirm_buf.append((cx, cy))
            if len(self._confirm_buf) > needed:
                self._confirm_buf.pop(0)

            if len(self._confirm_buf) >= needed:
                xs = [p[0] for p in self._confirm_buf]
                ys = [p[1] for p in self._confirm_buf]
                jitter = math.hypot(max(xs)-min(xs), max(ys)-min(ys))
                if jitter < px_thresh:
                    color = tgt.get('color', tgt.get('class', '?'))
                    self._status(
                        f'Block confirmed: {color} (priority {tgt["priority"]}) '
                        f'jitter={jitter:.1f}px — PICKING')
                    self._set_state(State.PICKING)
                    return

            time.sleep(0.05)

    def _do_pick(self):
        """
        PICKING — pymoveit2-style sequential pick:
          1. approach (hover above block)
          2. descend  (grasp height)
          3. close gripper
          4. lift
        """
        tgt = self._get_target()
        if tgt is None:
            self.get_logger().warn('No target at pick time — back to scan')
            self._set_state(State.SCANNING)
            return

        color = tgt.get('color', tgt.get('class', '?'))
        cx, cy = tgt['centroid_px']

        wx, wy, wz = self._pixel_to_world(cx, cy)
        approach_z = wz + self._p('approach_height')
        grasp_z    = wz + self._p('grasp_offset')
        lift_z     = wz + self._p('lift_height')

        reach = math.hypot(wx, wy)
        self.get_logger().info(
            f'[PICK] {color} | px=({cx},{cy}) → '
            f'world=({wx:.3f},{wy:.3f},{wz:.3f}) | reach={reach:.3f}m')

        self._status(f'Picking {color} at ({wx:.3f},{wy:.3f},{wz:.3f})')

        # ── 1. Approach ────────────────────────────────────────────────────
        self._status(f'  approach z={approach_z:.3f}')
        if not self._move_to(wx, wy, approach_z):
            self._status('Approach failed — back to scan')
            self._set_state(State.SCANNING)
            return

        # ── 2. Descend ─────────────────────────────────────────────────────
        self._status(f'  descend  z={grasp_z:.3f}')
        if not self._move_to(wx, wy, grasp_z):
            self._status('Descend failed — back to scan')
            self._set_state(State.SCANNING)
            return

        # ── 3. Close gripper ───────────────────────────────────────────────
        self._status('  grip close')
        self._gripper_close()

        # ── 4. Lift ────────────────────────────────────────────────────────
        self._status(f'  lift     z={lift_z:.3f}')
        if not self._move_to(wx, wy, lift_z):
            self.get_logger().warn('Lift failed — attempting place anyway')

        self._picked_color = color
        self._set_state(State.PLACING)

    def _do_place(self):
        """
        PLACING — pymoveit2-style sequential place:
          1. move to bin approach height
          2. descend into bin
          3. open gripper (release)
          4. retreat upward
        """
        color = getattr(self, '_picked_color', None)
        if color is None or color not in BIN_POSITIONS:
            self.get_logger().error(f'Unknown color: {color}')
            self._gripper_open()
            self._set_state(State.RETURNING)
            return

        bx, by, bz = BIN_POSITIONS[color]
        app_z      = bz + self._p('place_approach')
        ret_z      = bz + self._p('place_retreat')

        bin_reach = math.hypot(bx, by)
        self.get_logger().info(
            f'[PLACE] {color} → bin=({bx:.3f},{by:.3f},{bz:.3f}) reach={bin_reach:.3f}m')

        self._status(f'Placing {color} into bin at ({bx:.2f},{by:.2f})')

        # ── 1. Bin approach ────────────────────────────────────────────────
        self._status(f'  bin approach z={app_z:.3f}')
        if not self._move_to(bx, by, app_z):
            self._status('Bin approach failed — dropping in place')
            self._gripper_open()
            self._set_state(State.RETURNING)
            return

        # ── 2. Descend into bin ────────────────────────────────────────────
        self._status(f'  bin descend z={bz:.3f}')
        if not self._move_to(bx, by, bz):
            self.get_logger().warn('Bin descend failed — releasing at approach')

        # ── 3. Release ─────────────────────────────────────────────────────
        self._status('  grip open (release)')
        self._gripper_open()
        time.sleep(0.3)

        # ── 4. Retreat ─────────────────────────────────────────────────────
        self._status(f'  retreat z={ret_z:.3f}')
        self._move_to(bx, by, ret_z)

        self._status(f'✓ {color} placed successfully')
        self._set_state(State.RETURNING)

    def _do_return(self):
        """RETURNING — go back to scan pose for next cycle."""
        self._status('Returning to scan pose')
        self._picked_color = None
        with self._target_lock:
            self._target = None
        self._go_scan()
        self._set_state(State.SCANNING)


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main(args=None):
    rclpy.init(args=args)
    node = TaskManagerNode()

    from rclpy.executors import MultiThreadedExecutor
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
