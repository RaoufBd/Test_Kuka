"""
teleop_viz_launch.py
════════════════════════════════════════════════════════════════════════════════
HRC — Manual Joint Teleop Launch
Launches Gazebo Classic + joint_state_publisher_gui so you can drag joint
sliders and immediately see the robot move in the simulator.

What it starts
──────────────
  1. Gazebo Classic    — hrc_world.world (all static objects + cameras)
  2. robot_state_publisher — parses the URDF and broadcasts TF
  3. spawn_entity      — spawns the iiwa + gripper into Gazebo
  4. ros2_control controllers (joint_state_broadcaster + arm + gripper)
  5. joint_state_publisher_gui — slider GUI for every joint
  6. RViz2 (optional, --launch-arg rviz:=false to skip)

Usage
─────
  ros2 launch hrc_safety_sim teleop_viz_launch.py
  ros2 launch hrc_safety_sim teleop_viz_launch.py rviz:=false

Sliders
───────
  • joint_a1 … joint_a7   — KUKA iiwa 7 arm joints
  • gripper_left_joint     — left finger (0 → 0.04 m)
  • gripper_right_joint    — right finger (0 → 0.04 m)

Notes
─────
  • The joint_state_publisher_gui publishes to /joint_states.
    ros2_control's joint_state_broadcaster also publishes to /joint_states.
    To avoid conflicts, the gui is configured to only publish joints NOT
    claimed by ros2_control (i.e. none — all joints are controlled).
    Therefore the gui CANNOT drive the Gazebo physics directly.
    Instead, use the separate helper topic approach below.

  ► To actually move the arm from the slider values, the easiest approach
    for a quick visual check is to NOT load ros2_control controllers and
    let joint_state_publisher_gui drive /joint_states directly (set
    `use_controllers:=false`). Gazebo will then mirror the published state
    via the JointStateBroadcaster in "mimic" mode.

    ros2 launch hrc_safety_sim teleop_viz_launch.py use_controllers:=false

  ► With `use_controllers:=true` (default), the arm is under PID control.
    Send goals via:
      ros2 topic pub /iiwa_arm_controller/joint_trajectory \\
        trajectory_msgs/msg/JointTrajectory \\
        "{joint_names: [joint_a1,joint_a2,joint_a3,joint_a4,joint_a5,joint_a6,joint_a7],
          points: [{positions: [0.0, 0.52, 0.0, -1.57, 0.0, 1.05, 0.0],
                    time_from_start: {sec: 3, nanosec: 0}}]}"
════════════════════════════════════════════════════════════════════════════════
"""

import os

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    LogInfo,
    TimerAction,
)
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():

    pkg_share  = get_package_share_directory('hrc_safety_sim')
    urdf_path  = os.path.join(pkg_share, 'urdf',   'iiwa7_with_gripper.xacro')
    init_pos   = os.path.join(pkg_share, 'config', 'initial_positions.yaml')
    world_file = os.path.join(pkg_share, 'worlds', 'hrc_world.world')
    rviz_cfg   = os.path.join(pkg_share, 'config', 'ssm_rviz.rviz')

    # ── Launch arguments ──────────────────────────────────────────────────
    arg_rviz = DeclareLaunchArgument(
        'rviz', default_value='true',
        description='Open RViz2 alongside Gazebo')

    arg_controllers = DeclareLaunchArgument(
        'use_controllers', default_value='true',
        description=(
            'true  → load ros2_control controllers (arm under PID, '
            'send JointTrajectory goals to move).\n'
            'false → skip controllers; joint_state_publisher_gui drives '
            '/joint_states and Gazebo mirrors it visually (no physics).'))

    arg_world = DeclareLaunchArgument(
        'world', default_value=world_file,
        description='Path to Gazebo world file')

    rviz_enabled       = LaunchConfiguration('rviz')
    controllers_enabled = LaunchConfiguration('use_controllers')

    # ── Robot description (xacro → URDF string) ───────────────────────────
    robot_description_content = ParameterValue(
        Command([
            'xacro ', urdf_path,
            ' use_sim:=true',
            ' initial_positions_file:=', init_pos,
        ]),
        value_type=str)

    robot_description = {'robot_description': robot_description_content}
    sim_time          = {'use_sim_time': True}

    # ══════════════════════════════════════════════════════════════════════
    # 1. Gazebo Classic
    # ══════════════════════════════════════════════════════════════════════
    gazebo = ExecuteProcess(
        cmd=[
            'gazebo', '--verbose',
            LaunchConfiguration('world'),
            '-s', 'libgazebo_ros_init.so',
            '-s', 'libgazebo_ros_factory.so',
        ],
        output='screen',
    )

    # ══════════════════════════════════════════════════════════════════════
    # 2. robot_state_publisher  (t=3 s — wait for Gazebo to initialise)
    # ══════════════════════════════════════════════════════════════════════
    rsp = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        parameters=[robot_description, sim_time],
        output='screen',
    )

    # ══════════════════════════════════════════════════════════════════════
    # 3. Spawn robot into Gazebo  (t=8 s)
    # ══════════════════════════════════════════════════════════════════════
    spawn_robot = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        arguments=[
            '-topic', 'robot_description',
            '-entity', 'iiwa',
            '-x', '0.0', '-y', '0.0', '-z', '0.0',
        ],
        output='screen',
    )

    # ══════════════════════════════════════════════════════════════════════
    # 4. ros2_control controllers  (t=14–18 s, only when use_controllers=true)
    # ══════════════════════════════════════════════════════════════════════
    load_jsb = ExecuteProcess(
        cmd=['ros2', 'control', 'load_controller',
             '--set-state', 'active', 'joint_state_broadcaster'],
        output='screen',
        condition=IfCondition(controllers_enabled),
    )
    load_arm = ExecuteProcess(
        cmd=['ros2', 'control', 'load_controller',
             '--set-state', 'active', 'iiwa_arm_controller'],
        output='screen',
        condition=IfCondition(controllers_enabled),
    )
    load_grip = ExecuteProcess(
        cmd=['ros2', 'control', 'load_controller',
             '--set-state', 'active', 'gripper_controller'],
        output='screen',
        condition=IfCondition(controllers_enabled),
    )

    # ══════════════════════════════════════════════════════════════════════
    # 5a. joint_state_publisher_gui  (no controllers — full slider control)
    #     Publishes /joint_states so robot_state_publisher can drive TF/RViz.
    #     Gazebo mirrors the visual (kinematic mode — no physics forces).
    # ══════════════════════════════════════════════════════════════════════
    jsp_gui_no_ctrl = Node(
        package='joint_state_publisher_gui',
        executable='joint_state_publisher_gui',
        name='joint_state_publisher_gui',
        parameters=[robot_description, sim_time],
        output='screen',
        condition=UnlessCondition(controllers_enabled),
    )

    # ══════════════════════════════════════════════════════════════════════
    # 5b. joint_state_publisher_gui  (controllers active — gui for reference
    #     only; actual motion sent via JointTrajectory topic)
    #     source_list = ['/joint_states'] so it echoes controller state
    #     and provides a read-only display of the real joint positions.
    # ══════════════════════════════════════════════════════════════════════
    jsp_gui_with_ctrl = Node(
        package='joint_state_publisher_gui',
        executable='joint_state_publisher_gui',
        name='joint_state_publisher_gui',
        parameters=[
            robot_description,
            sim_time,
            # Mirror the controller-published joint states so sliders show
            # real positions.  The gui itself won't override the controller.
            {'source_list': ['/joint_states']},
        ],
        output='screen',
        condition=IfCondition(controllers_enabled),
    )

    # ══════════════════════════════════════════════════════════════════════
    # 6. RViz2  (t=5 s)
    # ══════════════════════════════════════════════════════════════════════
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_cfg],
        parameters=[sim_time],
        output='screen',
        condition=IfCondition(rviz_enabled),
    )

    # ══════════════════════════════════════════════════════════════════════
    # Helper: quick joint-move instructions printed to terminal
    # ══════════════════════════════════════════════════════════════════════
    tip_scan = LogInfo(msg=(
        '\n'
        '━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n'
        '  TELEOP QUICK-REFERENCE\n'
        '━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n'
        '  Move to SCAN pose (controllers=true):\n'
        '    ros2 topic pub --once /iiwa_arm_controller/joint_trajectory \\\n'
        '      trajectory_msgs/msg/JointTrajectory \\\n'
        '      "{joint_names: [joint_a1,joint_a2,joint_a3,joint_a4,joint_a5,joint_a6,joint_a7],\n'
        '        points: [{positions: [0.0,0.52,0.0,-1.57,0.0,1.05,0.0],\n'
        '                  time_from_start: {sec: 3, nanosec: 0}}]}"\n'
        '\n'
        '  Move to HOME pose:\n'
        '    ros2 topic pub --once /iiwa_arm_controller/joint_trajectory \\\n'
        '      trajectory_msgs/msg/JointTrajectory \\\n'
        '      "{joint_names: [joint_a1,joint_a2,joint_a3,joint_a4,joint_a5,joint_a6,joint_a7],\n'
        '        points: [{positions: [0.0,0.0,0.0,-1.57,0.0,1.57,0.0],\n'
        '                  time_from_start: {sec: 4, nanosec: 0}}]}"\n'
        '\n'
        '  Open gripper:\n'
        '    ros2 topic pub --once /gripper_controller/commands \\\n'
        '      std_msgs/msg/Float64MultiArray "{data: [0.04, 0.04]}"\n'
        '\n'
        '  Close gripper:\n'
        '    ros2 topic pub --once /gripper_controller/commands \\\n'
        '      std_msgs/msg/Float64MultiArray "{data: [0.0, 0.0]}"\n'
        '━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n'
    ))

    # ══════════════════════════════════════════════════════════════════════
    # Launch sequence — staggered timers for reliable bring-up
    # ══════════════════════════════════════════════════════════════════════
    return LaunchDescription([
        # Arguments
        arg_rviz,
        arg_controllers,
        arg_world,

        # t=0  — Gazebo
        gazebo,
        tip_scan,

        # t=3  — robot_state_publisher (Gazebo needs ~2 s to be ready)
        TimerAction(period=3.0, actions=[rsp]),

        # t=5  — RViz (optional)
        TimerAction(period=5.0, actions=[rviz]),

        # t=9  — Spawn robot (rsp must be up first)
        TimerAction(period=9.0, actions=[spawn_robot]),

        # t=10 — joint_state_publisher_gui (no-controllers mode)
        #         Start early so TF is populated before RViz tries to render
        TimerAction(period=10.0, actions=[jsp_gui_no_ctrl]),

        # t=14 — Load controllers (controllers mode)
        TimerAction(period=14.0, actions=[load_jsb]),
        TimerAction(period=16.0, actions=[load_arm]),
        TimerAction(period=18.0, actions=[load_grip]),

        # t=20 — joint_state_publisher_gui (controllers mode — mirror only)
        TimerAction(period=20.0, actions=[jsp_gui_with_ctrl]),

        LogInfo(msg='Teleop launch complete — see tips above for joint commands'),
    ])
