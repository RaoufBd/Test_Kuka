"""
HRC Waste Sorting Simulation — Launch File with MoveIt2 + Task Manager
"""
import os
import yaml

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, LogInfo, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory


def load_yaml(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def generate_launch_description():

    pkg_share  = get_package_share_directory('hrc_safety_sim')
    urdf_path  = os.path.join(pkg_share, 'urdf',   'iiwa7_with_gripper.xacro')
    srdf_path  = os.path.join(pkg_share, 'config', 'iiwa7_with_gripper.srdf')
    init_pos   = os.path.join(pkg_share, 'config', 'initial_positions.yaml')
    world_file = os.path.join(pkg_share, 'worlds', 'hrc_world.world')
    rviz_cfg   = os.path.join(pkg_share, 'config', 'ssm_rviz.rviz')

    robot_description_content = ParameterValue(
        Command(['xacro ', urdf_path,
                 ' use_sim:=true',
                 ' initial_positions_file:=', init_pos]),
        value_type=str)

    with open(srdf_path, 'r') as f:
        srdf_content = f.read()

    robot_description          = {'robot_description':          robot_description_content}
    robot_description_semantic = {'robot_description_semantic': srdf_content}

    kinematics_config   = load_yaml(os.path.join(pkg_share, 'config', 'kinematics.yaml'))
    planning_config     = load_yaml(os.path.join(pkg_share, 'config', 'moveit_planning.yaml'))
    joint_limits_config = load_yaml(os.path.join(pkg_share, 'config', 'joint_limits.yaml'))
    moveit_ctrl_config  = load_yaml(os.path.join(pkg_share, 'config', 'moveit_controllers.yaml'))

    sim_time = {'use_sim_time': True}

    arg_debug = DeclareLaunchArgument('debug', default_value='true',
        description='Open ESP-CAM detection viewer window')
    arg_task  = DeclareLaunchArgument('task',  default_value='true',
        description='Launch pick & place task manager')
    debug_enabled = LaunchConfiguration('debug')
    task_enabled  = LaunchConfiguration('task')

    gazebo = ExecuteProcess(
        cmd=['gazebo', '--verbose', world_file,
             '-s', 'libgazebo_ros_init.so',
             '-s', 'libgazebo_ros_factory.so'],
        output='screen')

    rsp = Node(
        package='robot_state_publisher', executable='robot_state_publisher',
        name='robot_state_publisher',
        parameters=[robot_description, sim_time], output='screen')

    spawn_robot = Node(
        package='gazebo_ros', executable='spawn_entity.py',
        arguments=['-topic', 'robot_description', '-entity', 'iiwa',
                   '-x', '0.0', '-y', '0.0', '-z', '0.0'],
        output='screen')

    load_jsb  = ExecuteProcess(cmd=['ros2', 'control', 'load_controller',
        '--set-state', 'active', 'joint_state_broadcaster'], output='screen')
    load_arm  = ExecuteProcess(cmd=['ros2', 'control', 'load_controller',
        '--set-state', 'active', 'iiwa_arm_controller'], output='screen')
    load_grip = ExecuteProcess(cmd=['ros2', 'control', 'load_controller',
        '--set-state', 'active', 'gripper_controller'], output='screen')

    distance_calc = Node(package='hrc_safety_sim', executable='distance_calculator',
        name='distance_calculator', parameters=[sim_time], output='screen')
    dynamic_ssm   = Node(package='hrc_safety_sim', executable='ssm_dynamic_node',
        name='ssm_dynamic_node', parameters=[sim_time], output='screen')
    skeleton  = Node(package='hrc_safety_sim', executable='interactive_skeleton',
        name='interactive_skeleton', parameters=[sim_time], output='screen')
    skel_viz  = Node(package='hrc_safety_sim', executable='skeleton_visualizer',
        name='skeleton_visualizer', parameters=[sim_time], output='screen')
    zone_viz  = Node(package='hrc_safety_sim', executable='zone_visualizer',
        name='zone_visualizer', parameters=[sim_time], output='screen')

    color_detector = Node(
        package='hrc_safety_sim', executable='color_detector_node',
        name='color_detector_node',
        parameters=[sim_time, {'camera_topic': '/espcam/image_raw',
                                'table_z': 0.82, 'min_blob_px': 300,
                                'lock_timeout_s': 2.0}],
        output='screen')
    det_viewer = Node(
        package='hrc_safety_sim', executable='detection_viewer_node',
        name='detection_viewer_node', parameters=[sim_time],
        output='screen', condition=IfCondition(debug_enabled))

    move_group = Node(
        package='moveit_ros_move_group', executable='move_group',
        name='move_group', output='screen',
        parameters=[
            robot_description, robot_description_semantic,
            kinematics_config, planning_config,
            joint_limits_config, moveit_ctrl_config, sim_time,
            {'publish_robot_state': True,
             'allow_trajectory_execution': True,
             'monitor_dynamics': False,
             'trajectory_execution.allowed_execution_duration_scaling': 2.0,
             'trajectory_execution.allowed_goal_duration_margin': 0.5,
             'trajectory_execution.allowed_start_tolerance': 0.01},
        ])

    task_manager = Node(
        package='hrc_safety_sim', executable='task_manager_node',
        name='task_manager_node', output='screen',
        parameters=[sim_time,
            {'approach_height': 0.15, 'grasp_offset': 0.005,
             'lift_height': 0.20, 'place_approach': 0.10,
             'place_retreat': 0.10, 'table_z': 0.82,
             'confirm_frames': 6, 'confirm_px': 12.0,
             'lock_timeout': 2.0, 'move_group_name': 'iiwa_arm',
             'planning_time': 5.0, 'vel_scale': 0.3, 'acc_scale': 0.2}],
        condition=IfCondition(task_enabled))

    rviz = Node(package='rviz2', executable='rviz2', name='rviz2',
        arguments=['-d', rviz_cfg], parameters=[sim_time], output='screen')

    return LaunchDescription([
        arg_debug, arg_task,
        gazebo,
        TimerAction(period=3.0,  actions=[rsp]),
        TimerAction(period=8.0,  actions=[spawn_robot]),
        TimerAction(period=14.0, actions=[load_jsb]),
        TimerAction(period=16.0, actions=[load_arm]),
        TimerAction(period=18.0, actions=[load_grip]),
        TimerAction(period=4.0,  actions=[distance_calc, dynamic_ssm,
                                          skeleton, skel_viz, zone_viz]),
        TimerAction(period=15.0, actions=[color_detector, det_viewer]),
        TimerAction(period=20.0, actions=[move_group]),
        TimerAction(period=25.0, actions=[task_manager]),
        TimerAction(period=6.0,  actions=[rviz]),
        LogInfo(msg='HRC Waste Sorting — MoveIt2 Pick & Place ready'),
        LogInfo(msg='State:  ros2 topic echo /task_manager/state'),
        LogInfo(msg='Status: ros2 topic echo /task_manager/status'),
    ])
