from setuptools import setup, find_packages
import os
from glob import glob

package_name = 'hrc_safety_sim'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(),          
    data_files=[
        # ament resource index
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # launch files
        (os.path.join('share', package_name, 'launch'),
            glob('launch/*.launch.py')),
        # config files
        (os.path.join('share', package_name, 'config'),
            glob('config/*.yaml')),   
        (os.path.join('share', package_name, 'config'),
            glob('config/*.srdf')),
        # gazebo world
        (os.path.join('share', package_name, 'worlds'),
            glob('worlds/*.world')),
        # urdf kuka + gripper
        (os.path.join('share', package_name, 'urdf'),
            glob('urdf/*.xacro')),
        # YOLO model load
        (os.path.join('share', package_name, 'models'), 
            glob('models/*')),
   
   
   
    ],
    
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='BADAOUI Mohamed Raouf',
    maintainer_email='badaouiraouf78@gmail.com',
    description='HRC Safety Simulation — SSM with KUKA LBR iiwa 7R800',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
    'console_scripts': [
        'distance_calculator  = hrc_safety_sim.nodes.distance_calculator:main',
        'zone_classifier      = hrc_safety_sim.nodes.zone_classifier:main',
        'velocity_scaler      = hrc_safety_sim.nodes.velocity_scaler:main',
        'interactive_skeleton = hrc_safety_sim.nodes.interactive_skeleton:main',
        'skeleton_teleop      = hrc_safety_sim.nodes.skeleton_teleop:main',
        'yolo_detector        = hrc_safety_sim.nodes.yolo_detector:main',
        'kuka_cyclic_node     = hrc_safety_sim.nodes.kuka_cyclic_node:main',
        'skeleton_visualizer  = hrc_safety_sim.nodes.skeleton_visualizer:main',  
        'zone_visualizer      = hrc_safety_sim.nodes.zone_visualizer:main',      
        'color_detector_node  = hrc_safety_sim.nodes.color_detector_node:main',
        'detection_viewer_node = hrc_safety_sim.nodes.detection_viewer_node:main',
        'task_manager_node    = hrc_safety_sim.nodes.task_manager_node:main',
        'ssm_dynamic_node     = hrc_safety_sim.nodes.ssm_dynamic_node:main',
    ],
},
)
