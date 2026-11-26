"""
Robotics Specialization Final Project controller
--------------------------
Main Webots controller that coordinates robot navigation (mapping) and arm manipulation
using two separate behavior trees.

Dependencies:
    1. py_trees (for behavior tree implementation)
    2. scipy (for map convolution)
    3. numpy, matplotlib (numerical + visualization)
    4. Custom modules: Robot_Builder, CMap_Builder, BT_PyTrees, BT_PyTrees_Mapping

Execution Overview:
1. The while loop calls `robot.step()` each cycle (synchronizing with Webots).
2. Two behavior trees are used:
      - Navigation BT (BT_PyTrees_Mapping.py): builds a map & navigates around the table.
      - Arm BT (BT_PyTrees.py): manipulates jars using the robot’s arm.
3. The BTs only compute wheel/joint commands; they never call `robot.step()`.
   Instead, `robot.step()` is handled in this main loop.
4. Program flow:
      Phase 1: Run navigation BT until SUCCESS → build map and reach goal.
      Phase 2: Run arm BT until SUCCESS → pick and place jars.

Author: Ibraheem
"""

from controller import Supervisor          # Webots Supervisor API
import numpy as np
import matplotlib.pyplot as plt
import py_trees

# Custom modules
from Robot_Builder import RobotControl     # Robot interface wrapper
import BT_PyTrees                          # Behavior Tree for arm manipulation
from CMap_Builder import MapBuilder        # Map builder (occupancy grid, convolution)
import BT_PyTrees_Mapping                  # Behavior Tree for navigation & mapping

# ==========================================================
# 1. Create Webots robot instance
# ==========================================================
robot = Supervisor()                        # Supervisor extends Robot with world control
timestep = int(robot.getBasicTimeStep())    # Simulation timestep (ms), required for step()

# ==========================================================
# 2. Robot configuration dictionary
# ==========================================================
# Contains joint poses, PID gains, tolerances, IK adjustments, navigation params, etc.
config = {
    # Coordinate alignment
    'north2gx': 90,                         # Angle offset from north to global x-axis (deg)
    'rb_xaxis': np.array([1,0]),            # Base x-axis unit vector

    # Speed parameters
    'maxspeed': 10.0,                       # Max wheel speed (rad/s)

    # Arm initial configurations
    'joint_pose_mapping': [0.28, 0.7, -2.815, 1.02, 1.011, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0],
    'joint_pose_init':    [0.28, 1.6, 0, 0.7, 0.7, 0.0, 0.0, 1.57, 0.045, 0.045, 0, 0],
    'joint_pose_ready':   [0.28, 1.6, 0, 0.35, 0.55, 0.0, 0.0, 1.57, 0.045, 0.045],

    # Joint keys (mapping to URDF joints)
    'joint_init_keys': ['torso_lift_joint', 'arm_1_joint', 'arm_3_joint', 'arm_2_joint', 
                        'arm_4_joint', 'arm_5_joint', 'arm_6_joint', 'arm_7_joint', 
                        'gripper_left_finger_joint', 'gripper_right_finger_joint',
                        'head_1_joint', 'head_2_joint'],

    'joint_ready_keys': ['torso_lift_joint', 'arm_1_joint', 'arm_3_joint', 'arm_2_joint', 
                         'arm_4_joint', 'arm_5_joint', 'arm_6_joint', 'arm_7_joint', 
                         'gripper_left_finger_joint', 'gripper_right_finger_joint'],

    # Arm joint sequences for carrying/delivering jars
    'robot_joints_carry':   [{'arm_2_joint': 0.75}, {'arm_4_joint': 1.0}, 
                             {'arm_6_joint': 1.2}, {'arm_2_joint': 1.0}, 
                             {'arm_1_joint': 1.3}], 

    'robot_joints_deliver': [{'arm_6_joint': 0}, {'arm_1_joint': 1.6}, 
                             {'arm_2_joint': 0.35}, {'arm_4_joint': 0.55}],

    # Gripper constraints (min, max opening)
    'JC':  {'gripper_left_finger_joint': (0.0, 0.045),
            'gripper_right_finger_joint': (0.0, 0.045)},

    # Head joints for vision/scan transformations
    'head_joints': ['torso_lift_joint', 'head_1_joint','head_2_joint'],

    # Task-specific targets
    'target_jars': ['jam jar B', 'jam jar A', 'honey jar'],

    # IK adjustments for reaching in front
    'ikpy_front_arm': [np.array([0.91583561, 0.0651172 , 0.92157381]), (0.14, -0.06)],

    # PID gains (navigation, arm, mapping)
    'Kpid': np.array([[0.6, 0.001, 0.2],    # Arm joint PID gains
                      [0.6, 0.001, 0.02]]),

    'Kpid_nav': np.array([[0.9, 0.01, 0.2], # Navigation PID gains
                          [0.7, 0.01, 0.2]]),

    'Kpid_mapping': np.array([[5.0, 0.01, 0.8],  # Mapping PID gains
                              [3.0, 0.0, 0.1]]),

    # Base reference
    'robot_base': np.array([0, 0, 0]),
    'rb_x_in_base': np.array([1,0,0]),

    # Gripping parameters
    'gripforce_para': [-16.0, 1.25, 0.001],   # target force, tolerance, P gain

    # Motion parameters
    'moving2jar_para': 0.13,

    # Error tolerances
    'tolerances': {'angular_tol': np.deg2rad(3.0),
                   'armjoint_tol': 0.01,
                   'armposechange_dist': 0.85,
                   'backwardmove_tol': [1.0, 1.1], # after grabbing jars
                   'droplocation_tol': 0.9},

    # Head control (searching/scanning)
    'headjoint_para': {'headswing_vel': np.deg2rad(30.0),
                       'headsearch_vel': np.deg2rad(20.0),
                       'headswing_tol': np.deg2rad(1.0)},

    # Obstacle avoidance
    'ObstacleAvoid_para': {'safe_dist': 0.3,
                           'turn_speed': 3.0},

    # Delivery goal coordinates
    'delivery_goal': [np.array([[-0.4, -0.8, -1],   # multiple positions to drop jars
                                [-0.3, -0.8, -1],
                                [-0.3, -0.75, -1]]), 
                      np.array([[0.9, -0.5, -1]]),  # alignment marker after drop-off
                      np.array([[1.0, 0.2, -1]])], # facing alignment

    # Mapping thresholds
    'dist_thres_mapping': 0.4,
    'prob_inc_mapping': 0.05
}

# ==========================================================
# 3. Initialize RobotControl (low-level robot interface)
# ==========================================================
Tiago_bot = RobotControl(robot, config)
Tiago_bot.config_arm_joint()   # Configure initial arm pose
Tiago_bot.enable_sensor()      # Enable onboard sensors
Tiago_bot.enable_lidar()       # Enable lidar for mapping/obstacle avoidance
Tiago_bot.para_initialise()    # Apply config parameters

# ==========================================================
# 4. Initialize Map Builder
# ==========================================================
map_Builder = MapBuilder(kernel=np.ones((30,30)), threshold=0.9) # Occupancy grid kernel
boardkey_wpoint = 'waypoints'                                   # Blackboard key for navigation waypoints
filepath = 'cspace.npy'                                       # File to store map

# ==========================================================
# 5. Behavior Tree Phase Selection
# ==========================================================
# Phase 1 → Navigation BT (map building, path planning, obstacle avoidance)
# Phase 2 → Arm BT (manipulate jars and place them on the table)
phase = 1

# ==========================================================
# 6. Main Loop
# ==========================================================
# - Calls robot.step() until simulation ends
# - Alternates between navigation BT and arm BT depending on `phase`
with open('pytrees_log.txt', 'w') as log_file:

    # Build Behavior Trees
    tree = BT_PyTrees.Create_BeTree(Tiago_bot, log_file)   # Arm BT
    tree_mapping = BT_PyTrees_Mapping.Create_BeTree(filepath, Tiago_bot, map_Builder, boardkey_wpoint, log_file)  # Navigation BT

    while robot.step(timestep) != -1:   # Simulation loop
        current_time = robot.getTime()  # Current sim time (s)

        if phase == 1:
            # Tick navigation tree (build map + explore)
            tree_mapping.tick()
            ascii_tree_str = py_trees.display.ascii_tree(tree_mapping.root, show_status=True)

            # Print status every ~2s
            if (current_time % 2) < (timestep/1000):
                print(f'Phase 1: Navigation Process ---> tree status = {tree_mapping.root.status}')

            # Log tree structure
            log_file.write(ascii_tree_str + "\n")
            log_file.flush()

            # If navigation BT succeeds → switch to Phase 2
            if tree_mapping.root.status == py_trees.common.Status.SUCCESS:
                print('Navigation Completed, Proceed to Arm Control Jar Moving Process')
                phase = 2 

        elif phase == 2:
            # Tick arm manipulation tree (move jars)
            tree.tick()
            ascii_tree_str = py_trees.display.ascii_tree(tree.root, show_status=True)

            # Print status every ~2s
            if (current_time % 2) < (timestep/1000):
                print(f'Phase 2: Jar Moving Process ---> tree status = {tree.root.status}')

            # Log tree structure
            log_file.write(ascii_tree_str + "\n")
            log_file.flush()

            # If arm BT succeeds → stop process
            if tree.root.status == py_trees.common.Status.SUCCESS:                
                print('Process Completed; All Jars have been successfully moved to the kitchen table')
                break
