
"""
Object Manipulation Behavior Tree
=================================

Implements the behavior tree responsible for coordinating
the TIAGo robot's object manipulation and delivery tasks.

The behavior tree combines mobile-base movements and
robotic-arm operations to approach, grasp, transport,
and deliver target objects.

Main components:

1. Arm_Grab_Pose
   - Positions the robotic arm for object grasping.

2. Nav2jar
   - Coordinates the robot's approach toward a target jar.

3. GrabJar
   - Executes the object grasping operation.

4. Arm_Retract
   - Retracts the manipulator after grasping.

5. MoveInReverse
   - Controls reverse movement when required.

6. inPlaceRotate
   - Coordinates in-place robot rotation.

7. DropOffApproaching
   - Controls the robot's approach to the delivery location.

8. JarDeliver
   - Executes the object delivery sequence.

9. RunUntilSuccess
   - Handles repeated behavior execution until
     the required operation succeeds.

Main function:
    Create_BeTree:
        Constructs and returns the object manipulation
        behavior tree.

Dependencies:
    - py_trees
    - Robot_Builder

Author: Ibraheem Moalla
Project: Autonomous Mobile Manipulation with TIAGo
"""

import py_trees
import numpy as np
import os

#======== BT Action Classes ===============    
"""
Position Arm to grab position
"""    
class Arm_Grab_Pose(py_trees.behaviour.Behaviour):
    def __init__(self, name, robot):
        """
        robot: webots.controller.Supervisor() instance
        
        """
        super().__init__(name)
        self.robot = robot 
        
        self.rb_joints = robot.robot_joints_ready           
                    

    def initialise(self):   
        
        self.robot.stop_rolling()        
        self.robot.jt_index_reset()
                       
    def update(self):
        
               
        arm_ready = self.robot.move_arm(self.rb_joints, self.robot.encoders, 
                                        self.robot.joint_motors, [self.robot.left_motor, self.robot.right_motor]
                                        )
        
        if arm_ready:    
            print('Arm New Position Complete')                   
            return py_trees.common.Status.SUCCESS
        
        else:
            
            return py_trees.common.Status.RUNNING

"""
Retract Arm after grabbing and delivery 
"""    
class Arm_Retract(py_trees.behaviour.Behaviour):
    def __init__(self, name, robot):
        """
        robot: webots.controller.Supervisor() instance
        
        """
        super().__init__(name)
        self.robot = robot         
        self.rb_joints = robot.robot_joints_carry          
                    

    def initialise(self):          
              
        self.robot.jt_index_reset()
                       
    def update(self):
        
               
        arm_ready = self.robot.retract_arm(self.rb_joints, self.robot.encoders, 
                                        self.robot.joint_motors, [self.robot.left_motor, self.robot.right_motor]
                                        )
        
        if arm_ready:    
            print('Arm Retraction Complete')                   
            return py_trees.common.Status.SUCCESS
        
        else:
            
            return py_trees.common.Status.RUNNING
        
        
"""
nagviate to jar
"""
class Nav2jar(py_trees.behaviour.Behaviour):
    def __init__(self, name, robot, jar_ith):
        """
        robot: webots.controller.Supervisor() instance
        
        """
        super().__init__(name)
        self.robot = robot 
        self.jar_ith = jar_ith         

    def initialise(self):   
        
        self.robot.PID_reset() # reset PID parameters AND waypoint index
                                       
    def update(self):
        
               
        arm_reaching_jar = self.robot.navigate_arm_to_jar(self.jar_ith)
        
        if arm_reaching_jar:    
            print('Arm Gripper Reaching Jar')                   
            return py_trees.common.Status.SUCCESS
        
        else:
            
            return py_trees.common.Status.RUNNING


"""
take jar object
"""
class GrabJar(py_trees.behaviour.Behaviour):
    def __init__(self, name, robot):
        """
        robot: webots.controller.Supervisor() instance
        
        """
        super().__init__(name)
        self.robot = robot          

    def update(self):
                       
        jar_grabbed = self.robot.grab_object(self.robot.gripper_joint, self.robot.gripper_pose, self.robot.gripper_joint_sensor)
        
        if jar_grabbed:    
            print('Jar is grabbed by grippers; Ready to move')                   
            return py_trees.common.Status.SUCCESS
        
        else:
            
            return py_trees.common.Status.RUNNING


"""
Move Robot in Reverse
"""
class MoveInReverse(py_trees.behaviour.Behaviour):
    def __init__(self, name, robot, ind): # ind = 0 or 1
        """
        robot: webots.controller.Supervisor() instance
        
        """
        super().__init__(name)
        self.robot = robot
        self.ind = ind          

                                 
    def update(self):
        
               
        Reverse_Complete = self.robot.backward_move(self.robot.backwardmove_tol[self.ind], 
                                                    self.robot.left_motor, self.robot.right_motor, self.robot.timestep)
        
        if Reverse_Complete:    
            print('Reverse Move Completed')                   
            return py_trees.common.Status.SUCCESS
        
        else:
            
            return py_trees.common.Status.RUNNING


"""
in-place rotation
"""
class inPlaceRotate(py_trees.behaviour.Behaviour):
    def __init__(self, name, robot, ind, ith_row):
        """
        robot: webots.controller.Supervisor() instance
        
        """
        super().__init__(name)
        self.robot = robot  
        self.pos_ind = ind  
        self.ith_row = ith_row

    def initialise(self):   
        
        self.robot.PID_reset() # reset PID parameters AND waypoint index
        
                               
    def update(self):
        
        move_complete = self.robot.navigate_inPlace_move(self.pos_ind, self.ith_row)
        
        if move_complete:    
            print('In Place Rotation Complete')                   
            return py_trees.common.Status.SUCCESS
        
        else:
            
            return py_trees.common.Status.RUNNING


"""
Approaching to drop off marker
"""
class DropOffApproaching(py_trees.behaviour.Behaviour):
    def __init__(self, name, robot, ind, ith_row):
        """
        robot: webots.controller.Supervisor() instance
        
        """
        super().__init__(name)
        self.robot = robot  
        self.pos_ind = ind   
        self.ith_row = ith_row

    def initialise(self):   
        
        self.robot.PID_reset() # reset PID parameters AND waypoint index
        
                               
    def update(self):
        
        move_complete = self.robot.navigate_approaching_drop(self.pos_ind, self.ith_row)
        
        if move_complete:    
            print('Approached Drop Off Location')                   
            return py_trees.common.Status.SUCCESS
        
        else:
            
            return py_trees.common.Status.RUNNING


"""
Release Jar to Kitchen Table
"""
class JarDeliver(py_trees.behaviour.Behaviour):
    def __init__(self, name, robot):
        """
        robot: webots.controller.Supervisor() instance
        
        """
        super().__init__(name)
        self.robot = robot          

    def initialise(self):   
        
        self.robot.PID_reset() # reset PID parameters AND waypoint index
        self.robot.jt_index_reset()
                               
    def update(self):
        
        obj_deliver = self.robot.deliver_obj(self.robot.robot_joints_deliver, self.robot.encoders, 
                                             self.robot.joint_motors, self.robot.gripper_joint, 
                                             self.robot.gripper_pose, self.robot.gripper_joint_sensor, 
                                             self.robot.timestep)
        
        if obj_deliver:    
            print('Object Delivered Complete')                   
            return py_trees.common.Status.SUCCESS
        
        else:
            
            return py_trees.common.Status.RUNNING


    
#========== BT Decorator Class ===========================
class RunUntilSuccess(py_trees.decorators.Decorator):
    def __init__(self, name, child):
        super().__init__(name = name, child = child)
        
    def update(self):
        child_status = self.decorated.status
        if child_status == py_trees.common.Status.SUCCESS:
            return py_trees.common.Status.SUCCESS
        else:
            return py_trees.common.Status.RUNNING
        
 
#======== Function to Create BT trees =================



def Create_BeTree(robot,  logfile) -> py_trees.behaviour.Behaviour:
    """
    boardkey_marker : (2,) list of strings
        
    robot : webots.controller.supervisor()
        webots supervisor object.
        
    goal_pose: np array, (2, 3)
    mapbuilder: TYPE MapBuilder() instance
    
    GetPaths: list of instances for getting paths from start to target    

    """
    #=============================================
    # Define Action Node Instances
    #================================================
    
    children_list = {}
        
    # 1. 1st jar
    #===================================
    i = 1
    name = f'jar_{i}'
    children_list[name] = []
    #=====================================
    # 1.0 Align Robot to the Initial Facing
    init_facing = inPlaceRotate('inplace rotate initial aligning', robot, 2, 0)
    children_list[name].append(init_facing)
    revMove_initfacing = MoveInReverse('reverse move initial facing', robot, 0)
    children_list[name].append(revMove_initfacing)
    #=====================================
    # 1.1 position arm for 1st jar      
    arm_1stjar = Arm_Grab_Pose('1st jar arm pose', robot)
    children_list[name].append(arm_1stjar)
    #======================================
    # 1.2 navigate to 1st jar    
    nav_to_1stjar = Nav2jar('navigate to 1st jar', robot, 0)
    children_list[name].append(nav_to_1stjar)
    #======================================
    # 1.3 grab 1st jar
    grab_1stjar = GrabJar('grab 1st jar', robot)
    children_list[name].append(grab_1stjar)
    #======================================
    # 1.4 move in reverse
    revMove_1stjar = MoveInReverse('reverse move 1st jar', robot, 0)
    children_list[name].append(revMove_1stjar)
    # 1.5 retract the arm
    armRetract_1stjar = Arm_Retract('ArmRetract with 1stJar', robot)
    children_list[name].append(armRetract_1stjar)
    #======================================
    # 1.6 in place rotation
    inPlaceRotate_1stjar = inPlaceRotate('inplace rotate 1st jar', robot, 0, 0)
    children_list[name].append(inPlaceRotate_1stjar)
    #======================================
    # 1.7 approaching the drop off location
    dropoff_approach_1stjar = DropOffApproaching('approaching 1st jar dropoff', robot, 0, 0)
    children_list[name].append(dropoff_approach_1stjar)
    #======================================
    # 1.8 drop off 1st jar to table
    dropoff_to_table_1stjar = JarDeliver('drop off 1st jar to table', robot)
    children_list[name].append(dropoff_to_table_1stjar)
    #======================================
    # 1.9 retract arm
    postdeliver_armretract = Arm_Retract('PostDeilver Arm Retract 1stjar', robot)
    children_list[name].append(postdeliver_armretract)
    
    #================================================
    # 2. 2nd and 3rd jars
    #=====================================
    
    for i in range(2,4):
        name = f'jar_{i}'
        children_list[name] = []
        
           
        #======================================
        # i.1 in place rotation
        inPlaceRotate_i = inPlaceRotate(f'inplace rotate jar {i} Pre Grab', robot, 1, 0)
        children_list[name].append(inPlaceRotate_i)
        #======================================
        # i.2 move in reverse
        revMove_i_pre = MoveInReverse(f'reverse move jar {i} Pre Grab', robot, 1)
        children_list[name].append(revMove_i_pre)
        #=======================================
        # i.3 position arm to grab ready
        armGrabpose_i = Arm_Grab_Pose(f'grabreacy arm pose jar {i}', robot)
        children_list[name].append(armGrabpose_i)
        #======================================
        # 1.4 navigate to jar i    
        nav_to_jar_i = Nav2jar(f'navigate to jar {i}', robot, i-1)
        children_list[name].append(nav_to_jar_i)
        #======================================
        # 1.5 grab jar i
        grab_jar_i = GrabJar(f'grab jar {i}', robot)
        children_list[name].append(grab_jar_i)
        #======================================
        # 1.6 move in reverse
        revMove_jar_i = MoveInReverse(f'reverse move jar {i}', robot, 0)
        children_list[name].append(revMove_jar_i)
        #======================================
        # 1.7 retract arm
        postgrab_armretract_jar_i = Arm_Retract(f'PostGrab Arm Retract jar {i}', robot)
        children_list[name].append(postgrab_armretract_jar_i)
        #======================================
        # 1.8 in place rotation
        inPlaceRotate_jar_i = inPlaceRotate(f'inplace rotate jar {i} Post Grab', robot, 0, i-1)
        children_list[name].append(inPlaceRotate_jar_i)
        #======================================
        # 1.9 approaching the drop off location
        dropoff_approach_jar_i = DropOffApproaching(f'approaching jar {i} dropoff', robot, 0, i-1)
        children_list[name].append(dropoff_approach_jar_i)
        #======================================
        # 1.10 drop off jar to table
        dropoff_to_table_jar_i = JarDeliver(f'drop off jar {i} to table', robot)
        children_list[name].append(dropoff_to_table_jar_i)
        # 1.11 retract arm
        postdeliver_armretract_jar_i = Arm_Retract(f'PostDeilver Arm Retract jar {i}', robot)
        children_list[name].append(postdeliver_armretract_jar_i)
        
    #============================ Tree Node Level ===============================
    # 1st Jar Delivery
    i = 1
    name = f'jar_{i}'
    seq_1st_jar = py_trees.composites.Sequence(name = 'seqeunce 1st jar operation', memory = True, 
                                                    children = children_list[name])
    
    # 2nd Jar Delivery
    i = 2
    name = f'jar_{i}'
    seq_2nd_jar = py_trees.composites.Sequence(name = 'seqeunce 2nd jar operation', memory = True, 
                                                    children = children_list[name])
    
    # 3rd Jar Delivery
    i = 3
    name = f'jar_{i}'
    seq_3rd_jar = py_trees.composites.Sequence(name = 'seqeunce 3rd jar operation', memory = True, 
                                                    children = children_list[name])
    
    
    
    #============================= Tree Root Level ================================ 
    root = py_trees.composites.Sequence(name = 'seqeunce root', memory = True, 
                                        children = [seq_1st_jar, 
                                                    seq_2nd_jar,
                                                    seq_3rd_jar])
    bt_tree = py_trees.trees.BehaviourTree(root)
    
    return bt_tree

