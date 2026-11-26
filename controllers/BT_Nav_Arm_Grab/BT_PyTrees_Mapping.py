
import py_trees
import numpy as np
import os

#======== BT Action Classes ===============    
"""
check if map exists
"""    
class MapFileExist(py_trees.behaviour.Behaviour):
    def __init__(self, name, file, robot, logfile):
        super().__init__(name)
        self.file = file
        self.robot = robot
        self.logfile = logfile
        
    
    def update(self):
        if os.path.exists(self.file):
            cspace = np.load(self.file)
            #py_trees.blackboard.Blackboard().set('conv_map', cspace)
            self.robot.save_ext_cmap(cspace)
            print('map found and saved to robot cmap attribute')
            return py_trees.common.Status.SUCCESS
        
        print('map not found; Move to lidar scanning')  
        self.logfile.write('map not found; Move to lidar scanning\n')
        
        return py_trees.common.Status.FAILURE
    
"""
navigating based on given waypoints
"""
class RobotNavigation(py_trees.behaviour.Behaviour):
    def __init__(self, name, robot,   
                 logfile,
                 boardkey_waypoint = 'waypoints',
                 isLidarScan = True):
        """
        robot: webots.controller.Robot() instance
        blackboard_key: str, waypoints key in blackboard
        """
        super().__init__(name)
        self.robot = robot           
        
        self.isLidarScan = isLidarScan #         
        self.boardkey_waypoint = boardkey_waypoint
        self.num_wps = None
        
        self.logfile = logfile  
                

    def initialise(self):   
        if self.isLidarScan:
            # robot point following coordinates for the initial run
            manual_wps = np.array([[0.5, 0.0, 0.02],
                                  [0.7, -1.0, 0.02],
                                  [0.3, -3.1, 0.02],
                                  [-1.5, -3.4, 0.02],
                                  [-1.7, -3.4, 0.02],
                                  [-1.7, -1.5, 0.02],
                                  [-1.6, 0.4, 0.02],
                                  [0.4, 0.1, 0.02]])
            manual_wpsR = manual_wps[::-1]
            stack_wps = np.vstack((manual_wps, manual_wpsR[1:]))        
            py_trees.blackboard.Blackboard().set(self.boardkey_waypoint, stack_wps)
                       
            
        self.waypoints = py_trees.blackboard.Blackboard().get(self.boardkey_waypoint) 
        self.num_wps = len(self.waypoints)
        self.robot.PID_reset() # reset PID parameters AND waypoint index
        self.logfile.write(f"Initialised {self.name} with waypoints: {self.waypoints}; Robot PID reset\n")
            
                       
    def update(self):
        
        #waypoint = self.waypoints[self.wp_ind]          
        keepGoing = self.robot.navigating(self.isLidarScan, self.waypoints, self.num_wps)
        
        if keepGoing:           
          #  print('navigation in process')
            self.logfile.write('navigation in process\n')
            return py_trees.common.Status.RUNNING
        
        probmap = self.robot.prob_map
        np.save('probability_map', probmap)
        self.logfile.write('Probabilyt map created and saved \n')
        return py_trees.common.Status.SUCCESS
    
"""
create cspace map based on given probability map
"""
class MapCreation(py_trees.behaviour.Behaviour):
    def __init__(self, name, robot, buildMap, logfile):
        """
        buildMap = MapBuilder(probMap = py_trees.blackboard.Blackboard().get('prob_map'))
        define this in main block

        """
        super().__init__(name)
        self.robot = robot
        self.build_map = buildMap   
        
        self.logfile = logfile
                    
    def update(self):
        BT_condition, cmap = self.build_map.create_map(self.robot.prob_map)
        if BT_condition:
            self.robot.save_ext_cmap(cmap)
            print('cspace map created and saved to robot cmap attribute')
            self.logfile.write('cspace map created and saved to robot cmap attribute')
            return py_trees.common.Status.SUCCESS
        
        print('map creation failed')
        return py_trees.common.Status.FAILURE
        

        
#======== Arm Safe Positions ===============    
"""
Position Arm to initial navigation positions
"""    
class Arm_Init_Pose(py_trees.behaviour.Behaviour):
    def __init__(self, name, robot):
        """
        robot: webots.controller.Supervisor() instance
        
        """
        super().__init__(name)
        self.robot = robot 
        
        self.rb_joints = robot.robot_joints_mapping           
                    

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
def Create_BeTree(filePath, robot, mapBuilder, boardkey_wpoint, logfile) -> py_trees.behaviour.Behaviour:
    """
    filePath : str
        map path.
    robot : webots.controller.supervisor()
        webots supervisor object.
    mapbuilder: TYPE MapBuilder() instance
    
    GetPaths: list of instances for getting paths from start to target    

    """
        
    #================== Base Leaf Nodes =======================
    Action_Arm_init = Arm_Init_Pose('Arm initial position', robot)
    
    check_map_exist = MapFileExist(name = 'check if map exist', file = filePath, robot = robot, logfile = logfile)
    rb_init_nav = RobotNavigation(name = 'robot initial navigation', robot = robot, 
                                  logfile = logfile,
                                  boardkey_waypoint = boardkey_wpoint, isLidarScan = True)
    create_cspace = MapCreation('build cspace', robot, mapBuilder, logfile)
    
  
    #================== Decorator Nodes =================
    decor_init_nav = RunUntilSuccess(name = 'decor run initial navigation', child = rb_init_nav)
   
    #============================ Tree Node Level ===============================
    #================== 1. Left Tree Branch ==============
    #==== ==============
    #==== Level 1: sequence node for init navigation and cspace map creation ====
    
    seq_init_mapping = py_trees.composites.Sequence(name = 'seqeunce initial mapping', memory = True, 
                                                    children = [decor_init_nav, create_cspace])
    
    #==== Level 2: selection node for initial file checking and cspace mapping ====
    sel_init_mapping = py_trees.composites.Selector(name = 'selector initial mapping', memory = True, 
                                                    children = [check_map_exist, seq_init_mapping])
    
   
       
    #============================= Tree Root Level ================================ 
    root = py_trees.composites.Sequence(name = 'seqeunce root', memory = True, 
                                        children = [Action_Arm_init, 
                                                    sel_init_mapping] 
                                                    )
    bt_tree = py_trees.trees.BehaviourTree(root)
    
    return bt_tree

