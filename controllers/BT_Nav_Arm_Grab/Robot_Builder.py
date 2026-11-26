# -*- coding: utf-8 -*-
"""
Created on Mon August 11 2025

@author: WaChen
"""

#=======================================================

from controller import Supervisor
import numpy as np
import matplotlib.pyplot as plt

class RobotControl():
    def __init__(self, robot, config):
        """
        robot: a webots supervisor object
        
        north2global: Compass North direction to Global X axis angle in degree
        
        rb_xaxis: robot local x vector 
        """
        
        self.robot = robot
        self.self_node = robot.getSelf()
        self.left_motor = robot.getDevice('wheel_left_joint')
        self.right_motor = robot.getDevice('wheel_right_joint')
        self.timestep = int(self.robot.getBasicTimeStep())
        
       
        #================
        # PID parameters and variables
        #================
        self.Kpid_mapping = config['Kpid_mapping']
        self.e_sum = np.zeros((2,2))
        self.e_prev = np.zeros((2,2)) 
        self.e_cur = np.zeros((2,2))
        self.wp_ind = 0
        self.Kpid = config['Kpid']
        self.Kpid_nav = config['Kpid_nav']
        
     #===================================
     # Mapping Related Parameters
     #===================================
        self.dist_thres = config['dist_thres_mapping']
        #=================
        # Probability Map
        #=================
        self._prob_map = None
        self.prob_inc = config['prob_inc_mapping']
        #=================
        # CSpace map
        #=================
        self._cmap = None   
        #=================
        # Joint
        #=================
        self.joint_pose_mapping = config['joint_pose_mapping']
        self.joint_pose_init = config['joint_pose_init']
        self.joint_pose_ready = config['joint_pose_ready']
        self.joint_init_keys = config['joint_init_keys'] 
        self.joint_ready_keys = config['joint_ready_keys']
        
        self.robot_joints_carry = config['robot_joints_carry']     
        self.robot_joints_deliver = config['robot_joints_deliver']
        
        self.JC = config['JC']
        self.headjointnames = config['head_joints']
        
        #=========================
        # Enviornment Settings (kitchen)
        #==========================
        self.target_jars = config['target_jars']
        self.robot_base = config['robot_base']
        self.rb_x_in_base = config['rb_x_in_base']
        self.north2gx = config['north2gx']
        self.rb_xaxis = config['rb_xaxis']        
        self.max_speed = config['maxspeed']
        self.translation_field = None
        #================================
        # Counter parameters used in joint control
        self.headdirect = 1 
        self.joint_ind = 0
        self.arm_pose_state = 0
        
        #===================================
        # Tolerances and target values
        self.ikpy_front_arm = config['ikpy_front_arm'][0]
        self.ikpy_front_arm[0] += config['ikpy_front_arm'][1][0]
        self.ikpy_front_arm[1] += config['ikpy_front_arm'][1][1]
        self.gripfroce_para = config['gripforce_para']
        self.dist_change_arm_pose = config['tolerances']['armposechange_dist']
        self.moving2jar_stop = config['moving2jar_para']
        self.armjoint_tol = config['tolerances']['armjoint_tol']
        self.rotateAngular_tol = config['tolerances']['angular_tol']
        self.headswing_tol = config['headjoint_para']['headswing_tol']
        self.headswing_vel = config['headjoint_para']['headswing_vel']
        self.headsearch_vel = config['headjoint_para']['headsearch_vel']
        self.backwardmove_tol = config['tolerances']['backwardmove_tol']
        self.droplocation_tol = config['tolerances']['droplocation_tol']
        self.obstacle_safedist = config['ObstacleAvoid_para']['safe_dist']
        self.obstacle_turnspeed = config['ObstacleAvoid_para']['turn_speed']
        self.delivery_goal = config['delivery_goal']
                
        #===========================
        # GPS and Compass
        #===========================
        self.gps = self.robot.getDevice('gps')        
        self.compass = self.robot.getDevice('compass')        
        #=================================
        # Lidar sensor
        #=================================
        self.lidar = self.robot.getDevice('Hokuyo URG-04LX-UG01')
        self.angles = np.linspace(np.pi/2, -np.pi/2, 500) # 500 lidar range beams
        #angles = np.linspace(np.pi*5.0/180, -np.pi*5.0/180, 15)
        #-----------------------------------------------
        self.lidar_x0 = 0.202 # lidar position adjustment
        self.lidar_y0 = 0.0
        #=========================
        # display node
        #=========================
        self.display = self.robot.getDevice('display')     
        #===============
        # Display position data
        #==============
        self.disp_x0w = - 2.15 # display origin x, y in world system
        self.disp_y0w = 1.65
        self.map_xy = [0, 4.3, 0, 5.5] # display left, right, top and bottom boundary position

    
    def config_arm_joint(self):
        
        self.robot_joints_mapping = {k:v for k, v in zip(self.joint_init_keys, self.joint_pose_mapping)}
        
        self.robot_joints_init = {k:v for k, v in zip(self.joint_init_keys, self.joint_pose_init)}

        self.robot_joints_ready = {k:v for k, v in zip(self.joint_ready_keys, self.joint_pose_ready)}

        self.robot_joints_retract = {k:v for i, (k, v) in enumerate(zip(self.joint_init_keys, self.joint_pose_init)) if i<= 9}
        
        # carry and deliver are already assigned in __init__() method
        
        self.joint_motors = {}
        for jm in self.robot_joints_init.keys():
            self.joint_motors[jm] = self.robot.getDevice(jm)
            
        self.head_joint_motors = {}
        for jm in self.headjointnames:
           self.head_joint_motors[jm] = self.robot.getDevice(jm)
        
        self.encoders = self.create_sensor_encoder(self.robot_joints_init)
        self.camera_encoders = self.create_sensor_encoder(self.headjointnames)
        
        #==========================================
        # create references to a list of joints
        #==========================================
        self.head_joint = [self.head_joint_motors['head_1_joint'], self.head_joint_motors['head_2_joint']]
        self.head_joint_sensor = [self.camera_encoders['head_1_joint'], self.camera_encoders['head_2_joint']]
        self.gripper_joint = [self.joint_motors['gripper_left_finger_joint'], self.joint_motors['gripper_right_finger_joint']]
          
        self.gripper_pose = [self.JC['gripper_left_finger_joint'], self.JC['gripper_right_finger_joint']]

        self.gripper_joint_sensor =  [self.encoders['gripper_left_finger_joint'], self.encoders['gripper_right_finger_joint']]
        #===========================================
        self.camera = self.robot.getDevice('camera')
        self.camera.enable(self.timestep)
        self.camera.recognitionEnable(self.timestep)
    
    
    def enable_sensor(self):
        self.gps.enable(self.timestep)
        self.compass.enable(self.timestep)
        self.enable_lidar()        
        self.minRange = self.lidar.getMinRange()       
        self.joint_motors['gripper_left_finger_joint'].enableForceFeedback(self.timestep)
        self.joint_motors['gripper_right_finger_joint'].enableForceFeedback(self.timestep)

    def disable_lidar(self):
        self.lidar.disable()         
    
    def enable_lidar(self):
        self.lidar.enable(self.timestep)
        self.lidar.enablePointCloud()
        
    def para_initialise(self):        
               
        self.left_motor.setPosition(float('inf'))
        self.right_motor.setPosition(float('inf'))
        #====================
        # display nodes
        #====================
        width = self.display.getWidth()
        height = self.display.getHeight()
        self.display.setColor(0x000000)    # set the plot color black
        self.display.fillRectangle(0, 0, width, height) # fill the rectangle window with black color. This is to referesh the window plot
        self.display.setColor(0xFFFFFF)
        self._prob_map = np.zeros((height, width))
        #======================
        # waypoint marker object initialized
        #======================
        self.marker_init()
        # root_node = self.robot.getRoot()
        # children_field = root_node.getField('children')
        # marker_placeholder = [0,0,0]
        # ball_node_string = f""" 
        # DEF marker Ball {{
        #     translation {marker_placeholder[0]} {marker_placeholder[1]} {marker_placeholder[2]}
        #     radius 0.04
        #     color 1.0 1.0 1.0
        #     }}
        # """
        # children_field.importMFNodeFromString(-1, ball_node_string)
        # self.marker_node = self.robot.getFromDef('marker')
        # self.translation_field =  self.marker_node.getField('translation')       
              
           
    def PID_reset(self):
        self.e_sum = np.zeros((2,2))
        self.e_prev = np.zeros((2,2)) 
        self.e_cur = np.zeros((2,2))
        self.wp_ind = 0
        
    def PID_update(self):
        self.e_prev = self.e_cur.copy()
        
    def save_ext_cmap(self, cspace):
        self._cmap = cspace
    
    def stop_rolling(self):
        self.left_motor.setVelocity(0.0)
        self.right_motor.setVelocity(0.0)  
    
    def jt_index_reset(self):
        self.joint_ind = 0 # reset
        
           
    @property 
    def prob_map(self):
        """
        This decoration method is to dynamically obtain self._prob_map after it is updated in program running

        """
        return self._prob_map
    
    @property 
    def cmap(self):
        """
        This decoration method is to dynamically obtain self._cmap after it is updated in program running
        otherwise, other program will ONLY use the old cmap attribute in program execution
        
        """
        return self._cmap
    
#=========================================================================================================    
    #==========================================================================
    #========================================================================
    def navigating(self, isLidarScan, waypoints, num_wps):
        # Initial lidar scan navigation
        """
        waypoints: a numpy array storing way points, rows: waypoint index, columns: 3 coordinates of way points in world system

        """        
                
     #   self.disable_lidar()
        
        #====================================
        waypoint = waypoints[self.wp_ind]
        
        #===========================
        # 1. Set Marker Location
        self.translation_field.setSFVec3f(waypoint.tolist())
        
                       
        #==================================================== 
        # 2. Using GPS to get Robot and Marker Postion Vectors and Distances      
        
        pos_robot = np.array(self.gps.getValues())[:2]
        pos_marker = waypoint[:2] 
        rb_to_marker = pos_marker - pos_robot
        rho = np.linalg.norm(rb_to_marker)            
        dest_unitvector = rb_to_marker / rho
        
        #==================================================
        # 2.1 check if the robot already reached the goal (last waypoint)
        if (rho <= self.dist_thres) and (self.wp_ind == int(num_wps - 1)):
                # reach the goal (last waypoint)
                self.stop_rolling()
                return False
        
        #==================================================
        # 3. Using compass to get Robot X-axis orientation
        theta_rb2global = self.heading_to_global(self.compass.getValues(), self.north2gx) # 90 is the angle between North and global X
        transform_matrix = self.coord_rotation_matrix(theta_rb2global)
        robot_xaxis = np.matmul(transform_matrix, self.rb_xaxis)
        
        #===========================================================
        # 4. Calculate translation and orentation error
        self.error_Cal(robot_xaxis, dest_unitvector, rho, self.e_cur, self.e_sum)
        
        #===========================================================
        # 5. Get the left and right wheels speed gains based on errors
        spd_left, spd_right = self.PID_Cal(self.Kpid_mapping, self.e_cur, self.e_sum, self.e_prev, self.timestep/1000)
        
        spd_left = (min(spd_left, self.max_speed) if spd_left >0 else max(spd_left, - self.max_speed))
        spd_right = (min(spd_right, self.max_speed) if spd_right >0 else max(spd_right, - self.max_speed))
        
        #=====================================
        # 6. assign velocity to motors           
        self.left_motor.setVelocity(spd_left)
        self.right_motor.setVelocity(spd_right)
        
        
        #=============== if this is a lindar scan round =================
        if isLidarScan:
    #        self.enable_lidar()
            #====================================
            # 7. Get Lidar Range 
            ranges = np.array(self.lidar.getRangeImage())
            ranges[np.isnan(ranges)] = self.minRange
            ranges[np.isinf(ranges)] = self.minRange
        
            #======================================
            # 8. Map obstacle range readings to the positions in global frame
            p_wd = np.array([pos_robot[0], pos_robot[1], 0.0])
            PC_in_global = self.point_cloud_mapping(ranges, self.angles, theta_rb2global, p_wd, self.lidar_x0, self.lidar_y0) 
        
            #======================================
            # 9. Probability mapping to display obstacles in display node
            self.probability_map(self.display, self._prob_map, PC_in_global, 
                                 self.disp_x0w, self.disp_y0w, p_wd[0], p_wd[1], self.map_xy, prob_inc = self.prob_inc)
        
        #======================================
        # 10. update PID array        
        self.PID_update()
        #=====================================
                     
        #============================
        # 11. check if robot reach next waypoint 
        if rho <= self.dist_thres:
            self.wp_ind += 1
            ##
            ## Below were left out by the original version. It didn't affect the solution that much, 
            ## however, it is supposed to be included to reset the integral sum of error after reaching each way point
            self.e_sum = np.zeros((2,2))
            self.e_prev = np.zeros((2,2))             
            
        return True
    
        
#==========================================================================================
    def navigate_arm_to_jar(self, ithjar):
        
        camera_transf_para = self.get_forward_kinematics(self.camera_encoders, self.headjointnames)
        
        jartarget = self.target_jars[ithjar]
        
        obj_pose = self.head_search(self.head_joint, self.head_joint_sensor, self.camera, jartarget)
        
        if obj_pose is not None:
            
            object_target = np.array(obj_pose)        
            obj_in_rbbase, transf_mtr = self.transform_n2m(object_target, camera_transf_para)  
            
            jar_grab = self.moving2jar(self.rb_x_in_base, obj_in_rbbase, self.robot_base, self.e_cur, self.e_sum, self.e_prev, 
                                  self.Kpid, self.max_speed, self.timestep/1000, self.left_motor, self.right_motor, self.ikpy_front_arm) 
        
        else:
            
            # Stop robot if object lost to prevent drifting
            self.stop_rolling()
            jar_grab = False
            print("Object lost: stopping robot")
            
    
        
        if jar_grab:
            
            self.stop_rolling()
            
            if self.pause_move(200, self.timestep):
                
                self.PID_reset()
                
                return True
               
        
            
        return False
        

#==========================================================================================
    def navigate_inPlace_move(self, pose_ind, ith_row):
        
        goal_pos = self.delivery_goal[pose_ind][ith_row]
        
        self.translation_field.setSFVec3f(goal_pos.tolist())
        
                
        pos_robot, robot_xaxis = self.obtain_robot_position()
        
        align = self.inPlace_Rotate(pos_robot, robot_xaxis, self.e_cur, self.e_sum, self.e_prev, goal_pos, self.Kpid_nav, self.max_speed, 
                                    self.timestep, self.rotateAngular_tol, self.left_motor, self.right_motor)
        
        if align:
            return True
        
        return False
    
    
    def navigate_approaching_drop(self, pose_ind, ith_row):
        
        goal_pos = self.delivery_goal[pose_ind][ith_row]
        
        self.translation_field.setSFVec3f(goal_pos.tolist())
        
        pos_robot, robot_xaxis = self.obtain_robot_position()
        
        align = self.moving2drop(pos_robot, robot_xaxis, self.e_cur, self.e_sum, self.e_prev, goal_pos, self.Kpid_nav, self.max_speed,
                                 self.timestep, self.droplocation_tol, self.left_motor, self.right_motor)
        
        if align:
            return True
        
        return False
    
        
    def obtain_robot_position(self):
        
        theta_rb2global = self.heading_to_global(self.compass.getValues(), self.north2gx) # 90 is the angle between North and global X
        transform_matrix = self.coord_rotation_matrix(theta_rb2global)
                
        robot_xaxis = np.matmul(transform_matrix, self.rb_xaxis)
        
        pos_robot = np.array(self.gps.getValues())[:2]        
        
        
        return pos_robot, robot_xaxis
#==========================================================================================        


#==========================================================================================  
#==========================================================================================        
    # Find the theta from robot x-axis to global x-axis
    def heading_to_global(self, north_vector, theta_north2globalX):
        """
        theta_north2globalX: angle in degrees between compass north to global X
        north_vector: compass returns north vector in robot local coordinates
        """
        theta_rb = np.arctan2(north_vector[1], north_vector[0])
        theta_rb_deg = theta_rb / np.pi * 180
        theta_rbX2globalX = theta_rb_deg - theta_north2globalX # positive counter clockwise, negative clockwise
        
        theta_rbX2globalX = theta_rbX2globalX / 180 * np.pi 
        
        return theta_rbX2globalX
    
    # 2D matrix rotation    
    def coord_rotation_matrix(self, theta):
        """ 
        theta: in rad
        NOTE: This is a coordinate rotation matrix
        
        """
        return np.array([[np.cos(theta), np.sin(theta)],
                         [-np.sin(theta), np.cos(theta)]])
    
    # Calculate the errors of distance and orientation
    def error_Cal(self, robot_vector, dest_vector, rho, e_cur, e_sum):
        """
        both vectors are unit vectors
    
        """
        #=======================    
        dot_prod = np.dot(robot_vector, dest_vector)
        cross_prod_k = robot_vector[0]*dest_vector[1] - robot_vector[1]*dest_vector[0]
        
        dot_prod_clamp = np.clip(dot_prod, -1.0, 1.0)
        alpha = np.arccos(dot_prod_clamp) # range from 0 to pi; will need cross product item k to know the direction
        
        if cross_prod_k < 0: 
            # clockwise angle: the left speed gains, right wheel speed reduces
            alpha = -alpha
            
        e_cur[0,0] = alpha # right motor
        e_cur[0,1] = rho
        e_cur[1,0] = -alpha # left motor
        e_cur[1,1] = rho 
        
        for j in range(2):
            e_sum[j,0] += e_cur[j,0]
            e_sum[j,1] += e_cur[j,1]
         
        #print(theta, dot_prod, cross_prod_k, speed_left, speed_right)
        if np.isnan(alpha):
            print(f'vector = {robot_vector, dest_vector}')
            
        return None
        
    # PID control to calculate wheel speed gains based on orientation and distance errors    
    def PID_Cal(self, Kpid, e_cur, e_sum, e_prev, dt):
        """
        Kpid: 2x3 array for Kp, Ki, Kd of angle and distance errors
        e_cur: (2,2) current error for angle and distance; rows are each motor
        e_sum: (2,2) for sum of error of angle and distance; rows are each motor
        e_prev: (2,2) for previous error of angle and distance; rows are each motor
        
        dt: time increment in "s"
        """
        
        speed_wh = []
        # speed_wh[0] Right Wheel
        # speed_wh[1] Left Wheel
        
        # ===========================
        for j in range(len(Kpid)): 
            # j=0 for right motor, j = 1 for left motor
        
            # angle term
            alpha = e_cur[j,0]
            e_sum[j,0] += alpha
            ei_alpha = e_sum[j,0] * dt
            ed_alpha = (alpha - e_prev[j,0]) / dt
            
            # distance term
            rho = e_cur[j,1]
            e_sum[j,1] += rho
            ei_rho = e_sum[j,1] * dt
            ed_rho = (rho - e_prev[j,1]) / dt
        
            angle_gain = alpha * Kpid[0,0] + ei_alpha * Kpid[0,1] + ed_alpha * Kpid[0,2]
            dist_gain = rho * Kpid[1,0] + ei_rho * Kpid[1,1] + ed_rho * Kpid[1,2]
            
            speed_j = angle_gain + dist_gain
            
            speed_wh.append(speed_j)
            
        speed_right = speed_wh[0]
        speed_left = speed_wh[1]
        
       # print(speed_left, speed_right, c0, c1, next_stat)
                
        return speed_left, speed_right
    
    
    #*****************************************************
    # homogeneous transformation matrix
    def homogeneous_transform(self, theta, p_wd):
        """
        theta: theta from world system to robot system. Positive for counter clockwise from gb to rb system
        (NOTE: this is on robotic convention. we project vector from rb system to global system, but we 
         use theta from global system to rb system. but in continuum mechanics, we use theta from frame 1 to 2 when we 
         project vector from 1 to 2)
        
        p_wd: robot position in global system, (3,)
        
        Return: homogeneous transformation matrix
    
        """
        
        cs = np.cos(theta)
        ss = np.sin(theta)
        p_x = p_wd[0]
        p_y = p_wd[1]
        p_z = p_wd[2]
        
           
        hm_transform = np.array([[cs, -ss,  0,  p_x],
                                 [ss,  cs,  0,  p_y],
                                 [0,   0,   1,  p_z],
                                 [0,   0,   0,    1]])
        
        return hm_transform
    
    # map lidar ranges to global coordinates for obstacles
    def point_cloud_mapping(self, ranges, angles, theta_w, p_wd, lidar_x0, lidar_y0):
        """
        Parameters
        ----------
        ranges : laser range distance. (360,) 1D np array
        angles : laser pointer angle.
        theta_w : robot x axis to global x-axis (note: need to add "-" when passing to homogenous transform function)
        p_wd: robot position in global system, (3,)
    
        Returns
        -------
        array_global 
    
        """
        
        range_array = np.array(ranges) # (500,) ensure it is a np array
        angles_array = np.array(angles) # (500,)
        xr = range_array * np.cos(angles_array)
        xr = xr + lidar_x0
        yr = range_array * np.sin(angles_array)
        yr = yr + lidar_y0
        
        array_R_homo = np.array([xr, 
                                 yr, 
                                 np.zeros((len(xr),)), 
                                 np.ones((len(xr),))
                                 ])
        
        transform_array =  self.homogeneous_transform(-theta_w, p_wd)      # 4 x 4
        
        
        point_cloud_in_world = np.matmul(transform_array, array_R_homo)  # 4 x 500
        
        return point_cloud_in_world.T # transpose to 500x4
         
    
    #====================================
    # Calculate probability map and plot cloud points on pixel display node
    def probability_map(self, node_display, probab_map, pc_in_world, x0w, y0w, car_xw, car_yw, pixel_xy, prob_inc = 0.05):
        """
        x0w: world x of pixel square origin
        y0w: world y of pixel square origin
        """
        width = node_display.getWidth()
        height = node_display.getHeight()
        node_display.setColor(0xFFFFFF) # set the plot color white (for later point cloud)
        
        # xmin, ymin, xmax, ymax in pixel coordinates
        x_min = pixel_xy[0]
        x_max = pixel_xy[1]
        y_min = pixel_xy[2]
        y_max = pixel_xy[3]
    
        for row in range(len(pc_in_world)):
            xi_w = pc_in_world[row, 0]
            yi_w = pc_in_world[row, 1]
            # convert coord in world systme to pixel display square
            xi_w = xi_w - x0w
            yi_w = y0w - yi_w
          
            xi_pixel = int((width-1) * (xi_w - x_min) / (x_max - x_min))
            yi_pixel = int((height-1) * (yi_w - y_min) / (y_max - y_min))
    
            j = max(0, min((width - 1), xi_pixel))
            i = max(0, min((height - 1), yi_pixel))  
            # NOTE: index of row is y coordinate, index of column of array is x coordinate
    
            probab_map[i,j] += prob_inc
            
            color_encode = int(min(1, probab_map[i,j]) * 255)
            color_hex = (color_encode << 16)|(color_encode << 8)|color_encode
            node_display.setColor(color_hex)
            node_display.drawPixel(j, i)   # NOTE: i is row (y coordinate), j is column (x coordinate)
        
        #============================================
        node_display.setColor(0xFF0000)
        car_xw = car_xw - x0w
        car_yw = y0w - car_yw
        carx_pixel = int((width-1) * (car_xw - x_min) / (x_max - x_min))
        cary_pixel = int((height-1) * (car_yw - y_min) / (y_max - y_min))
        i = max(0, min((width - 1), carx_pixel))
        j = max(0, min((height - 1), cary_pixel))
        node_display.drawPixel(i, j)   
       
           
        return None
    

#=======================================
#            Utility methods
#=======================================
    def create_sensor_encoder(self, joint_dict):
                
        encoders = {}

        for jname in joint_dict:
                        
            jsname = jname + '_sensor'
            
            if jname.startswith('gripper'):                
                if 'left' in jname:
                    part = jname.split('left')
                    jsname = part[0] + 'left_sensor' + part[1]                    
                elif 'right' in jname:
                    part = jname.split('right')
                    jsname = part[0] + 'right_sensor' + part[1]
            
            encoders[jname] = self.robot.getDevice(jsname)
            encoders[jname].enable(self.timestep)
            
        return encoders


    def get_forward_kinematics(self, camera_encoders, headjointnames):
        
        camera_transf_para = [[0, 0, -0.054, 0, 0.193], # Torso link offset
                              [0, 0,  0,     0, 0.6 + camera_encoders[headjointnames[0]].getValue() ],    # Torso lift joint + link 
                              [2, np.rad2deg(camera_encoders[headjointnames[1]].getValue()), 0.182, 0, 0],  # head_1_joint + link, functional turning neck
                              [1, - np.rad2deg(camera_encoders[headjointnames[2]].getValue()), 0, 0, 0], # head_2_joint, functional tilting
                             ## NOTE the above adds a "-" sign to the sensor reading. Reason: The robot defines the rotation axis 0, -1, 0. 
                             ## a positive angle rotate around negative y axis of the previous system. so we need to add this "-" sign to the sensor reading
                             ## to reflect the true rotated angle
                              [0, 90, 0.005, 0, 0.098], # head_2 end link (the head). It is initially rotated by 90 deg and offsets (not functionally rotated by 90)
                              [0, 0,  0.107, 0.0802, 0],
                              [0, -90, 0,    0,      0]]
       
        return camera_transf_para[::-1]  # reverse to the sequence from end effector to base
    
            
    def marker_init(self):
        
        root_node = self.robot.getRoot()
        children_field = root_node.getField('children')

        # ball_node_string = f""" 
        # DEF marker Ball {{
        #     translation {0} {0} {0}
        #     rotation {0} {0} {1} {0}
        #     radius 0.04
        #     color 1.0 1.0 1.0
        #     }}
        # """
        
        ## Let's use a shape instead of a physical ball
        
        marker_node_string = f"""
        DEF marker Transform {{
            translation {0} {0} {0}
            rotation {0} {0} {1} {0}
            children [
                Shape {{
                    appearance Appearance {{
                        material Material {{
                            diffuseColor 1.0 1.0 1.0
                            }}
                        }}
                    geometry Sphere {{
                        radius 0.04
                        }}
                    }}
                ]
            }}
        """
        children_field.importMFNodeFromString(-1, marker_node_string)

        marker_node = self.robot.getFromDef('marker')
        self.translation_field = marker_node.getField('translation')
       

#=======================================================================================
#           Functional Methods for Robotic Arm Grabbing / dropping Objects
#=======================================================================================    
    def transform_n2m(self, vector_n, transform_para, endtobase = True):
        """
        This function is to build transformation matrix from frame n to m in a provided sequence
        T_transform = T01 * T12 * ... * T(n-1)(n)
        vector_n: vector in frame n
        
        transform_para: nested list (n x 5): each element: [i, theata, xd, yd, zd]
                        theta : rotation angle from frame j-1 to j, but NOTE we are doing transformation from j to j-1 
                        i: rotation axis
                        
                        First row is the para from frame n to n-1

        xd, yd, zd: offset of the axis
                   
        NOTE: DH robotic convention on theta: theta is frome frame j-1 to j when doing transforming from j to j-1.
        theta: in degrees

        """
        
        T = np.eye(4, dtype = np.float32)
        vector_n4 = np.append(vector_n, 1.0)    
        
        
        for i in range(len(transform_para)):
            # Create a dictionary to hold the matrix for each axis rotation
            theta = transform_para[i][1] / 180.0 * np.pi
            cs = np.cos(theta)
            sn = np.sin(theta)    
            T2d_All = {
                            0: np.array([[1,  0,     0],
                                         [0,  cs,  -sn],
                                         [0,  sn,   cs]]),
                            
                            1: np.array([[cs,  0,   sn],
                                         [0,   1,    0],
                                         [-sn,  0,  cs]]),
                            
                            2: np.array([[cs, -sn,   0],
                                         [sn,  cs,   0],
                                         [0,    0,  1]])
                            }
            
            xd = transform_para[i][2]
            yd = transform_para[i][3]
            zd = transform_para[i][4]
            # T_ij: T from frame i to j
            iaxis = transform_para[i][0]
            T2d = T2d_All[iaxis]
            
            T_ij = np.vstack((T2d, np.array([0,0,0])))
            T_ij = np.hstack((T_ij, np.expand_dims(np.array([xd, yd, zd, 1]), axis = 1)))
                    
            # T_ij = np.array([[np.cos(theta), -np.sin(theta), 0,  xd],
            #                  [np.sin(theta),  np.cos(theta), 0,  yd],
            #                  [0,               0,            1,  zd],
            #                  [0,               0,            0,   1]])
            T = np.matmul(T_ij, T)
            
      
        if not endtobase:
            vector_basetoend = np.linalg.inv(T)@vector_n4
            return vector_basetoend[:3]
            
        vector_m = np.matmul(T, vector_n4)     
        
        return vector_m[:3], T

 
        
    def head_on_target(self, target_pose, head_joint, head_joint_sensor):
        """
        target_pose: in camera coordiante system
        head_joint: list of neck and head joints

        """
        head_pose = head_joint_sensor[0].getValue()
        neck_pose = head_joint_sensor[1].getValue()
        
        y_angle_error = np.arctan(target_pose[1] / target_pose[0]) 
        z_angle_error = np.arctan(target_pose[2] / target_pose[0])
        new_pose_head = head_pose + y_angle_error 
        new_pose_neck = neck_pose + z_angle_error
        
        # print(f'z_angle_error, {z_angle_error}, y_angle_error, {y_angle_error}')
        # print(f'new neck pose, {new_pose_neck}, new head pose, {new_pose_head}')
        
        # Set high velocity for fast tracking (30 deg/s)
        tracking_velocity = self.headswing_vel 
        head_joint[0].setVelocity(tracking_velocity)
        head_joint[1].setVelocity(tracking_velocity)  # Set for neck too
        '''
        The reason to specify velocity before position setting is that
        the head will inheritate the slow velocity during searching in next step position setting,
        this will cause problem for object loss 
        '''
        
        head_joint[0].setPosition(new_pose_head)
        head_joint[1].setPosition(new_pose_neck)
        
        
        
    def head_search(self, head_joint, head_joint_sensor, cam, target_obj):
        """
        head_joint: (2,), head_joint[0]: head, head_joint[1]: neck
        head_joint_sensor: (2,), head sensor and neck sensor
        
        """
        tol = self.headswing_tol
        min_limit = head_joint[0].getMinPosition()
        max_limit = head_joint[0].getMaxPosition()
        min_limit = max(-np.deg2rad(90), min_limit)
        max_limit = min(np.deg2rad(90), max_limit)
        head_pose = head_joint_sensor[0].getValue()
        neck_pose = head_joint_sensor[1].getValue()
        head_velocity = self.headsearch_vel
        
        objs_in_cam = cam.getRecognitionObjects()
        
        for obj in objs_in_cam:
           # print(obj.getModel(), obj.getId())
            
            if obj.getModel() == target_obj:
                
                obj_pose = list(obj.getPosition())
                
                self.head_on_target(obj_pose, head_joint, head_joint_sensor)            
                           
                return obj_pose
         
       
        head_joint[0].setPosition(float('inf'))
            
        if any([abs(head_pose- min_limit) < tol, abs(head_pose - max_limit) < tol]):
            self.headdirect = -1 * self.headdirect
                
        head_velocity = self.headdirect*head_velocity
        
        head_joint[0].setVelocity(head_velocity)
          #  head_joint.setPosition(np.deg2rad(10.0))
          
                       
        return None
       
       
      
                

    def grab_object(self, gripper_motor, gripper_pose, pose_sensor):
        
        force_target = self.gripfroce_para[0]
        force_tol = self.gripfroce_para[1] 
        P_factor = self.gripfroce_para[2]
        
        left_gripper = gripper_motor[0]
        right_gripper = gripper_motor[1]
        force_left = left_gripper.getForceFeedback()
        force_right = right_gripper.getForceFeedback()
      #  print(force_left, force_right, pose_sensor[0].getValue(), pose_sensor[1].getValue())
        
        if all([abs(force_left - force_target) <= force_tol, 
                 abs(force_right - force_target) <= force_tol]):
            
            return True
        
        el =  force_target - force_left
        er =  force_target - force_right
        lp = pose_sensor[0].getValue() + P_factor * el
        rp = pose_sensor[1].getValue() + P_factor * er
       
        new_position = 0.5* (lp + rp)
        left_gripper.setPosition(min(new_position, gripper_pose[0][1]))
        right_gripper.setPosition(min(new_position, gripper_pose[1][1]))
        
        return False



    def moving2jar(self, rb_x_in_base, obj_in_rbbase, robot_base, 
                   e_cur, e_sum, e_prev, Kpid, max_speed, timestep, left_motor, right_motor, ikpy_gripper):
               
        y_tol = 0.02          
        object_to_bot = obj_in_rbbase - robot_base
        rho = np.linalg.norm(object_to_bot) 
        object_to_bot_unit = object_to_bot / rho 
        
        self.error_Cal(rb_x_in_base, object_to_bot_unit, rho, e_cur, e_sum)
        
        spd_left, spd_right = self.PID_Cal(Kpid, e_cur, e_sum, e_prev, timestep)    
       
                
        spd_left = (min(spd_left, max_speed) if spd_left >0 else max(spd_left, - max_speed))
        spd_right = (min(spd_right, max_speed) if spd_right >0 else max(spd_right, - max_speed))
        
        left_motor.setVelocity(spd_left)
        right_motor.setVelocity(spd_right)
       
        dist_gripper2jar = np.linalg.norm(obj_in_rbbase - ikpy_gripper)
        delta_y = abs(obj_in_rbbase[1]-ikpy_gripper[1])
        
        self.PID_update()    
          
        if all([dist_gripper2jar <= self.moving2jar_stop, delta_y <= y_tol]):        
            return True
        elif all([dist_gripper2jar <= self.moving2jar_stop, delta_y > y_tol]):
            left_vel = - 3.0
            right_vel = - 3.0
            left_motor.setVelocity(left_vel)
            right_motor.setVelocity(right_vel)            
            self.pause_move(250, int(timestep*1000)) 
            
        return False


    def move_arm(self, joint_position, joint_encoders, arm_motors, wheel_motors):
        tol = self.armjoint_tol
        keylist = list(joint_position.keys())
        left_motor = wheel_motors[0]
        right_motor = wheel_motors[1]
        if self.joint_ind <= len(keylist) - 1:
            # left_motor.setPosition(0)
            # right_motor.setPosition(0)
            key = keylist[self.joint_ind]
            joint_motor = arm_motors[key]
            joint_motor.setPosition(joint_position[key])
            error = np.square(joint_encoders[key].getValue() - joint_position[key])
            if error <= tol:
                self.joint_ind += 1
                
            return False       
        
        return True


    def retract_arm(self, joint_position, joint_encoders, arm_motors, wheel_motors):
        tol = self.armjoint_tol
        n = len(joint_position)
        left_motor = wheel_motors[0]
        right_motor = wheel_motors[1]
        if self.joint_ind <= n - 1:
            
            key = list(joint_position[self.joint_ind].keys())[0]
            joint_motor = arm_motors[key]
            joint_motor.setPosition(joint_position[self.joint_ind][key])
            error = np.square(joint_encoders[key].getValue() - joint_position[self.joint_ind][key])
            if error <= tol:
                self.joint_ind += 1
            
            return False
                
        return True



    def deliver_obj(self, joint_position, joint_encoders, arm_motors, gripper_motor, gripper_pose, gripper_sensor, tstep):
        tol = self.armjoint_tol    
        n = len(joint_position)
       
        if self.joint_ind <= n - 1:
            # left_motor.setPosition(0)
            # right_motor.setPosition(0)
            key = list(joint_position[self.joint_ind].keys())[0]
            joint_motor = arm_motors[key]
            joint_motor.setPosition(joint_position[self.joint_ind][key])
            error = np.square(joint_encoders[key].getValue() - joint_position[self.joint_ind][key])
            if error <= tol:
                self.joint_ind += 1
            
            return False
        
        
        gripper_motor[0].setPosition(gripper_pose[0][1])
        gripper_motor[1].setPosition(gripper_pose[1][1])
        
        if self.pause_move(300, tstep):
            return True
        
        return None


    #===============

    def pause_move(self, duration, tstep):
        for i in range(int(duration/tstep)):
            if self.robot.step(tstep) == -1:
                print('stop')
                return False
            
        return True
        

    def backward_move(self, tol, left_motor, right_motor, timestep):
        
        spd_left = -1.0
        spd_right = -1.0
        left_motor.setVelocity(spd_left)
        right_motor.setVelocity(spd_right)
        # Include lidar readings to avoid obstacles
        ranges = self.read_lidar()
        min_distance = np.min(ranges[124:375]) # only pick the front 45 degree range beams  
             
        if min_distance > tol:
            left_motor.setVelocity(0)
            right_motor.setVelocity(0)
            
            if self.pause_move(200, timestep):
                return True
            
        return False


    def inPlace_Rotate(self, pos_robot, robot_xaxis, e_cur, e_sum, e_prev, goal_pos, 
                       Kpid, max_speed, tstep, angular_tol, left_motor, right_motor):
         
        
        pos_marker = goal_pos[:2]
        rb_to_marker = pos_marker - pos_robot
        rho = np.linalg.norm(rb_to_marker)          
        dest_unitvector = rb_to_marker / rho    
      
            
        # Target 1
        
        self.error_Cal(robot_xaxis, dest_unitvector, rho, e_cur, e_sum)
        
        e_cur[0, 1] = 0 
        e_cur[1, 1] = 0
        e_sum[0, 1] = 0
        e_sum[1, 1] = 0 
        
        if (abs(e_cur[0,0]) < angular_tol):
            left_motor.setVelocity(0)
            right_motor.setVelocity(0)
            if self.pause_move(400, tstep):
                return True
        
        spd_left, spd_right = self.PID_Cal(Kpid, e_cur, e_sum, e_prev, tstep / 1000)
         

        spd_left = (min(spd_left, max_speed) if spd_left >0 else max(spd_left, - max_speed))
        spd_right = (min(spd_right, max_speed) if spd_right >0 else max(spd_right, - max_speed))
        
        if abs(spd_left) != abs(spd_right):
            spd_left = np.sign(spd_left) * min(abs(spd_left), abs(spd_right))
            spd_right = np.sign(spd_right) * spd_left
        
        self.PID_update()    
        
        left_motor.setVelocity(spd_left)
        right_motor.setVelocity(spd_right)    
        
        avoiding_obs = self.avoid_obstacle(self.obstacle_safedist, self.obstacle_turnspeed, spd_left, spd_right, max_speed,
                                           left_motor, right_motor, tstep)
        
        if avoiding_obs:
            self.PID_reset()
          #  self.arm_pose_state = 1   
        
        
        return False


    def moving2drop(self, pos_robot, robot_xaxis, e_cur, e_sum, e_prev, goal_pos, 
                    Kpid, max_speed, tstep, distant_tol, left_motor, right_motor):
         
        
        pos_marker = goal_pos[:2]
        rb_to_marker = pos_marker - pos_robot
        rho = np.linalg.norm(rb_to_marker)          
        dest_unitvector = rb_to_marker / rho    
      
            
        # Target 1
        
        self.error_Cal(robot_xaxis, dest_unitvector, rho, e_cur, e_sum)
        
        if (abs(e_cur[0,1]) < distant_tol):
            left_motor.setVelocity(0)
            right_motor.setVelocity(0)
            if self.pause_move(400, tstep):
                return True
        
           
        spd_left, spd_right = self.PID_Cal(Kpid, e_cur, e_sum, e_prev, tstep / 1000)
         

        spd_left = (min(spd_left, max_speed) if spd_left >0 else max(spd_left, - max_speed))
        spd_right = (min(spd_right, max_speed) if spd_right >0 else max(spd_right, - max_speed))
        
        if abs(spd_left) != abs(spd_right):
            spd_left = np.sign(spd_left) * min(abs(spd_left), abs(spd_right))
            spd_right = np.sign(spd_right) * spd_left
        
        self.PID_update()
        
        left_motor.setVelocity(spd_left)
        right_motor.setVelocity(spd_right)
        
        avoiding_obs = self.avoid_obstacle(self.obstacle_safedist, self.obstacle_turnspeed, spd_left, spd_right, max_speed, 
                                     left_motor, right_motor, tstep)
        
        if avoiding_obs:
            self.PID_reset()
        #    self.arm_pose_state = 1   
        
      #  print(f'this step is debugging {spd_left}, {spd_right}, {e_cur[0,1]}')
         
       
        
        return False

        
    def avoid_obstacle(self, safe_dist, turn_speed, cur_spd_lft, cur_spd_rht, max_speed, 
                       left_motor, right_motor, timestep):
        
        ranges = self.read_lidar()
        min_dist_left = np.min(ranges[:125])
        min_dist_mid = np.min(ranges[125:375])
        min_dist_right = np.min(ranges[375:499])
        
        if any([min_dist_left <= safe_dist, min_dist_right <= safe_dist, min_dist_mid <= safe_dist]):
            
            left_vel = - turn_speed
            right_vel = - turn_speed
            left_motor.setVelocity(left_vel)
            right_motor.setVelocity(right_vel)
            
            self.pause_move(200, timestep)  
            
            return True
        
        return False
     
    
    def read_lidar(self):
        lidar= self.lidar       
        ranges = np.array(lidar.getRangeImage())
        ranges[np.isnan(ranges)] = self.minRange
        ranges[np.isinf(ranges)] = self.minRange        
        
        return ranges 