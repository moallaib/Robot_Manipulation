
"""
Configuration Space Map Builder
================================

Provides the MapBuilder class for generating a
configuration-space representation from the robot's
environment probability map.

The module applies a 2D convolution operation using
a configurable kernel to expand occupied regions and
account for the robot's spatial footprint.

Main responsibilities:

    - Accept an environment probability map.
    - Configure the convolution kernel and threshold.
    - Normalize the input map.
    - Apply 2D convolution.
    - Generate a binary configuration-space map.
    - Visualize and save the resulting map.

Main class:
    MapBuilder:
        create_map(prob_map):
            Processes the probability map and returns
            the generated configuration-space map.

Dependencies:
    - NumPy
    - SciPy (scipy.signal.convolve2d)
    - Matplotlib

Author: Ibraheem Moalla
Project: Autonomous Mobile Manipulation with TIAGo
"""

import numpy as np
from scipy.signal import convolve2d
import matplotlib.pyplot as plt

class MapBuilder():
    def __init__(self, kernel = np.ones((30,30)), threshold = 0.9):
       # self.prob_map = None
        self.kernel = kernel
        self.threshold = threshold        
     #   self._prob_map = None

    """ 
    NOTE: We won't use py_tree blackbloard to transfer the map data as the matrix size is big.
    Instead, we will use the instance attribute to save the map as an attribute of a map builder instance
    
    # @property
    # def prob_map(self):
    #     return py_trees.blackboard.Blackboard().get('prob_map')
    # The above is expensive as everytime we access self.prob_map, it will reach the py_trees blackboard. 
    # let's do below if the map is only updated once after the initial navigation is complete

    # @property
    # def prob_map(self):
    #     if self._prob_map is None:
    #         self._prob_map = py_trees.blackboard.Blackboard().get('prob_map')
    #     return self._prob_map
    
    """
      
    def create_map(self, prob_map):
        
        # convolution on the map       
        smap = prob_map
        max_val = np.max(smap)
        smap_norm = smap / max_val
        # normalize before convolution
        convol_map = convolve2d(smap_norm, self.kernel, mode = 'same', boundary = 'fill')
        cmap = (convol_map > self.threshold).astype(np.int8)
        
        fig = plt.figure()
        plt.imshow(cmap, origin = 'upper')
        plt.pause(1)
        plt.close(fig)
        
        np.save('cspace', cmap)
        #py_trees.blackboard.Blackboard().set('cmap', cmap)
        
        return True, cmap