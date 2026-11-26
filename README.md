# Autonomous Mobile Manipulation with TIAGo

<p align="center">
  <strong>From Environment Mapping to Autonomous Object Manipulation</strong>
</p>

<p align="center">
  Webots · Python · Behavior Trees · Inverse Kinematics · Mobile Robotics
</p>

<!-- Replace with your actual project banner -->
<p align="center">
  <img src="docs/images/project-banner.png" width="900" alt="TIAGo Autonomous Mobile Manipulation">
</p>

## Overview

This project implements an autonomous mobile manipulation system using the TIAGo robot in the Webots simulation environment.

The system integrates environment exploration, LiDAR-based mapping, waypoint navigation, object perception, robotic arm control, and behavior-tree-based task execution.

The objective is to enable the robot to navigate its environment, approach target objects, grasp them, transport them, and execute delivery operations.

## Key Features

- **Environment Mapping:** LiDAR-based environment exploration and probability map generation.
- **Configuration Space:** Convolution-based processing of occupancy information to generate a configuration-space representation.
- **Mobile Navigation:** Waypoint-based navigation and PID-based motion control.
- **Object Perception:** Camera-based recognition functionality for target object interaction.
- **Robotic Manipulation:** TIAGo robotic arm control and kinematic modeling.
- **Behavior Trees:** Modular task coordination for navigation and manipulation.
- **Pick-and-Place:** Object approach, grasping, transportation, and delivery.

## System Architecture

The software is organized into three main layers:

1. Main Controller: Coordinates simulation execution and behavior-tree operation.
2. Behavior Trees: Manage navigation, mapping, and manipulation sequences.
3. Robot Control Interface: Handles robot devices, motion control, sensing, mapping, and manipulation operations.

![System Architecture](docs/images/system-architecture.png)

## Project Workflow

1. Initialize the TIAGo robot and simulation.
2. Explore the environment and collect LiDAR measurements.
3. Generate the probability map and configuration-space map.
4. Execute the navigation sequence.
5. Approach the target jar.
6. Position the robotic arm and grasp the object.
7. Retract the arm and transport the object.
8. Approach the delivery location and release the object.

## Simulation Demonstration

<!-- Add your YouTube or GitHub video link here -->

**Project demonstration:** Coming soon.

## Technologies and Tools

| Category | Technologies |
|---|---|
| Simulation | Webots |
| Programming | Python |
| Behavior Planning | py_trees |
| Numerical Computing | NumPy, SciPy |
| Visualization | Matplotlib |
| Robot Description | URDF |
| Kinematics Experiments | IKPy |
| Robot Platform | PAL Robotics TIAGo |

## Repository Structure

```text
robot-manipulation/
├── controllers/
│   └── BT_Nav_Arm_Grab/
│       ├── BT_Nav_Arm_Grab.py
│       ├── BT_PyTrees.py
│       ├── BT_PyTrees_Mapping.py
│       ├── Robot_Builder.py
│       └── CMap_Builder.py
│
├── models/
│   └── tiago/
│       └── urdf/
│
├── worlds/
│   └── ArmtoJar_Vision_Navigation.wbt
│
├── research/
│   └── notebooks/
│
├── docs/
│   └── images/
│
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

*The structure above represents the intended organization. Update it to match the final repository.*

## Installation and Setup

### Prerequisites

- Webots
- Python
- Required Python dependencies

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the simulation

1. Clone the repository.
2. Open the Webots project.
3. Load the simulation world.
4. Ensure the configured controller is selected.
5. Start the simulation.

## Results and Visualization

The following images will illustrate the main stages of the project:

| Stage | Visualization |
|---|---|
| Simulation | Webots environment |
| Mapping | Generated probability map |
| Navigation | Robot waypoint navigation |
| Manipulation | Robotic arm grasping |
| Delivery | Object delivery operation |

## Limitations and Future Improvements

Potential development directions include:

- More robust localization and navigation.
- Improved perception and object pose estimation.
- Dynamic obstacle avoidance.
- More adaptive manipulation planning.
- Improved coordination between mobile navigation and arm motion.
- Testing on physical robotic hardware.

## Author

**Ibraheem Moalla**

Mechatronics Engineer | Robotics and Autonomous Systems

[GitHub](https://github.com/moallaib)

---

## License

See the [LICENSE](LICENSE) file for licensing information.