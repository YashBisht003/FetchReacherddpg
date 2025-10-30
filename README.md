# FetchReacherddpg
DDPG with Hindsight Experience Replay for robotic reaching tasks using Gymnasium-Robotics FetchReach environment
# HER+DDPG for Robotic Reaching Tasks

Implementation of Deep Deterministic Policy Gradient (DDPG) with Hindsight Experience Replay (HER) for solving the FetchReach-v3 goal-conditioned robotic manipulation task from Gymnasium-Robotics.

## Overview

This project trains a 7-DOF robotic arm to reach arbitrary 3D target positions using sparse binary rewards. The combination of DDPG (for continuous control) and HER (for efficient learning from failures) enables the agent to learn reaching policies that would be impossible with standard RL algorithms in sparse reward settings.

## Key Features

- **DDPG Implementation**: Actor-critic architecture with target networks
- **Hindsight Experience Replay**: Multiple goal selection strategies (future/final/episode/random)
- **Flexible Configuration**: Command-line arguments and config dict for easy experimentation
- **Exploration Strategies**: Gaussian noise with adaptive decay
- **Comprehensive Logging**: Periodic evaluation and model checkpointing
- **GPU Support**: Automatic CUDA detection and usage

## Environment Details

- **Environment**: `FetchReach-v3` (Gymnasium-Robotics with MuJoCo)
- **Action Space**: Continuous 4D (gripper x, y, z position + rotation)
- **Observation**: Robot joint positions, velocities, gripper state
- **Goal Space**: 3D Cartesian coordinates for target position
- **Reward**: Sparse binary (-1 for failure, 0 for success within 5cm threshold)
- **Episode Length**: 50 timesteps per episode


