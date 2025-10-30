import gymnasium as gym
import numpy as np
import torch
import gymnasium_robotics
gym.register_envs(gymnasium_robotics)
# Replace this with your actual policy class
from ddpg_agent import DDPGAgent

# Load environment
env = gym.make("FetchReach-v3", render_mode="human")

# Set seeds if needed
env.reset(seed=42)

# Load your trained agent
agent = DDPGAgent(env)
agent.load("best_model.pth")  # Change path accordingly

obs, _ = env.reset()
done = False

while True:
    # Extract only the observation (some wrappers return dicts)
    obs_input = obs["observation"]
    goal = obs["desired_goal"]
    state = np.concatenate([obs_input, goal])

    # Select action from policy
    action = agent.select_action(state, deterministic=True)

    # Step in the environment
    obs, reward, terminated, truncated, _ = env.step(action)
    done = terminated or truncated

    if done:
        obs, _ = env.reset()
