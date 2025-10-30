import numpy as np
import torch
import random
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
import os
import json
from datetime import datetime


def set_seed(seed: int):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def compute_reward_fetchreach(achieved_goal: np.ndarray, desired_goal: np.ndarray,
                              info: dict, threshold: float = 0.05) -> float:
    """
    Compute reward for FetchReach environment

    Args:
        achieved_goal: The goal that was achieved (end-effector position)
        desired_goal: The goal that was desired
        info: Additional info (unused in this implementation)
        threshold: Distance threshold for success

    Returns:
        Reward value (-1 for failure, 0 for success)
    """
    distance = np.linalg.norm(achieved_goal - desired_goal)
    return 0.0 if distance <= threshold else -1.0


def is_success(achieved_goal: np.ndarray, desired_goal: np.ndarray,
               threshold: float = 0.05) -> bool:
    """Check if the goal was achieved successfully"""
    distance = np.linalg.norm(achieved_goal - desired_goal)
    return distance <= threshold


class OUNoise:
    """Ornstein-Uhlenbeck noise for exploration"""

    def __init__(self, action_dim: int, mu: float = 0.0, theta: float = 0.15,
                 sigma: float = 0.2, dt: float = 1e-2, x0: Optional[np.ndarray] = None):
        self.action_dim = action_dim
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.dt = dt
        self.x0 = x0
        self.reset()

    def reset(self):
        """Reset the noise process"""
        self.x_prev = self.x0 if self.x0 is not None else np.zeros(self.action_dim)

    def sample(self) -> np.ndarray:
        """Sample noise"""
        x = (self.x_prev + self.theta * (self.mu - self.x_prev) * self.dt +
             self.sigma * np.sqrt(self.dt) * np.random.normal(size=self.action_dim))
        self.x_prev = x
        return x


class ExplorationNoise:
    """Wrapper for different exploration noise strategies"""

    def __init__(self, action_dim: int, noise_type: str = 'gaussian', **kwargs):
        self.action_dim = action_dim
        self.noise_type = noise_type

        if noise_type == 'ou':
            self.noise = OUNoise(action_dim, **kwargs)
        elif noise_type == 'gaussian':
            self.sigma = kwargs.get('sigma', 0.1)

    def sample(self) -> np.ndarray:
        """Sample exploration noise"""
        if self.noise_type == 'ou':
            return self.noise.sample()
        elif self.noise_type == 'gaussian':
            return np.random.normal(0, self.sigma, self.action_dimension)
        else:
            return np.zeros(self.action_dim)

    def reset(self):
        """Reset noise process if applicable"""
        if self.noise_type == 'ou':
            self.noise.reset()


class Logger:
    """Simple logger for training metrics"""

    def __init__(self, log_dir: str):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

        self.metrics = {
            'episode_rewards': [],
            'success_rates': [],
            'critic_losses': [],
            'actor_losses': [],
            'episode_lengths': []
        }

        self.current_episode = {
            'rewards': [],
            'success': False,
            'length': 0
        }

    def log_step(self, reward: float, success: bool):
        """Log information for a single step"""
        self.current_episode['rewards'].append(reward)
        self.current_episode['success'] = success
        self.current_episode['length'] += 1

    def log_episode(self, critic_loss: float = 0.0, actor_loss: float = 0.0):
        """Log information for completed episode"""
        episode_reward = sum(self.current_episode['rewards'])

        self.metrics['episode_rewards'].append(episode_reward)
        self.metrics['success_rates'].append(int(self.current_episode['success']))
        self.metrics['critic_losses'].append(critic_loss)
        self.metrics['actor_losses'].append(actor_loss)
        self.metrics['episode_lengths'].append(self.current_episode['length'])

        # Reset current episode
        self.current_episode = {'rewards': [], 'success': False, 'length': 0}

    def get_recent_stats(self, window: int = 100) -> Dict:
        """Get statistics for recent episodes"""
        if not self.metrics['episode_rewards']:
            return {}

        recent_rewards = self.metrics['episode_rewards'][-window:]
        recent_success = self.metrics['success_rates'][-window:]
        recent_critic_loss = self.metrics['critic_losses'][-window:]
        recent_actor_loss = self.metrics['actor_losses'][-window:]

        return {
            'mean_reward': np.mean(recent_rewards),
            'success_rate': np.mean(recent_success),
            'mean_critic_loss': np.mean(recent_critic_loss),
            'mean_actor_loss': np.mean(recent_actor_loss),
            'episodes': len(recent_rewards)
        }

    def plot_training_curves(self, save_path: Optional[str] = None):
        """Plot training curves"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Episode rewards
        axes[0, 0].plot(self.metrics['episode_rewards'])
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')

        # Success rate (smoothed)
        if len(self.metrics['success_rates']) > 50:
            window = min(50, len(self.metrics['success_rates']) // 4)
            smoothed_success = np.convolve(self.metrics['success_rates'],
                                           np.ones(window) / window, mode='valid')
            axes[0, 1].plot(smoothed_success)
        else:
            axes[0, 1].plot(self.metrics['success_rates'])
        axes[0, 1].set_title('Success Rate')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Success Rate')

        # Critic loss
        axes[1, 0].plot(self.metrics['critic_losses'])
        axes[1, 0].set_title('Critic Loss')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Loss')

        # Actor loss
        axes[1, 1].plot(self.metrics['actor_losses'])
        axes[1, 1].set_title('Actor Loss')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Loss')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)
        else:
            plt.savefig(os.path.join(self.log_dir, 'training_curves.png'))

        plt.close()

    def save_metrics(self, filename: str = 'metrics.json'):
        """Save metrics to JSON file"""
        filepath = os.path.join(self.log_dir, filename)
        with open(filepath, 'w') as f:
            json.dump(self.metrics, f, indent=2)


def create_directories(base_dir: str) -> Dict[str, str]:
    """Create necessary directories for saving results"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(base_dir, f"run_{timestamp}")

    directories = {
        'run': run_dir,
        'models': os.path.join(run_dir, 'models'),
        'logs': os.path.join(run_dir, 'logs'),
        'plots': os.path.join(run_dir, 'plots')
    }

    for dir_path in directories.values():
        os.makedirs(dir_path, exist_ok=True)

    return directories


def save_config(config: Dict, filepath: str):
    """Save configuration to JSON file"""
    with open(filepath, 'w') as f:
        json.dump(config, f, indent=2)


def load_config(filepath: str) -> Dict:
    """Load configuration from JSON file"""
    with open(filepath, 'r') as f:
        return json.load(f)


def print_training_stats(episode: int, stats: Dict, her_stats: Dict = None):
    """Print formatted training statistics"""
    print(f"\n{'=' * 60}")
    print(f"Episode: {episode}")
    print(f"Mean Reward: {stats['mean_reward']:.3f}")
    print(f"Success Rate: {stats['success_rate']:.3f}")
    print(f"Mean Critic Loss: {stats['mean_critic_loss']:.6f}")
    print(f"Mean Actor Loss: {stats['mean_actor_loss']:.6f}")

    if her_stats:
        print(f"\nHER Buffer Stats:")
        print(f"Buffer Size: {her_stats['buffer_size']}")
        print(f"Episodes Processed: {her_stats['episode_count']}")
        print(f"Strategy: {her_stats['strategy']}")
        print(f"K (additional goals): {her_stats['k']}")

    print(f"{'=' * 60}")


def normalize_state(state: np.ndarray, state_mean: np.ndarray,
                    state_std: np.ndarray) -> np.ndarray:
    """Normalize state using running statistics"""
    return (state - state_mean) / (state_std + 1e-8)


def update_normalization_stats(state: np.ndarray, state_mean: np.ndarray,
                               state_std: np.ndarray, alpha: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
    """Update running mean and std for state normalization"""
    state_mean = (1 - alpha) * state_mean + alpha * state
    state_std = (1 - alpha) * state_std + alpha * np.abs(state - state_mean)
    return state_mean, state_std