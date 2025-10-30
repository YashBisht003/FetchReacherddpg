import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
from typing import Dict, Optional, Tuple
import os
from ddpg_agent import DDPGAgent
from her_buffer import HERReplayBuffer
from utils import (
    set_seed, compute_reward_fetchreach, is_success, Logger,
    ExplorationNoise, print_training_stats, create_directories, save_config
)
gym.register_envs(gymnasium_robotics)

class HERDDPGTrainer:
    """Trainer class for HER+DDPG on goal-conditioned environments"""

    def __init__(self, config: Dict):
        """Initialize trainer with configuration"""
        self.config = config

        # Set seed for reproducibility
        set_seed(config['seed'])

        # Create environment
        self.env = gym.make(config['env_name'])

        # Get environment dimensions
        obs_example = self.env.reset()[0]
        self.state_dim = obs_example['observation'].shape[0]
        self.goal_dim = obs_example['desired_goal'].shape[0]
        self.action_dim = self.env.action_space.shape[0]
        self.max_action = float(self.env.action_space.high[0])

        print(f"Environment: {config['env_name']}")
        print(f"State dim: {self.state_dim}, Goal dim: {self.goal_dim}, Action dim: {self.action_dim}")

        # Initialize agent
        self.agent = DDPGAgent(
            state_dim=self.state_dim,
            goal_dim=self.goal_dim,
            action_dim=self.action_dim,
            max_action=self.max_action,
            lr_actor=config['learning_rate']['actor'],
            lr_critic=config['learning_rate']['critic'],
            gamma=config['gamma'],
            tau=config['tau'],
            device=config['device']
        )

        # Initialize HER replay buffer
        self.replay_buffer = HERReplayBuffer(
            capacity=config['buffer_capacity'],
            k=config['her_k'],
            strategy=config['her_strategy']
        )

        # Initialize exploration noise
        self.exploration_noise = ExplorationNoise(
            action_dim=self.action_dim,
            noise_type=config['noise_type'],
            sigma=config['noise_sigma']
        )

        # Create directories and logger
        self.directories = create_directories(config['save_dir'])
        self.logger = Logger(self.directories['logs'])

        # Save configuration
        save_config(config, os.path.join(self.directories['run'], 'config.json'))

        # Training parameters
        self.max_episodes = config['max_episodes']
        self.max_steps_per_episode = config['max_steps_per_episode']
        self.batch_size = config['batch_size']
        self.update_frequency = config['update_frequency']
        self.eval_frequency = config['eval_frequency']
        self.save_frequency = config['save_frequency']
        self.log_frequency = config['log_frequency']

        # Noise decay parameters
        self.noise_decay = config['noise_decay']
        self.min_noise = config['min_noise']
        self.current_noise = config['initial_noise']

        # Training state
        self.episode = 0
        self.total_steps = 0
        self.best_success_rate = 0.0

    def _extract_state_goal(self, obs: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract state, goal, and achieved goal from observation"""
        state = obs['observation']
        desired_goal = obs['desired_goal']
        achieved_goal = obs['achieved_goal']
        return state, desired_goal, achieved_goal

    def train_episode(self) -> Dict:
        """Train for one episode"""
        # Reset environment and get initial observation
        obs, info = self.env.reset()
        state, desired_goal, achieved_goal = self._extract_state_goal(obs)

        episode_reward = 0
        episode_success = False
        steps = 0

        # Episode loop
        for step in range(self.max_steps_per_episode):
            # Select action with exploration noise
            action = self.agent.select_action(state, desired_goal, noise_scale=self.current_noise)

            # Execute action
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            next_state, next_desired_goal, next_achieved_goal = self._extract_state_goal(next_obs)

            # Check if goal was achieved
            success = is_success(next_achieved_goal, desired_goal)
            episode_success = episode_success or success

            # Add transition to HER buffer
            self.replay_buffer.add_transition(
                state=state,
                action=action,
                reward=reward,
                next_state=next_state,
                goal=desired_goal,
                done=terminated or truncated
            )

            # Log step
            self.logger.log_step(reward, success)

            episode_reward += reward
            steps += 1
            self.total_steps += 1

            # Update current state
            state = next_state
            desired_goal = next_desired_goal
            achieved_goal = next_achieved_goal

            if terminated or truncated:
                break

        # Finish episode in HER buffer
        self.replay_buffer.add_episode(compute_reward_fetchreach)

        # Update networks if enough data is available
        critic_loss, actor_loss = 0.0, 0.0
        if len(self.replay_buffer) >= self.batch_size and self.total_steps % self.update_frequency == 0:
            critic_loss, actor_loss = self._update_networks()

        # Log episode
        self.logger.log_episode(critic_loss, actor_loss)

        # Decay exploration noise
        self.current_noise = max(self.min_noise, self.current_noise * self.noise_decay)

        return {
            'episode_reward': episode_reward,
            'episode_success': episode_success,
            'episode_length': steps,
            'critic_loss': critic_loss,
            'actor_loss': actor_loss
        }

    def _update_networks(self) -> Tuple[float, float]:
        """Update actor and critic networks"""
        batch = self.replay_buffer.sample(self.batch_size)
        critic_loss, actor_loss = self.agent.update(batch)
        return critic_loss, actor_loss

    def evaluate(self, num_episodes: int = 10) -> Dict:
        """Evaluate current policy"""
        successes = 0
        total_reward = 0

        for _ in range(num_episodes):
            obs, info = self.env.reset()
            state, desired_goal, achieved_goal = self._extract_state_goal(obs)

            episode_reward = 0
            episode_success = False

            for _ in range(self.max_steps_per_episode):
                # Select action without noise
                action = self.agent.select_action(state, desired_goal, noise_scale=0.0)

                # Execute action
                next_obs, reward, terminated, truncated, info = self.env.step(action)
                next_state, next_desired_goal, next_achieved_goal = self._extract_state_goal(next_obs)

                # Check success
                success = is_success(next_achieved_goal, desired_goal)
                episode_success = episode_success or success

                episode_reward += reward
                state = next_state
                desired_goal = next_desired_goal

                if terminated or truncated:
                    break

            if episode_success:
                successes += 1
            total_reward += episode_reward

        return {
            'eval_success_rate': successes / num_episodes,
            'eval_mean_reward': total_reward / num_episodes
        }

    def train(self):
        """Main training loop"""
        print(f"Starting training for {self.max_episodes} episodes...")
        print(f"Device: {self.config['device']}")
        print(f"HER Strategy: {self.config['her_strategy']}, K: {self.config['her_k']}")

        for episode in range(self.max_episodes):
            self.episode = episode

            # Train one episode
            episode_stats = self.train_episode()

            # Periodic evaluation
            if episode % self.eval_frequency == 0:
                eval_stats = self.evaluate()

                # Save best model
                if eval_stats['eval_success_rate'] > self.best_success_rate:
                    self.best_success_rate = eval_stats['eval_success_rate']
                    self.save_model('best_model.pth')

                print(f"\nEpisode {episode} - Evaluation:")
                print(f"Success Rate: {eval_stats['eval_success_rate']:.3f}")
                print(f"Mean Reward: {eval_stats['eval_mean_reward']:.3f}")

            # Periodic logging
            if episode % self.log_frequency == 0 and episode > 0:
                stats = self.logger.get_recent_stats(window=self.log_frequency)
                her_stats = self.replay_buffer.get_stats()
                print_training_stats(episode, stats, her_stats)

                # Plot training curves
                self.logger.plot_training_curves(
                    os.path.join(self.directories['plots'], f'training_curves_ep{episode}.png')
                )

            # Periodic model saving
            if episode % self.save_frequency == 0 and episode > 0:
                self.save_model(f'model_episode_{episode}.pth')

        # Final evaluation and saving
        print("\nTraining completed!")
        final_eval = self.evaluate(num_episodes=50)
        print(f"Final evaluation over 50 episodes:")
        print(f"Success Rate: {final_eval['eval_success_rate']:.3f}")
        print(f"Mean Reward: {final_eval['eval_mean_reward']:.3f}")

        # Save final model and metrics
        self.save_model('final_model.pth')
        self.logger.save_metrics('final_metrics.json')
        self.logger.plot_training_curves(
            os.path.join(self.directories['plots'], 'final_training_curves.png')
        )

        return final_eval

    def save_model(self, filename: str):
        """Save model to file"""
        filepath = os.path.join(self.directories['models'], filename)
        self.agent.save(filepath)
        print(f"Model saved to {filepath}")

    def load_model(self, filepath: str):
        """Load model from file"""
        self.agent.load(filepath)
        print(f"Model loaded from {filepath}")

    def test(self, num_episodes: int = 10, render: bool = True):
        """Test the trained agent"""
        if render:
            self.env = gym.make(self.config['env_name'], render_mode='human')

        results = self.evaluate(num_episodes)
        print(f"\nTest Results over {num_episodes} episodes:")
        print(f"Success Rate: {results['eval_success_rate']:.3f}")
        print(f"Mean Reward: {results['eval_mean_reward']:.3f}")

        return results