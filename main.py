#!/usr/bin/env python3
"""
Test script for trained HER+DDPG model on FetchReach environment
"""

import argparse
import os
import torch
import gymnasium as gym
import numpy as np
from trainer import HERDDPGTrainer
from utils import load_config, is_success


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Test trained HER+DDPG model')

    parser.add_argument('--model-path', type=str, required=True,
                        help='Path to trained model file')
    parser.add_argument('--config-path', type=str, default=None,
                        help='Path to config file (if different from model directory)')
    parser.add_argument('--episodes', type=int, default=20,
                        help='Number of test episodes')
    parser.add_argument('--render', action='store_true',
                        help='Render the environment during testing')
    parser.add_argument('--verbose', action='store_true',
                        help='Print detailed episode information')
    parser.add_argument('--seed', type=int, default=123,
                        help='Random seed for testing')

    return parser.parse_args()


def test_single_episode(trainer, episode_num, verbose=False):
    """Test a single episode and return detailed results"""
    obs, info = trainer.env.reset()
    state, desired_goal, achieved_goal = trainer._extract_state_goal(obs)

    episode_reward = 0
    episode_success = False
    steps = 0
    trajectory = []

    if verbose:
        print(f"\nEpisode {episode_num + 1}")
        print(f"Desired goal: {desired_goal}")
        print(f"Initial achieved goal: {achieved_goal}")
        print(f"Initial distance: {np.linalg.norm(achieved_goal - desired_goal):.4f}")

    for step in range(trainer.max_steps_per_episode):
        # Select action without exploration noise
        action = trainer.agent.select_action(state, desired_goal, noise_scale=0.0)

        # Execute action
        next_obs, reward, terminated, truncated, info = trainer.env.step(action)
        next_state, next_desired_goal, next_achieved_goal = trainer._extract_state_goal(next_obs)

        # Check success
        success = is_success(next_achieved_goal, desired_goal)
        episode_success = episode_success or success

        # Store trajectory info
        trajectory.append({
            'step': step,
            'achieved_goal': next_achieved_goal.copy(),
            'distance': np.linalg.norm(next_achieved_goal - desired_goal),
            'reward': reward,
            'success': success
        })

        episode_reward += reward
        steps += 1

        # Update state
        state = next_state
        desired_goal = next_desired_goal
        achieved_goal = next_achieved_goal

        if verbose and success:
            print(f"SUCCESS at step {step + 1}!")
            print(f"Final achieved goal: {achieved_goal}")
            print(f"Final distance: {np.linalg.norm(achieved_goal - desired_goal):.4f}")

        if terminated or truncated:
            break

    if verbose:
        print(f"Episode completed in {steps} steps")
        print(f"Total reward: {episode_reward:.3f}")
        print(f"Success: {episode_success}")

        # Print trajectory summary
        distances = [t['distance'] for t in trajectory]
        print(f"Min distance achieved: {min(distances):.4f}")
        print(f"Final distance: {distances[-1]:.4f}")

    return {
        'episode_reward': episode_reward,
        'episode_success': episode_success,
        'episode_length': steps,
        'min_distance': min([t['distance'] for t in trajectory]),
        'final_distance': trajectory[-1]['distance'] if trajectory else float('inf'),
        'trajectory': trajectory
    }


def analyze_results(results):
    """Analyze and print comprehensive test results"""
    total_episodes = len(results)
    successes = sum(1 for r in results if r['episode_success'])
    success_rate = successes / total_episodes

    rewards = [r['episode_reward'] for r in results]
    lengths = [r['episode_length'] for r in results]
    min_distances = [r['min_distance'] for r in results]
    final_distances = [r['final_distance'] for r in results]

    print("\n" + "=" * 60)
    print("COMPREHENSIVE TEST RESULTS")
    print("=" * 60)

    # Success metrics
    print(f"Success Rate: {success_rate:.3f} ({successes}/{total_episodes})")

    # Reward metrics
    print(f"\nReward Statistics:")
    print(f"  Mean: {np.mean(rewards):.3f}")
    print(f"  Std:  {np.std(rewards):.3f}")
    print(f"  Min:  {np.min(rewards):.3f}")
    print(f"  Max:  {np.max(rewards):.3f}")

    # Episode length metrics
    print(f"\nEpisode Length Statistics:")
    print(f"  Mean: {np.mean(lengths):.1f}")
    print(f"  Std:  {np.std(lengths):.1f}")
    print(f"  Min:  {np.min(lengths)}")
    print(f"  Max:  {np.max(lengths)}")

    # Distance metrics
    print(f"\nDistance Statistics:")
    print(f"  Mean min distance: {np.mean(min_distances):.4f}")
    print(f"  Mean final distance: {np.mean(final_distances):.4f}")
    print(f"  Best min distance: {np.min(min_distances):.4f}")

    # Success vs failure analysis
    successful_episodes = [r for r in results if r['episode_success']]
    failed_episodes = [r for r in results if not r['episode_success']]

    if successful_episodes:
        success_lengths = [r['episode_length'] for r in successful_episodes]
        print(f"\nSuccessful Episodes:")
        print(f"  Count: {len(successful_episodes)}")
        print(f"  Mean length: {np.mean(success_lengths):.1f}")
        print(f"  Mean reward: {np.mean([r['episode_reward'] for r in successful_episodes]):.3f}")

    if failed_episodes:
        fail_distances = [r['min_distance'] for r in failed_episodes]
        print(f"\nFailed Episodes:")
        print(f"  Count: {len(failed_episodes)}")
        print(f"  Mean best distance: {np.mean(fail_distances):.4f}")
        print(f"  Mean reward: {np.mean([r['episode_reward'] for r in failed_episodes]):.3f}")

    print("=" * 60)

    return {
        'success_rate': success_rate,
        'mean_reward': np.mean(rewards),
        'mean_episode_length': np.mean(lengths),
        'mean_min_distance': np.mean(min_distances)
    }


def main():
    """Main testing function"""
    args = parse_arguments()

    # Load configuration
    if args.config_path:
        config_path = args.config_path
    else:
        model_dir = os.path.dirname(args.model_path)
        config_path = os.path.join(model_dir, '..', 'config.json')

    if not os.path.exists(config_path):
        print(f"Configuration file not found at {config_path}")
        print("Using default configuration...")
        from train import get_default_config
        config = get_default_config()
    else:
        print(f"Loading configuration from {config_path}")
        config = load_config(config_path)

    # Override some config for testing
    config['seed'] = args.seed

    print(f"Testing model: {args.model_path}")
    print(f"Environment: {config['env_name']}")
    print(f"Test episodes: {args.episodes}")
    print(f"Render: {args.render}")
    print(f"Device: {config['device']}")

    # Initialize trainer and load model
    trainer = HERDDPGTrainer(config)

    if not os.path.exists(args.model_path):
        print(f"Model file not found: {args.model_path}")
        return

    trainer.load_model(args.model_path)

    # Create rendering environment if requested
    if args.render:
        trainer.env = gym.make(config['env_name'], render_mode='human')

    # Run test episodes
    print(f"\nRunning {args.episodes} test episodes...")
    results = []

    for episode in range(args.episodes):
        result = test_single_episode(trainer, episode, verbose=args.verbose)
        results.append(result)

        if not args.verbose and (episode + 1) % 5 == 0:
            temp_success_rate = sum(1 for r in results if r['episode_success']) / len(results)
            print(f"Episodes {episode + 1}/{args.episodes} - Current success rate: {temp_success_rate:.3f}")

    # Analyze and print results
    final_stats = analyze_results(results)

    return final_stats


if __name__ == '__main__':
    main()