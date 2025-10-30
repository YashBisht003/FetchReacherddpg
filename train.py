#!/usr/bin/env python3
"""
Main training script for HER+DDPG on FetchReach environment
"""

import argparse
import torch
from trainer import HERDDPGTrainer


def get_default_config():
    """Get default configuration for training"""
    return {
        # Environment
        'env_name': 'FetchReach-v3',
        'seed': 42,

        # Agent parameters
        'learning_rate': {
            'actor': 1e-3,
            'critic': 1e-3
        },
        'gamma': 0.98,
        'tau': 0.05,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',

        # HER parameters
        'buffer_capacity': 1000000,
        'her_k': 4,  # Number of additional goals to replay
        'her_strategy': 'future',  # 'future', 'final', 'episode', 'random'

        # Training parameters
        'max_episodes': 200000,
        'max_steps_per_episode': 50,
        'batch_size': 256,
        'update_frequency': 1,

        # Exploration
        'noise_type': 'gaussian',
        'initial_noise': 0.3,
        'min_noise': 0.05,
        'noise_decay': 0.9995,
        'noise_sigma': 0.1,

        # Logging and saving
        'eval_frequency': 50,
        'log_frequency': 100,
        'save_frequency': 500,
        'save_dir': 'results'
    }


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Train HER+DDPG on FetchReach')

    # Environment
    parser.add_argument('--env', type=str, default='FetchReach-v3',
                        help='Environment name')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')

    # Training
    parser.add_argument('--episodes', type=int, default=100000,
                        help='Number of training episodes')
    parser.add_argument('--batch-size', type=int, default=256,
                        help='Batch size for training')
    parser.add_argument('--lr-actor', type=float, default=1e-3,
                        help='Learning rate for actor')
    parser.add_argument('--lr-critic', type=float, default=1e-3,
                        help='Learning rate for critic')

    # HER parameters
    parser.add_argument('--her-k', type=int, default=4,
                        help='Number of additional HER goals')
    parser.add_argument('--her-strategy', type=str, default='future',
                        choices=['future', 'final', 'episode', 'random'],
                        help='HER goal selection strategy')
    parser.add_argument('--buffer-size', type=int, default=1000000,
                        help='Replay buffer capacity')

    # Exploration
    parser.add_argument('--noise', type=float, default=0.3,
                        help='Initial exploration noise')
    parser.add_argument('--noise-decay', type=float, default=0.9995,
                        help='Noise decay factor')

    # Other
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cpu', 'cuda'],
                        help='Device to use for training')
    parser.add_argument('--save-dir', type=str, default='results',
                        help='Directory to save results')

    return parser.parse_args()


def update_config_from_args(config, args):
    """Update configuration with command line arguments"""
    config['env_name'] = args.env
    config['seed'] = args.seed
    config['max_episodes'] = args.episodes
    config['batch_size'] = args.batch_size
    config['learning_rate']['actor'] = args.lr_actor
    config['learning_rate']['critic'] = args.lr_critic
    config['her_k'] = args.her_k
    config['her_strategy'] = args.her_strategy
    config['buffer_capacity'] = args.buffer_size
    config['initial_noise'] = args.noise
    config['noise_decay'] = args.noise_decay
    config['save_dir'] = args.save_dir

    if args.device == 'auto':
        config['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        config['device'] = args.device

    return config


def main():
    """Main training function"""
    # Parse arguments and get configuration
    args = parse_arguments()
    config = get_default_config()
    config = update_config_from_args(config, args)

    print("=" * 60)
    print("HER+DDPG Training Configuration")
    print("=" * 60)
    for key, value in config.items():
        if isinstance(value, dict):
            print(f"{key}:")
            for sub_key, sub_value in value.items():
                print(f"  {sub_key}: {sub_value}")
        else:
            print(f"{key}: {value}")
    print("=" * 60)

    # Initialize trainer
    trainer = HERDDPGTrainer(config)

    try:
        # Start training
        results = trainer.train()

        print(f"\nTraining completed successfully!")
        print(f"Best success rate achieved: {trainer.best_success_rate:.3f}")
        print(f"Final success rate: {results['eval_success_rate']:.3f}")

    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        # Save current model
        trainer.save_model('interrupted_model.pth')
        print("Current model saved as 'interrupted_model.pth'")

    except Exception as e:
        print(f"\nTraining failed with error: {e}")
        raise


if __name__ == '__main__':
    main()