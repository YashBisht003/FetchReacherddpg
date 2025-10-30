import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import deque
import random


class HERReplayBuffer:
    """
    Hindsight Experience Replay (HER) buffer implementation
    Stores episodes and applies HER strategy to generate additional experiences
    """

    def __init__(self, capacity: int, k: int = 4, strategy: str = 'future'):
        """
        Initialize HER Replay Buffer

        Args:
            capacity: Maximum number of transitions to store
            k: Number of additional goals to replay for each transition
            strategy: HER strategy ('future', 'final', 'episode', 'random')
        """
        self.capacity = capacity
        self.k = k
        self.strategy = strategy

        # Storage for transitions
        self.buffer = deque(maxlen=capacity)
        self.episode_buffer = []  # Temporary storage for current episode

        # Episode statistics
        self.episode_count = 0

    def add_transition(self, state: np.ndarray, action: np.ndarray,
                       reward: float, next_state: np.ndarray,
                       goal: np.ndarray, done: bool):
        """Add a single transition to the current episode buffer"""
        transition = {
            'state': state.copy(),
            'action': action.copy(),
            'reward': reward,
            'next_state': next_state.copy(),
            'goal': goal.copy(),
            'done': done
        }
        self.episode_buffer.append(transition)

    def add_episode(self, compute_reward_fn):
        """
        Finish current episode and apply HER strategy

        Args:
            compute_reward_fn: Function to compute reward given state and goal
                              Should have signature: compute_reward_fn(achieved_goal, desired_goal, info)
        """
        if not self.episode_buffer:
            return

        episode_length = len(self.episode_buffer)

        # Extract achieved goals for the entire episode
        achieved_goals = []
        for transition in self.episode_buffer:
            # Assuming achieved goal is embedded in the state
            # For FetchReach, this would be the end-effector position
            achieved_goal = self._extract_achieved_goal(transition['next_state'])
            achieved_goals.append(achieved_goal)

        # Store original episode experiences
        for i, transition in enumerate(self.episode_buffer):
            self._store_transition(transition)

        # Generate HER experiences
        for i, transition in enumerate(self.episode_buffer):
            # Sample k additional goals according to strategy
            her_goals = self._sample_her_goals(i, achieved_goals, episode_length)

            for her_goal in her_goals:
                # Create new experience with hindsight goal
                her_transition = self._create_her_transition(
                    transition, her_goal, compute_reward_fn
                )
                self._store_transition(her_transition)

        # Clear episode buffer and increment counter
        self.episode_buffer = []
        self.episode_count += 1

    def _extract_achieved_goal(self, state: np.ndarray) -> np.ndarray:
        """
        Extract achieved goal from state
        For FetchReach, this is typically the end-effector position (first 3 elements)
        """
        # This assumes the state format from FetchReach environment
        # Modify based on your specific state representation
        return state[:3]  # End-effector position (x, y, z)

    def _sample_her_goals(self, transition_idx: int, achieved_goals: List[np.ndarray],
                          episode_length: int) -> List[np.ndarray]:
        """Sample HER goals according to the specified strategy"""
        her_goals = []

        for _ in range(self.k):
            if self.strategy == 'future':
                # Sample from future transitions in the same episode
                if transition_idx < episode_length - 1:
                    future_idx = random.randint(transition_idx + 1, episode_length - 1)
                    her_goals.append(achieved_goals[future_idx])
                else:
                    # If no future transitions, use final goal
                    her_goals.append(achieved_goals[-1])

            elif self.strategy == 'final':
                # Always use the final achieved goal
                her_goals.append(achieved_goals[-1])

            elif self.strategy == 'episode':
                # Sample randomly from the entire episode
                random_idx = random.randint(0, episode_length - 1)
                her_goals.append(achieved_goals[random_idx])

            elif self.strategy == 'random':
                # Mix of strategies
                strategy_choice = random.choice(['future', 'final', 'episode'])
                if strategy_choice == 'future' and transition_idx < episode_length - 1:
                    future_idx = random.randint(transition_idx + 1, episode_length - 1)
                    her_goals.append(achieved_goals[future_idx])
                elif strategy_choice == 'final':
                    her_goals.append(achieved_goals[-1])
                else:
                    random_idx = random.randint(0, episode_length - 1)
                    her_goals.append(achieved_goals[random_idx])

        return her_goals

    def _create_her_transition(self, original_transition: Dict,
                               her_goal: np.ndarray, compute_reward_fn) -> Dict:
        """Create a new transition with hindsight goal"""
        # Extract achieved goal from next state
        achieved_goal = self._extract_achieved_goal(original_transition['next_state'])

        # Compute new reward with hindsight goal
        new_reward = compute_reward_fn(achieved_goal, her_goal, {})

        # Create new transition
        her_transition = {
            'state': original_transition['state'].copy(),
            'action': original_transition['action'].copy(),
            'reward': new_reward,
            'next_state': original_transition['next_state'].copy(),
            'goal': her_goal.copy(),
            'done': original_transition['done']
        }

        return her_transition

    def _store_transition(self, transition: Dict):
        """Store a single transition in the main buffer"""
        self.buffer.append(transition)

    def sample(self, batch_size: int) -> Dict:
        """Sample a batch of transitions from the buffer"""
        if len(self.buffer) < batch_size:
            # If not enough samples, return all available
            batch = list(self.buffer)
        else:
            batch = random.sample(list(self.buffer), batch_size)

        # Convert to batch format
        batch_dict = {
            'states': np.array([t['state'] for t in batch]),
            'actions': np.array([t['action'] for t in batch]),
            'rewards': np.array([t['reward'] for t in batch]).reshape(-1, 1),
            'next_states': np.array([t['next_state'] for t in batch]),
            'goals': np.array([t['goal'] for t in batch]),
            'next_goals': np.array([t['goal'] for t in batch]),  # Goal remains same
            'dones': np.array([t['done'] for t in batch], dtype=np.float32).reshape(-1, 1)
        }

        return batch_dict

    def __len__(self) -> int:
        """Return current buffer size"""
        return len(self.buffer)

    def get_stats(self) -> Dict:
        """Get buffer statistics"""
        return {
            'buffer_size': len(self.buffer),
            'episode_count': self.episode_count,
            'capacity': self.capacity,
            'k': self.k,
            'strategy': self.strategy
        }

    def clear(self):
        """Clear the buffer"""
        self.buffer.clear()
        self.episode_buffer = []
        self.episode_count = 0


class StandardReplayBuffer:
    """Standard replay buffer for comparison (without HER)"""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

    def add(self, state: np.ndarray, action: np.ndarray, reward: float,
            next_state: np.ndarray, goal: np.ndarray, done: bool):
        """Add a single transition"""
        transition = {
            'state': state.copy(),
            'action': action.copy(),
            'reward': reward,
            'next_state': next_state.copy(),
            'goal': goal.copy(),
            'done': done
        }
        self.buffer.append(transition)

    def sample(self, batch_size: int) -> Dict:
        """Sample a batch of transitions"""
        if len(self.buffer) < batch_size:
            batch = list(self.buffer)
        else:
            batch = random.sample(list(self.buffer), batch_size)

        batch_dict = {
            'states': np.array([t['state'] for t in batch]),
            'actions': np.array([t['action'] for t in batch]),
            'rewards': np.array([t['reward'] for t in batch]).reshape(-1, 1),
            'next_states': np.array([t['next_state'] for t in batch]),
            'goals': np.array([t['goal'] for t in batch]),
            'next_goals': np.array([t['goal'] for t in batch]),
            'dones': np.array([t['done'] for t in batch], dtype=np.float32).reshape(-1, 1)
        }

        return batch_dict

    def __len__(self) -> int:
        return len(self.buffer)