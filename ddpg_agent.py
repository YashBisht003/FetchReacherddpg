import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import Tuple, Optional
import copy


class Actor(nn.Module):
    """Actor network for DDPG"""

    def __init__(self, state_dim: int, goal_dim: int, action_dim: int,
                 hidden_dim: int = 256, max_action: float = 1.0):
        super(Actor, self).__init__()

        # Input is concatenation of state and goal
        input_dim = state_dim + goal_dim
        self.max_action = max_action

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, action_dim)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize network weights"""
        for layer in [self.fc1, self.fc2, self.fc3]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.constant_(layer.bias, 0.0)

        # Final layer with smaller weights
        nn.init.uniform_(self.fc4.weight, -3e-3, 3e-3)
        nn.init.constant_(self.fc4.bias, 0.0)

    def forward(self, state: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """Forward pass through actor network"""
        x = torch.cat([state, goal], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = torch.tanh(self.fc4(x))
        return x * self.max_action


class Critic(nn.Module):
    """Critic network for DDPG"""

    def __init__(self, state_dim: int, goal_dim: int, action_dim: int,
                 hidden_dim: int = 256):
        super(Critic, self).__init__()

        # Input is concatenation of state, goal, and action
        input_dim = state_dim + goal_dim + action_dim

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, 1)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize network weights"""
        for layer in [self.fc1, self.fc2, self.fc3]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.constant_(layer.bias, 0.0)

        # Final layer with smaller weights
        nn.init.uniform_(self.fc4.weight, -3e-3, 3e-3)
        nn.init.constant_(self.fc4.bias, 0.0)

    def forward(self, state: torch.Tensor, goal: torch.Tensor,
                action: torch.Tensor) -> torch.Tensor:
        """Forward pass through critic network"""
        x = torch.cat([state, goal, action], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.fc4(x)


class DDPGAgent:
    """DDPG Agent implementation for goal-conditioned tasks"""

    def __init__(self, state_dim: int, goal_dim: int, action_dim: int,
                 max_action: float = 1.0, lr_actor: float = 1e-3,
                 lr_critic: float = 1e-3, gamma: float = 0.98,
                 tau: float = 0.05, device: str = 'cpu'):

        self.state_dim = state_dim
        self.goal_dim = goal_dim
        self.action_dim = action_dim
        self.max_action = max_action
        self.gamma = gamma
        self.tau = tau
        self.device = torch.device(device)

        # Initialize networks
        self.actor = Actor(state_dim, goal_dim, action_dim, max_action=max_action).to(self.device)
        self.actor_target = copy.deepcopy(self.actor)

        self.critic = Critic(state_dim, goal_dim, action_dim).to(self.device)
        self.critic_target = copy.deepcopy(self.critic)

        # Initialize optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)

        # Initialize target networks
        self.hard_update(self.actor_target, self.actor)
        self.hard_update(self.critic_target, self.critic)

    def select_action(self, state: np.ndarray, goal: np.ndarray,
                      noise_scale: float = 0.0) -> np.ndarray:
        """Select action using current policy"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        goal_tensor = torch.FloatTensor(goal).unsqueeze(0).to(self.device)

        with torch.no_grad():
            action = self.actor(state_tensor, goal_tensor)
            action = action.cpu().numpy().flatten()

        # Add noise for exploration
        if noise_scale > 0:
            noise = np.random.normal(0, noise_scale, size=action.shape)
            action = np.clip(action + noise, -self.max_action, self.max_action)

        return action

    def update(self, batch: dict) -> Tuple[float, float]:
        """Update actor and critic networks"""
        # Extract batch data
        states = torch.FloatTensor(batch['states']).to(self.device)
        goals = torch.FloatTensor(batch['goals']).to(self.device)
        actions = torch.FloatTensor(batch['actions']).to(self.device)
        rewards = torch.FloatTensor(batch['rewards']).to(self.device)
        next_states = torch.FloatTensor(batch['next_states']).to(self.device)
        next_goals = torch.FloatTensor(batch['next_goals']).to(self.device)
        dones = torch.FloatTensor(batch['dones']).to(self.device)

        # Update Critic
        with torch.no_grad():
            next_actions = self.actor_target(next_states, next_goals)
            target_q = self.critic_target(next_states, next_goals, next_actions)
            target_q = rewards + (1 - dones) * self.gamma * target_q

        current_q = self.critic(states, goals, actions)
        critic_loss = F.mse_loss(current_q, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # Update Actor
        predicted_actions = self.actor(states, goals)
        actor_loss = -self.critic(states, goals, predicted_actions).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Soft update target networks
        self.soft_update(self.actor_target, self.actor)
        self.soft_update(self.critic_target, self.critic)

        return critic_loss.item(), actor_loss.item()

    def soft_update(self, target_net: nn.Module, source_net: nn.Module):
        """Soft update of target network"""
        for target_param, param in zip(target_net.parameters(), source_net.parameters()):
            target_param.data.copy_(
                target_param.data * (1.0 - self.tau) + param.data * self.tau
            )

    def hard_update(self, target_net: nn.Module, source_net: nn.Module):
        """Hard update of target network"""
        for target_param, param in zip(target_net.parameters(), source_net.parameters()):
            target_param.data.copy_(param.data)

    def save(self, filepath: str):
        """Save model parameters"""
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
        }, filepath)

    def load(self, filepath: str):
        """Load model parameters"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])

        # Update target networks
        self.hard_update(self.actor_target, self.actor)
        self.hard_update(self.critic_target, self.critic)