import random
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class QNetwork(nn.Module):
    """Simple MLP Q-network."""

    def __init__(self, state_dim=272, num_actions=16, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, num_actions),
        )

    def forward(self, state):
        return self.net(state)


class ReplayBuffer:
    """Experience replay buffer for DQN."""

    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append(
            {
                "state": state,
                "action": action,
                "reward": reward,
                "next_state": next_state,
                "done": done,
            }
        )

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        return {
            "states": torch.stack([t["state"] for t in batch]),
            "actions": torch.tensor([t["action"] for t in batch], dtype=torch.long),
            "rewards": torch.tensor([t["reward"] for t in batch], dtype=torch.float32),
            "next_states": torch.stack([t["next_state"] for t in batch]),
            "dones": torch.tensor([t["done"] for t in batch], dtype=torch.float32),
        }

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """DQN agent for active sensing viewpoint selection."""

    def __init__(self, cfg):
        self.num_actions = cfg.get("num_actions", 16)
        self.gamma = cfg["gamma"]
        self.batch_size = cfg["batch_size"]
        self.target_update_freq = cfg["target_update_freq"]

        self.epsilon_start = cfg["epsilon_start"]
        self.epsilon_end = cfg["epsilon_end"]
        self.epsilon_decay_steps = cfg["epsilon_decay_steps"]
        self.step_count = 0

        state_dim = cfg.get("state_dim", 272)
        hidden_dim = cfg.get("hidden_dim", 256)

        self.q_network = QNetwork(state_dim, self.num_actions, hidden_dim)
        self.target_network = QNetwork(state_dim, self.num_actions, hidden_dim)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=cfg["lr"])
        self.replay_buffer = ReplayBuffer(cfg.get("replay_buffer_size", 10000))

    @property
    def epsilon(self):
        frac = min(1.0, self.step_count / max(1, self.epsilon_decay_steps))
        return self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)

    def select_action(self, state, greedy=False):
        if not greedy and random.random() < self.epsilon:
            return random.randint(0, self.num_actions - 1)

        if state.dim() == 1:
            state = state.unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_network(state)
        return q_values.argmax(dim=-1).item()

    def make_state(self, cls_feature, camera_idx):
        if cls_feature.dim() == 2:
            cls_feature = cls_feature.squeeze(0)
        onehot = torch.zeros(self.num_actions, device=cls_feature.device)
        onehot[camera_idx] = 1.0
        return torch.cat([cls_feature, onehot])

    def update(self):
        if len(self.replay_buffer) < self.batch_size:
            return None

        batch = self.replay_buffer.sample(self.batch_size)
        device = next(self.q_network.parameters()).device

        states = batch["states"].to(device)
        actions = batch["actions"].to(device)
        rewards = batch["rewards"].to(device)
        next_states = batch["next_states"].to(device)
        dones = batch["dones"].to(device)

        q_values = self.q_network(states)
        q_taken = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q = self.target_network(next_states).max(dim=1)[0]
            target = rewards + self.gamma * next_q * (1 - dones)

        loss = F.mse_loss(q_taken, target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.step_count += 1
        if self.step_count % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        return loss.item()

    def save(self, path):
        torch.save(
            {
                "q_network": self.q_network.state_dict(),
                "target_network": self.target_network.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "step_count": self.step_count,
            },
            path,
        )

    def load(self, path):
        ckpt = torch.load(path, map_location="cpu")
        self.q_network.load_state_dict(ckpt["q_network"])
        self.target_network.load_state_dict(ckpt["target_network"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.step_count = ckpt["step_count"]
