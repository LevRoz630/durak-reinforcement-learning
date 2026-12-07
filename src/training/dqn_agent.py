import numpy as np
import torch
import torch.nn as nn

from engine.obs_encode import ACTION_DIM, OBS_DIM, encode_observation


class QNetwork(nn.Module):
    """MLP Q-network. Choice (was TODO(human)): 2 hidden layers of 256, ReLU.
    Reason: ~125k parameters, fast on one CPU thread; the input is a sparse 229-dim
    card encoding for which a wide shallow MLP is the usual starting point."""

    def __init__(self, obs_dim: int = OBS_DIM, action_dim: int = ACTION_DIM, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DQNAgent:
    """Double DQN with illegal-action masking in both action selection and targets.

    Choices (were TODO(human)): lr = 2.5e-4 (between the 1e-3 "aggressive" and 1e-4
    "safe" values in the original note), gamma = 1.0 is avoided for stability: 0.99,
    Huber loss and gradient clipping at 10 for robustness to the +-1 terminal rewards."""

    def __init__(self, obs_dim: int = OBS_DIM, action_dim: int = ACTION_DIM,
                 lr: float = 2.5e-4, gamma: float = 0.99, hidden_dim: int = 256,
                 seed: int = 0, device: str = "cpu"):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.gamma = gamma
        self.device = device
        self.hidden_dim = hidden_dim
        self.q_online = QNetwork(obs_dim, action_dim, hidden_dim).to(device)
        self.q_target = QNetwork(obs_dim, action_dim, hidden_dim).to(device)
        self.q_target.load_state_dict(self.q_online.state_dict())
        self.q_target.eval()
        self.optimizer = torch.optim.Adam(self.q_online.parameters(), lr=lr)

    def select_action(self, obs: np.ndarray, mask: np.ndarray, epsilon: float) -> int:
        """Epsilon-greedy action selection with illegal action masking."""
        if self.rng.random() < epsilon:
            return int(self.rng.choice(np.flatnonzero(mask)))
        with torch.no_grad():
            q = self.q_online(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()
        q[~mask] = -np.inf
        return int(np.argmax(q))

    def update(self, batch: tuple) -> float:
        """One gradient step. batch = (obs, act, rew, next_obs, done[, next_mask])."""
        if len(batch) == 6:
            obs, actions, rewards, next_obs, dones, next_mask = batch
        else:
            obs, actions, rewards, next_obs, dones = batch
            next_mask = np.ones((len(actions), self.q_online.net[-1].out_features), dtype=bool)
        obs_t = torch.from_numpy(obs)
        act_t = torch.from_numpy(actions)
        rew_t = torch.from_numpy(rewards)
        nobs_t = torch.from_numpy(next_obs)
        done_t = torch.from_numpy(dones)
        nmask_t = torch.from_numpy(next_mask)

        q_vals = self.q_online(obs_t).gather(1, act_t.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q_next_online = self.q_online(nobs_t).masked_fill(~nmask_t, -1e9)
            best = q_next_online.argmax(1, keepdim=True)
            next_q = self.q_target(nobs_t).gather(1, best).squeeze(1)
            targets = rew_t + self.gamma * next_q * (1 - done_t)

        loss = nn.functional.smooth_l1_loss(q_vals, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_online.parameters(), 10.0)
        self.optimizer.step()
        return loss.item()

    def sync_target(self) -> None:
        self.q_target.load_state_dict(self.q_online.state_dict())

    def save(self, path: str) -> None:
        torch.save({"state_dict": self.q_online.state_dict(), "hidden_dim": self.hidden_dim}, path)


class GreedyDQNPolicy:
    """Evaluation wrapper: greedy masked argmax over a saved Q-network."""

    def __init__(self, net: QNetwork, name: str = "dqn"):
        self.net = net.eval()
        self.name = name

    @classmethod
    def load(cls, path: str) -> "GreedyDQNPolicy":
        ck = torch.load(path, map_location="cpu")
        net = QNetwork(hidden_dim=ck["hidden_dim"])
        net.load_state_dict(ck["state_dict"])
        return cls(net, name=f"dqn:{path}")

    def reset(self, seed: int) -> None:
        pass

    def act(self, game, player: int) -> int:
        obs = encode_observation(game.state, player)
        mask = game.legal_mask()
        with torch.no_grad():
            q = self.net(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()
        q[~mask] = -np.inf
        return int(np.argmax(q))
