import numpy as np


class ReplayBuffer:
    """Circular replay buffer of (obs, action, reward, next_obs, done, next_mask)."""

    def __init__(self, capacity: int, obs_dim: int = 229, action_dim: int = 38, seed: int = 0):
        self.capacity = capacity
        self._pos = 0
        self._size = 0
        self.rng = np.random.default_rng(seed)
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.next_masks = np.ones((capacity, action_dim), dtype=np.bool_)

    def push(self, obs: np.ndarray, action: int, reward: float,
             next_obs: np.ndarray, done: bool, next_mask: np.ndarray | None = None) -> None:
        self.obs[self._pos] = obs
        self.next_obs[self._pos] = next_obs
        self.actions[self._pos] = action
        self.rewards[self._pos] = reward
        self.dones[self._pos] = float(done)
        self.next_masks[self._pos] = True if next_mask is None else next_mask
        self._pos = (self._pos + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def _idx(self, batch_size: int) -> np.ndarray:
        if batch_size > self._size:
            raise ValueError(f"Not enough data: have {self._size}, need {batch_size}")
        return self.rng.integers(0, self._size, size=batch_size)

    def sample(self, batch_size: int):
        idx = self._idx(batch_size)
        return (self.obs[idx], self.actions[idx], self.rewards[idx],
                self.next_obs[idx], self.dones[idx])

    def sample_with_mask(self, batch_size: int):
        idx = self._idx(batch_size)
        return (self.obs[idx], self.actions[idx], self.rewards[idx],
                self.next_obs[idx], self.dones[idx], self.next_masks[idx])

    def __len__(self) -> int:
        return self._size
