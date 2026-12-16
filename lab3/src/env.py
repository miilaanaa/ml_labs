import gymnasium as gym
import boltcrypt
import numpy as np
from gymnasium import spaces

class FlattenObsWrapper(gym.ObservationWrapper):
    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(105,), dtype=np.float32
        )

    def observation(self, obs: dict) -> np.ndarray:
        return np.concatenate([
            obs["grid"].flatten(),
            obs["agent_pos"].flatten(),
            obs["global_pos"].flatten(),
            np.array([obs["inventory"]], dtype=np.float32),
        ]).astype(np.float32)

class RewardShapingWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.prev_dist: float | None = None

    def _calc_dist(self, obs: dict) -> float | None:
        goal = np.argwhere(obs["grid"] == 2)
        if len(goal) == 0:
            return None
        agent = obs["agent_pos"]
        return float(np.abs(goal[0] - agent).sum())

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.prev_dist = self._calc_dist(obs)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        dist = self._calc_dist(obs)
        if dist is not None and self.prev_dist is not None:
            shaped = 2.0 * (self.prev_dist - dist)
        #    компенсируем штраф за шаг (-0.01), чтобы агент не боялся двигаться
            reward = float(reward) + shaped + 0.01
            self.prev_dist = dist
        return obs, reward, terminated, truncated, info

class FixedSeedWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, seed: int = 42) -> None:
        super().__init__(env)
        self._seed = seed

    def reset(self, **kwargs):
        kwargs["seed"] = self._seed
        return self.env.reset(**kwargs)

def make_env() -> gym.Env:
    env = gym.make("BoltCrypt-v0")
    env = FixedSeedWrapper(env, seed=42)
    env = RewardShapingWrapper(env)
    env = FlattenObsWrapper(env)
    return env