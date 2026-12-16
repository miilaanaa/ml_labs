import gymnasium as gym
import boltcrypt
import numpy as np

env = gym.make("BoltCrypt-v0")
obs1, _ = env.reset(seed=42)
grid1 = obs1["grid"].copy()
obs2, _ = env.reset(seed=42)
grid2 = obs2["grid"].copy()

print("Карты одинаковые:", np.array_equal(grid1, grid2))
print("grid1:\n", grid1)
print("grid2:\n", grid2)