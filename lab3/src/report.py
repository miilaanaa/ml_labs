import gymnasium as gym
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.env import make_env
from src.agent import load_agent

def evaluate(model, env: gym.Env, n_episodes: int = 50) -> pd.DataFrame:
    rewards: list[float] = []
    lengths: list[int] = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        total, steps = 0.0, 0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, _ = env.step(action)
            total += float(r)
            steps += 1
            done = term or trunc
        rewards.append(total)
        lengths.append(steps)
    return pd.DataFrame({"episode": range(n_episodes), "reward": rewards, "length": lengths})

def main() -> None:
    env = make_env()
    model = load_agent("ppo_boltcrypt", env)
    df = evaluate(model, env)
    df.to_csv("eval_rewards.csv", index=False)
    print(df.describe())

    plt.figure(figsize=(8, 4))
    plt.plot(df["episode"], df["reward"])
    plt.xlabel("Episode"); plt.ylabel("Reward")
    plt.title("PPO on BoltCrypt (evaluation)")
    plt.savefig("eval_reward.png", dpi=150)

    plt.figure(figsize=(6, 4))
    df["reward"].hist(bins=20)
    plt.xlabel("Reward"); plt.ylabel("Count")
    plt.title("Reward distribution")
    plt.savefig("reward_hist.png", dpi=150)

if __name__ == "__main__":
    main()