from stable_baselines3 import PPO
import gymnasium as gym

def build_agent(env: gym.Env) -> PPO:
    return PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=64,
        ent_coef=0.01,
    )

def load_agent(path: str, env: gym.Env) -> PPO:
    return PPO.load(path, env=env)