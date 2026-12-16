from src.env import make_env
from src.agent import build_agent

def main() -> None:
    env = make_env()
    model = build_agent(env)
    model.learn(total_timesteps=100_000)
    model.save("/app/ppo_boltcrypt")
    print("Training done, model saved.")

if __name__ == "__main__":
    main()