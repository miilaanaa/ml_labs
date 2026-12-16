import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from src.model import MLPDenoiser
from src.diffusion import Diffusion

@torch.no_grad()
def generate_points(n: int = 2000, timesteps: int = 1000, device: str = "cpu") -> np.ndarray:
    ckpt = torch.load("outputs/checkpoint.pt", map_location=device, weights_only=False)
    model = MLPDenoiser(x_dim=2, hidden=128)
    model.load_state_dict(ckpt["model"])
    model.eval()
    diffusion = Diffusion(model=model, timesteps=timesteps, device=device)
    samples = diffusion.sample(n=n, x_dim=2)
    samples = samples.cpu().numpy()
    mean, std = ckpt["mean"], ckpt["std"]
    return samples * std + mean

@torch.no_grad()
def save_trajectory(n: int = 300, timesteps: int = 1000, steps_to_save: int = 5) -> None:
    """Сохраняет промежуточные состояния reverse-процесса для визуализации."""
    device = "cpu"
    ckpt = torch.load("outputs/checkpoint.pt", map_location=device, weights_only=False)
    model = MLPDenoiser(x_dim=2, hidden=128)
    model.load_state_dict(ckpt["model"])
    model.eval()
    diffusion = Diffusion(model=model, timesteps=timesteps, device=device)

    x = torch.randn(n, 2, device=device)
    trajectory = []
    save_at = set(np.linspace(0, timesteps - 1, steps_to_save, dtype=int))
    for i in reversed(range(timesteps)):
        t = torch.full((n,), i, dtype=torch.long, device=device)
        pred_noise = model(x, t)
        alpha = diffusion.alphas[i]
        alpha_bar = diffusion.alphas_cumprod[i]
        beta = diffusion.betas[i]
        mean = (x - beta / torch.sqrt(1.0 - alpha_bar) * pred_noise) / torch.sqrt(alpha)
        if i > 0:
            x = mean + torch.sqrt(beta) * torch.randn_like(x)
        else:
            x = mean
        if i in save_at:
            trajectory.append(x.cpu().numpy().copy())
    np.save("outputs/trajectory.npy", np.array(trajectory))
    print("[INFO] Траектория сохранена: outputs/trajectory.npy")

def main() -> None:
    samples = generate_points(n=2000)
    np.save("outputs/generated_points.npy", samples)
    print(f"[INFO] Сгенерировано {len(samples)} точек: outputs/generated_points.npy")
    save_trajectory()

    real = np.load("outputs/real_points.npy")
    plt.figure(figsize=(6, 6))
    plt.scatter(real[:, 0], real[:, 1], s=2, alpha=0.3, label="real")
    plt.scatter(samples[:, 0], samples[:, 1], s=2, alpha=0.3, label="generated")
    plt.legend()
    plt.title("Real vs Generated (2D)")
    plt.savefig("outputs/real_vs_generated.png", dpi=150)
    print("[INFO] График: outputs/real_vs_generated.png")

if __name__ == "__main__":
    main()