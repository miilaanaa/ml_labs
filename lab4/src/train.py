import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from src.data import make_moons, normalize
from src.model import MLPDenoiser
from src.diffusion import Diffusion

def train(
    n_samples: int = 10000,
    epochs: int = 100,
    batch_size: int = 256,
    lr: float = 1e-3,
    timesteps: int = 1000,
    hidden: int = 128,
    output_dir: str = "outputs",
    seed: int = 42,
) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    points = make_moons(n_samples=n_samples, seed=seed)
    mean = points.mean(axis=0)
    std = points.std(axis=0)
    points_norm = normalize(points)
    np.save(out / "real_points.npy", points)
    np.save(out / "real_points_norm.npy", points_norm)

    tensor = torch.tensor(points_norm, dtype=torch.float32)
    loader = DataLoader(TensorDataset(tensor), batch_size=batch_size, shuffle=True)

    model = MLPDenoiser(x_dim=2, hidden=hidden)
    diffusion = Diffusion(model=model, timesteps=timesteps, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    log = []
    for epoch in range(1, epochs + 1):
        epoch_losses = []
        for (x0,) in loader:
            x0 = x0.to(device)
            optimizer.zero_grad()
            loss = diffusion.loss(x0)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())
        mean_loss = float(np.mean(epoch_losses))
        log.append({"epoch": epoch, "loss": mean_loss})
        if epoch % 10 == 0 or epoch == 1:
            print(f"[EP {epoch:3d}] loss={mean_loss:.5f}")

    df = pd.DataFrame(log)
    df.to_csv(out / "loss.csv", index=False)
    torch.save({"model": model.state_dict(), "mean": mean, "std": std}, out / "checkpoint.pt")
    print(f"[INFO] Сохранено: {out / 'checkpoint.pt'}")
    print(f"[INFO] Loss: {log[0]['loss']:.5f} -> {log[-1]['loss']:.5f}")

if __name__ == "__main__":
    train()