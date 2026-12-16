import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def main() -> None:
    out = Path("outputs")
    real = np.load(out / "real_points.npy")
    gen = np.load(out / "generated_points.npy")
    traj = np.load(out / "trajectory.npy")
    loss_df = pd.read_csv(out / "loss.csv")

    # 1. EDA
    df_real = pd.DataFrame(real, columns=["x", "y"])
    df_gen = pd.DataFrame(gen, columns=["x", "y"])
    print("=== Real ===")
    print(df_real.describe())
    print("=== Generated ===")
    print(df_gen.describe())

    stats = pd.concat(
        {"real": df_real.describe(), "generated": df_gen.describe()}, axis=1
    )
    stats.to_csv(out / "eda_stats.csv")

    # 2. Гистограммы координат
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(real[:, 0], bins=40, alpha=0.5, label="real")
    axes[0].hist(gen[:, 0], bins=40, alpha=0.5, label="generated")
    axes[0].set_title("x distribution"); axes[0].legend()
    axes[1].hist(real[:, 1], bins=40, alpha=0.5, label="real")
    axes[1].hist(gen[:, 1], bins=40, alpha=0.5, label="generated")
    axes[1].set_title("y distribution"); axes[1].legend()
    plt.tight_layout()
    plt.savefig(out / "coord_hist.png", dpi=150)
    print(f"[INFO] {out / 'coord_hist.png'}")

    # 3. Кривая потерь
    plt.figure(figsize=(6, 4))
    plt.plot(loss_df["epoch"], loss_df["loss"])
    plt.xlabel("Epoch"); plt.ylabel("MSE loss")
    plt.title("DDPM training loss")
    plt.savefig(out / "loss_curve.png", dpi=150)
    print(f"[INFO] {out / 'loss_curve.png'}")

    # 4. Траектория reverse-процесса
    n = traj.shape[1]
    steps = traj.shape[0]
    fig, axes = plt.subplots(1, steps, figsize=(4 * steps, 4))
    for i in range(steps):
        axes[i].scatter(traj[i, :, 0], traj[i, :, 1], s=2, alpha=0.5)
        axes[i].set_title(f"step {i}")
        axes[i].set_xlim(-4, 4); axes[i].set_ylim(-4, 4)
    plt.tight_layout()
    plt.savefig(out / "trajectory.png", dpi=150)
    print(f"[INFO] {out / 'trajectory.png'}")

    # 5. Real vs Generated 
    plt.figure(figsize=(6, 6))
    plt.scatter(real[:, 0], real[:, 1], s=2, alpha=0.3, label="real")
    plt.scatter(gen[:, 0], gen[:, 1], s=2, alpha=0.3, label="generated")
    plt.legend(); plt.title("Real vs Generated (2D)")
    plt.savefig(out / "real_vs_generated.png", dpi=150)
    print(f"[INFO] {out / 'real_vs_generated.png'}")

if __name__ == "__main__":
    main()