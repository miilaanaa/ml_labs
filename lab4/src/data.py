import numpy as np

def make_moons(n_samples: int = 10000, noise: float = 0.05, seed: int = 42) -> np.ndarray:
    """Генерация 2D-распределения «две луны» без sklearn."""
    rng = np.random.default_rng(seed)
    n = n_samples // 2
    t = np.linspace(0, np.pi, n)

    outer = np.stack([np.cos(t), np.sin(t)], axis=1)
    inner = np.stack([1 - np.cos(t), 0.5 - np.sin(t)], axis=1)

    points = np.concatenate([outer, inner], axis=0)
    points += rng.normal(scale=noise, size=points.shape)
    rng.shuffle(points)
    return points.astype(np.float32)

def normalize(points: np.ndarray) -> np.ndarray:
    """Привести данные к нулевому среднему и единичной дисперсии (по координатам)."""
    return (points - points.mean(axis=0)) / (points.std(axis=0) + 1e-8)

def denormalize(points: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return points * std + mean