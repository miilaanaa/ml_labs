import math
import torch
import torch.nn as nn

class SinusoidalTimeEmbedding(nn.Module):
    """Синусоидальное кодирование временного шага t."""
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device) / half
        )
        args = t[:, None].float() * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return emb

class MLPDenoiser(nn.Module):
    """MLP, предсказывающий шум по (x_t, t)."""
    def __init__(self, x_dim: int = 2, hidden: int = 128, t_dim: int = 64) -> None:
        super().__init__()
        self.time_emb = SinusoidalTimeEmbedding(t_dim)
        self.net = nn.Sequential(
            nn.Linear(x_dim + t_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, x_dim),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_emb(t)
        h = torch.cat([x, t_emb], dim=-1)
        return self.net(h)