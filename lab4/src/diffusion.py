import torch
import torch.nn as nn

class Diffusion:
    """DDPM: forward процесс (добавление шума) и reverse (сэмплирование)."""
    def __init__(
        self,
        model: nn.Module,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device: str = "cpu",
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.timesteps = timesteps

        self.betas = torch.linspace(beta_start, beta_end, timesteps, device=device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Forward: x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * noise."""
        sqrt_ab = self.sqrt_alphas_cumprod[t][:, None]
        sqrt_1mab = self.sqrt_one_minus_alphas_cumprod[t][:, None]
        return sqrt_ab * x0 + sqrt_1mab * noise

    def loss(self, x0: torch.Tensor) -> torch.Tensor:
        """MSE между предсказанным и реальным шумом."""
        batch = x0.shape[0]
        t = torch.randint(0, self.timesteps, (batch,), device=self.device)
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        pred = self.model(x_t, t)
        return torch.mean((pred - noise) ** 2)

    @torch.no_grad()
    def sample(self, n: int, x_dim: int = 2) -> torch.Tensor:
        """Reverse: из чистого шума генерируем точки."""
        x = torch.randn(n, x_dim, device=self.device)
        for i in reversed(range(self.timesteps)):
            t = torch.full((n,), i, dtype=torch.long, device=self.device)
            pred_noise = self.model(x, t)
            alpha = self.alphas[i]
            alpha_bar = self.alphas_cumprod[i]
            beta = self.betas[i]

            mean = (x - beta / torch.sqrt(1.0 - alpha_bar) * pred_noise) / torch.sqrt(alpha)
            if i > 0:
                noise = torch.randn_like(x)
                x = mean + torch.sqrt(beta) * noise
            else:
                x = mean
        return x