"""CPU Gaussian MLP for a single standardized hourly demand series."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from aegisloop.model_ready import ClientScaler, WIDTH


@dataclass(frozen=True)
class Settings:
    hidden_dims: tuple = (64, 32)
    activation: str = "relu"
    sigma_floor_normalized: float = .01
    optimizer: str = "AdamW"
    learning_rate: float = .001
    weight_decay: float = .0001
    batch_size: int = 128
    max_epochs: int = 60
    patience: int = 10
    min_delta: float = .0001
    gradient_clip_norm: float = 5.
    seed: int = 7
    threads: int = 1

    def __post_init__(self):
        if not self.hidden_dims or any(type(k) is not int or k < 1 for k in self.hidden_dims):
            raise ValueError("hidden dimensions must be positive integers")
        if self.activation not in ("relu", "tanh") or self.optimizer not in ("AdamW", "Adam"):
            raise ValueError("unsupported MLP activation or optimizer")
        for k in (self.threads, self.batch_size, self.max_epochs, self.patience):
            if type(k) is not int or k < 1:
                raise ValueError("expected positive integer training settings")
        for k in (self.sigma_floor_normalized, self.learning_rate, self.gradient_clip_norm):
            if not np.isfinite(k) or k <= 0:
                raise ValueError("expected positive finite settings")
        if not all(np.isfinite(k) and k >= 0 for k in (self.min_delta,self.weight_decay)):
            raise ValueError("expected finite nonnegative min_delta and weight_decay")


class GaussianMLP(nn.Module):
    def __init__(self, settings: Settings):
        super().__init__()
        layers = []
        width = WIDTH
        for hidden in settings.hidden_dims:
            layers.extend([nn.Linear(width,hidden), nn.ReLU() if settings.activation=="relu" else nn.Tanh()])
            width = hidden
        self.layers = nn.Sequential(*layers, nn.Linear(width,2))
        self.floor = settings.sigma_floor_normalized

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != WIDTH or not len(x):
            raise ValueError("expected nonempty (N,48) histories")
        mean, rho = self.layers(x).unbind(dim=1)
        return mean, F.softplus(rho) + self.floor

    @torch.no_grad()
    def predict_distribution(self, X_normalized):
        self.eval()
        mu, sd = self(torch.as_tensor(np.array(X_normalized, dtype=np.float32)))
        if not torch.isfinite(mu).all() or not torch.isfinite(sd).all() or not (sd > 0).all():
            raise ValueError("invalid predicted distribution")
        return mu.numpy(), sd.numpy()

    def predict_kw(self, X_normalized, scaler: ClientScaler):
        mu, sd = self.predict_distribution(X_normalized)
        return scaler.inverse_mean(mu), scaler.inverse_sd(sd)


def gaussian_nll(y, mu, sd):
    """Sample mean normalized negative log density with exact vector alignment."""
    if y.ndim != 1 or not len(y) or y.shape != mu.shape or y.shape != sd.shape:
        raise ValueError("expected aligned nonempty target, mean and scale vectors")
    if not (sd > 0).all() or not torch.isfinite(sd).all():
        raise ValueError("invalid Gaussian scale")
    loss = (sd.log() + .5*((y-mu)/sd).square() + .5*math.log(2*math.pi)).mean()
    if not torch.isfinite(loss):
        raise ValueError("nonfinite Gaussian NLL")
    return loss
