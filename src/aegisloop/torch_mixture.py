"""Differentiable two-Gaussian forecasts with per-row Ridge–MLP logits."""

import math
from typing import Literal

import torch
from torch import Tensor


def _check(value: Tensor, shape: tuple[int, ...], device: torch.device) -> None:
    if not isinstance(value, Tensor) or not value.is_floating_point():
        raise TypeError("Expected a floating-point tensor")
    if value.shape != shape or value.device != device or value.is_meta or not torch.isfinite(value).all():
        raise ValueError("Expected aligned finite tensors on one device")


def _absolute_normal(a: Tensor, sd: Tensor) -> Tensor:
    """Expected absolute value of a normal variable with mean a and SD sd."""
    z = a / sd
    return sd * math.sqrt(2 / math.pi) * torch.exp(-0.5 * z.square()) + a * torch.erf(z / math.sqrt(2))


class TorchGaussianPair:
    """Batch of (N, 2) means, positive SDs and logits in Ridge–MLP order.

    All calculations use float64 on the original device. Expert outputs and
    targets are detached. Only logits retain their autograd connection.
    """

    def __init__(self, means: Tensor, scales: Tensor, logits: Tensor):
        if not isinstance(means, Tensor) or means.ndim != 2 or means.shape[1] != 2 or not len(means):
            raise ValueError("Expected nonempty (N, 2) component means")
        for value in (means, scales, logits):
            _check(value, means.shape, means.device)
        if torch.any(scales <= 0):
            raise ValueError("Component standard deviations must be strictly positive")
        self.means = means.detach().to(torch.float64)
        self.scales = scales.detach().to(torch.float64)
        self.logits = logits.to(torch.float64)

    @property
    def weights(self) -> Tensor:
        """Return one probability vector per observation."""
        return torch.softmax(self.logits, dim=1)

    def moments(self) -> tuple[Tensor, Tensor]:
        """Return mean and total variance, each with shape (N,)."""
        w = self.weights
        mean = (w * self.means).sum(dim=1)
        variance = (w * (self.scales.square() + (self.means - mean[:, None]).square())).sum(dim=1)
        if not torch.isfinite(mean).all() or not torch.isfinite(variance).all():
            raise ValueError("Mixture moments outside float64 range")
        return mean, variance

    def scores(self, targets: Tensor, reduction: Literal["none", "mean", "sum"] = "none"
               ) -> tuple[Tensor, Tensor]:
        """Return (NLL, CRPS) per target, or reduce each over all rows to a scalar."""
        if reduction not in ("none", "mean", "sum"):
            raise ValueError("Expected reduction 'none', 'mean' or 'sum'")
        _check(targets, (len(self.means),), self.means.device)
        error = targets.detach().to(torch.float64)[:, None] - self.means
        log_density = -self.scales.log() - 0.5 * (math.log(2 * math.pi) + (error / self.scales).square())
        log_weights = torch.log_softmax(self.logits, dim=1)
        nll = -torch.logsumexp(log_weights + log_density, dim=1)

        w = self.weights
        first = (w * _absolute_normal(error, self.scales)).sum(dim=1)
        # A(0, sqrt(2) * sd) / 2 = sd / sqrt(pi). The two cross terms are equal.
        diagonal = (w.square() * self.scales).sum(dim=1) / math.sqrt(math.pi)
        pair_sd = torch.hypot(self.scales[:, 0], self.scales[:, 1])
        cross = _absolute_normal(self.means[:, 0] - self.means[:, 1], pair_sd)
        crps = first - diagonal - w[:, 0] * w[:, 1] * cross

        if reduction == "mean":
            nll, crps = nll.mean(), crps.mean()
        elif reduction == "sum":
            nll, crps = nll.sum(), crps.sum()
        if not torch.isfinite(nll).all() or not torch.isfinite(crps).all():
            raise ValueError("Mixture scores outside float64 range")
        return nll, crps
