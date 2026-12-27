"""CPU gate candidates and full-batch training primitives."""

from dataclasses import asdict
from pathlib import Path

import torch
from torch import Tensor, nn

from aegisloop.gate_data import TRAIN, FeatureScaler, GateBatch
from aegisloop.model_ready import FEATURES
from aegisloop.torch_mixture import TorchGaussianPair


class Gate(nn.Module):
    """Return Ridge-MLP logits. A zero output layer starts both experts equally."""

    def __init__(self, architecture: str, seed: int):
        super().__init__()
        if architecture not in ("linear", "nonlinear") or type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Invalid gate architecture or seed")
        self.architecture = architecture
        self.seed = seed
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            layers = []
            width = len(FEATURES)
            if architecture == "nonlinear":
                layers.extend([nn.Linear(width, 8, dtype=torch.float64), nn.Tanh()])
                width = 8
            output = nn.Linear(width, 2, dtype=torch.float64)
            nn.init.zeros_(output.weight)
            nn.init.zeros_(output.bias)
            self.network = nn.Sequential(*layers, output)

    def forward(self, features: Tensor) -> Tensor:
        if (not features.is_floating_point() or features.ndim != 2 or features.shape[1] != len(FEATURES)
                or not len(features) or features.device.type != "cpu" or not torch.isfinite(features).all()):
            raise ValueError("Expected finite floating-point CPU features of shape (N, 7)")
        return self.network(features.detach().to(torch.float64))

    def distribution(self, batch: GateBatch) -> TorchGaussianPair:
        return TorchGaussianPair(batch.means, batch.scales, self(batch.features))


def train_step(gate: Gate, optimizer: torch.optim.Adam, batch: GateBatch) -> dict[str, float]:
    """Take one gate-only step. Return the pre-update scores and gradient norm."""
    if batch.rows != TRAIN:
        raise ValueError("Optimization requires inner-training rows")
    parameters = list(gate.parameters())
    if {id(p) for group in optimizer.param_groups for p in group["params"]} != {id(p) for p in parameters}:
        raise ValueError("Optimizer must contain exactly the gate parameters")
    gate.train()
    optimizer.zero_grad(set_to_none=True)
    nll, crps = gate.distribution(batch).scores(batch.targets, reduction="mean")
    crps.backward()
    norm = torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in parameters]))
    if not torch.isfinite(norm):
        raise ValueError("Nonfinite gradient")
    optimizer.step()
    return dict(crps=crps.item(), nll=nll.item(), gradient_norm=norm.item())


@torch.no_grad()
def evaluate(gate: Gate, batch: GateBatch) -> dict:
    """Return scores and per-expert weight diagnostics without updating state."""
    gate.eval()
    pair = gate.distribution(batch)
    nll, crps = pair.scores(batch.targets, reduction="mean")
    weights = pair.weights
    entropy = -(weights * torch.log_softmax(pair.logits, dim=1)).sum(dim=1)
    return dict(crps=crps.item(), nll=nll.item(), entropy=entropy.mean().item(),
                saturation=(weights.max(dim=1).values >= .99).double().mean().item(),
                weights=weights.tolist())


def save_checkpoint(path: Path, gate: Gate, scaler: FeatureScaler) -> None:
    """Serialize a fitted state and its feature transform, without granting validation access."""
    torch.save(dict(version=1, architecture=gate.architecture, seed=gate.seed,
                    state=gate.state_dict(), scaler=asdict(scaler)), path)


def load_checkpoint(path: Path) -> tuple[Gate, FeatureScaler]:
    record = torch.load(path, weights_only=True, map_location="cpu")
    if type(record["version"]) is not int or record["version"] != 1:
        raise ValueError("Unsupported gate checkpoint version")
    gate = Gate(record["architecture"], record["seed"])
    gate.load_state_dict(record["state"])
    if not all(torch.isfinite(p).all() for p in gate.parameters()):
        raise ValueError("Nonfinite gate checkpoint")
    return gate.eval(), FeatureScaler(**record["scaler"])
