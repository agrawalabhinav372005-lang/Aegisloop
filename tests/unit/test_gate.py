from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from aegisloop.gate import Gate, evaluate, load_checkpoint, save_checkpoint, train_step
from aegisloop.gate_data import TRAIN, SELECTION, FeatureScaler, GateBatch


def synthetic():
    """Two opposing experts with a known switch at the sign of the first feature."""
    x = np.zeros((1667, 7))
    x[:, 0] = np.linspace(-1., 1., len(x))
    x[:, 1] = 0.3
    scaler = FeatureScaler.fit("synthetic", x)
    features = torch.from_numpy(scaler.transform(x))
    expert = nn.Linear(7, 2, dtype=torch.float64)
    with torch.no_grad():
        expert.weight.zero_()
        expert.bias.copy_(torch.tensor([-1., 1.]))
    means = expert(features)
    targets = torch.where(features[:, 0] < 0, -1., 1.).double()
    times = np.datetime64("2013-01-01") + np.arange(len(x)) * np.timedelta64(1, "h")
    batch = GateBatch(features, means, torch.full_like(means, .3), targets, scaler.client,
                      TRAIN, times - np.timedelta64(1, "h"), times)
    return batch, scaler, expert


def test_scaler_isolation_and_serialization(tmp_path):
    x = np.arange(1667 * 7, dtype=np.float64).reshape(-1, 7)
    x[:, 2] = .3
    scaler = FeatureScaler.fit("synthetic", x)
    path = tmp_path / "scaler.json"
    scaler.save(path)
    restored = FeatureScaler.load(path)
    assert restored == scaler
    assert scaler.sd[2] == 0
    scaled = restored.transform(x)
    np.testing.assert_allclose(scaled.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(scaled.std(axis=0), [1, 1, 0, 1, 1, 1, 1])
    selection = x[:714] + 10000
    assert (restored.transform(selection)[:, 2] == 0).all()
    assert restored == scaler
    with pytest.raises(ValueError):
        FeatureScaler.fit("synthetic", selection)
    for bad in (np.nan, np.inf):
        selection[0, 0] = bad
        with pytest.raises(ValueError):
            restored.transform(selection)
    with pytest.raises(ValueError):
        replace(scaler, names=scaler.names[::-1])


@pytest.mark.parametrize("architecture,count", [("linear", 16), ("nonlinear", 82)])
def test_synthetic_training_and_restore(tmp_path, architecture, count):
    batch, scaler, expert = synthetic()
    original = [p.detach().clone() for p in expert.parameters()]
    gate = Gate(architecture, 7)
    assert sum(p.numel() for p in gate.parameters()) == count
    assert gate(batch.features).shape == (1667, 2)
    weights = gate.distribution(batch).weights
    assert torch.equal(weights, torch.full_like(weights, .5))
    initial = evaluate(gate, batch)
    opt = torch.optim.Adam(gate.parameters(), lr=.01)
    first = train_step(gate, opt, batch)
    assert gate.training and first["gradient_norm"] > 0
    other = Gate(architecture, 7)
    assert first == train_step(other, torch.optim.Adam(other.parameters(), lr=.01), batch)
    assert all(torch.equal(p, q) for p, q in zip(gate.parameters(), other.parameters()))
    for _ in range(39):
        train_step(gate, opt, batch)
    final = evaluate(gate, batch)
    assert not gate.training and final["crps"] < initial["crps"]
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in gate.parameters())
    assert all(p.grad is None and torch.equal(p, q) for p, q in zip(expert.parameters(), original))
    weights = gate.distribution(batch).weights
    torch.testing.assert_close(weights.sum(1), torch.ones_like(batch.targets))
    path = tmp_path / "synthetic.pt"
    save_checkpoint(path, gate, scaler)
    restored, restored_scaler = load_checkpoint(path)
    assert restored_scaler == scaler and not restored.training
    assert torch.equal(restored(batch.features), gate(batch.features))
    assert evaluate(restored, batch) == final
    print(architecture, count, "first norm", first["gradient_norm"], "CRPS", initial["crps"], final["crps"],
          "NLL", initial["nll"], final["nll"], "entropy", initial["entropy"], final["entropy"],
          "saturation", final["saturation"], "Ridge range", weights[:, 0].min().item(), weights[:, 0].max().item())


def test_training_guard_and_input_contract():
    batch, _, expert = synthetic()
    gate = Gate("linear", 7)
    optimizer = torch.optim.Adam(gate.parameters())
    with pytest.raises(ValueError, match="inner-training"):
        train_step(gate, optimizer, replace(batch, rows=SELECTION))
    with pytest.raises(ValueError, match="gate parameters"):
        train_step(gate, torch.optim.Adam([*gate.parameters(), *expert.parameters()]), batch)
    for bad in (batch.features[:, :6], torch.full_like(batch.features, torch.nan)):
        with pytest.raises(ValueError):
            gate(bad)
    with pytest.raises(ValueError):
        Gate("other", 7)
