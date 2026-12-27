"""Read-only comparison with the accepted Phase 3.4 development-fit distributions."""

import numpy as np
import pytest
import torch
from scipy.special import softmax

from aegisloop import complementarity as phase
from aegisloop.mixture import GaussianPair
from aegisloop.model_ready import ClientScaler
from aegisloop.torch_mixture import TorchGaussianPair


def _compare(client, label, means, scales, targets, logits, reference):
    pair = TorchGaussianPair(*(torch.from_numpy(x) for x in (means, scales, logits)))
    nll, crps = pair.scores(torch.from_numpy(targets))
    differences = []
    for score, expected in zip((crps, nll), reversed(reference)):
        actual = score.numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
        error = np.abs(actual - expected)
        differences.extend((error.max(), error.mean()))
    print(client, label, len(targets), *(f"{v:.12e}" for v in differences))


@pytest.mark.parametrize("client", phase.PINS)
def test_fitting_parity(client):
    if not (phase.SOURCE / "manifest.json").exists():
        pytest.skip("Accepted local model-ready artifacts unavailable")
    data = phase.load_development_fit(client)
    manifest = phase.read(phase.SOURCE / "manifest.json")
    scaler = ClientScaler(**manifest["clients"][client]["scaler"])
    targets = scaler.normalize(data["y_raw"])
    assert targets.dtype == np.float64 and targets.shape == (2381,)
    with np.load(phase.ACCEPTED_RUN / f"{client}_development_fit.npz", allow_pickle=False) as issued:
        means, scales = issued["means_z"], issued["scales_z"]
        np.testing.assert_array_equal(data["target_timestamps"], issued["target_timestamps"])
        np.testing.assert_array_equal(data["forecast_origins"], issued["forecast_origins"])
    assert phase.digest(phase.ACCEPTED_RUN / "frozen.json") == phase._inventory()["frozen.json"]
    fitted = phase.read(phase.ACCEPTED_RUN / "frozen.json")[client]["ridge_weight"]
    for label, weight in (("uniform", .5), ("asymmetric", .2), ("fitted", fitted)):
        weights = np.array([weight, 1 - weight])
        if weight in (0., 1.):
            # The finite logit gap saturates float64 softmax at the endpoint.
            logits = np.where(weights == 0, -1000., 0.)
            label = "fitted_limit"
        else:
            logits = np.log(weights)
        reference = GaussianPair(means, scales, weights).scores(targets)
        _compare(client, label, means, scales, targets, np.tile(logits, (len(targets), 1)), reference)

    index = np.arange(len(targets), dtype=np.float64)
    logits = np.column_stack((np.sin(index / 17), np.cos(index / 29)))
    # GaussianPair accepts one weight vector per batch. Only the reference needs a row loop.
    weights = softmax(logits, axis=1)
    reference = np.array([GaussianPair(m[None], s[None], w).scores(np.array([y]))
                          for m, s, w, y in zip(means, scales, weights, targets)])
    _compare(client, "dynamic", means, scales, targets, logits, reference[:, :, 0].T)
