import math

import numpy as np
import pytest
import torch

from aegisloop.gaussian import gaussian_scores
from aegisloop.mixture import GaussianPair
from aegisloop.torch_mixture import TorchGaussianPair


def batch():
    means = torch.tensor([[-2., 3.], [1., -1.], [0., 2.]], dtype=torch.float64)
    scales = torch.tensor([[1.5, .75], [.25, 2.], [1., .5]], dtype=torch.float64)
    logits = torch.tensor([[0., 0.], [-1., 2.], [1.5, -.5]], dtype=torch.float64)
    targets = torch.tensor([.5, 1., -2.], dtype=torch.float64)
    return means, scales, logits, targets


def test_per_row_reference_and_singleton_consistency():
    m, s, z, y = batch()
    pair = TorchGaussianPair(m, s, z)
    outputs = (*pair.moments(), *pair.scores(y))
    assert all(x.shape == (3,) and x.dtype == torch.float64 for x in outputs)
    torch.testing.assert_close(pair.weights.sum(1), torch.ones_like(y))
    assert (pair.weights >= 0).all()
    for i in range(len(y)):
        row = slice(i, i+1)
        w = np.exp(z[i].numpy())
        ref = GaussianPair(m[row].numpy(), s[row].numpy(), w / w.sum())
        single = TorchGaussianPair(m[row], s[row], z[row])
        for value, expected, separate in zip(outputs, (*ref.moments(), *ref.scores(y[row].numpy())),
                                             (*single.moments(), *single.scores(y[row]))):
            np.testing.assert_allclose(value[row].numpy(), expected, atol=1e-10, rtol=1e-10)
            torch.testing.assert_close(value[row], separate, atol=1e-14, rtol=1e-14)
    assert outputs[0][0] == .5
    assert outputs[1][0] == pytest.approx((1.5**2 + .75**2)/2 + 2.5**2)


@pytest.mark.parametrize("component", [0, 1])
def test_single_gaussian_limit(component):
    m, s, z, y = batch()
    z.fill_(-1000.)
    z[:, component] = 0.
    pair = TorchGaussianPair(m, s, z)
    ref = gaussian_scores(y.numpy(), m[:, component].numpy(), s[:, component].numpy())
    np.testing.assert_allclose([x.numpy() for x in pair.scores(y)], ref, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(pair.moments()[1], s[:, component].square())


def test_identical_components_and_zero_logit_gradient():
    m, s, z, y = batch()
    z.requires_grad_()
    pair = TorchGaussianPair(m[:, :1].expand_as(m), s[:, :1].expand_as(s), z)
    ref = gaussian_scores(y.numpy(), m[:, 0].numpy(), s[:, 0].numpy())
    for score, expected in zip(pair.scores(y), ref):
        np.testing.assert_allclose(score.detach().numpy(), expected, atol=1e-12, rtol=1e-12)
        grad = torch.autograd.grad(score.sum(), z, retain_graph=True)[0]
        torch.testing.assert_close(grad, torch.zeros_like(z), atol=1e-14, rtol=0)


def test_reductions():
    m, s, z, y = batch()
    pair = TorchGaussianPair(m, s, z)
    for mode in ("mean", "sum"):
        for per_row, reduced in zip(pair.scores(y), pair.scores(y, mode)):
            assert reduced.ndim == 0
            torch.testing.assert_close(reduced, getattr(per_row, mode)())
    with pytest.raises(ValueError, match="reduction"):
        pair.scores(y, "median")


@pytest.mark.parametrize("index", range(4))
@pytest.mark.parametrize("fault", ["shape", "nan", "inf", "integer", "device"])
def test_input_contract(index, fault):
    args = list(batch())
    value = args[index]
    if fault == "shape":
        args[index] = value[:, None]
    elif fault == "integer":
        args[index] = value.long()
    elif fault == "device":
        args[index] = value.to("meta")
    else:
        value.fill_(float(fault))
    with pytest.raises((ValueError, TypeError)):
        TorchGaussianPair(*args[:3]).scores(args[3])


@pytest.mark.parametrize("bad", [0., -1.])
def test_bad_scales(bad):
    m, s, z, _ = batch()
    s[0, 0] = bad
    with pytest.raises(ValueError, match="strictly positive"):
        TorchGaussianPair(m, s, z)
    with pytest.raises(ValueError):
        TorchGaussianPair(m[:0], s[:0], z[:0])


def test_small_positive_scales():
    m, s, z, y = batch()
    s.fill_(1e-10)
    y = m[:, 0]
    pair = TorchGaussianPair(m, s, z)
    for score in pair.scores(y):
        assert torch.isfinite(score).all()
    assert (pair.moments()[1] > 0).all()


def test_float32_gradients_only_reach_logits():
    m, s, z, y = [x.float().requires_grad_() for x in batch()]
    pair = TorchGaussianPair(m, s, z)
    loss = sum(pair.scores(y, "mean"))
    assert loss.dtype == torch.float64
    loss.backward()
    assert z.grad.dtype == torch.float32 and torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0
    assert all(x.grad is None for x in (m, s, y))


def test_extreme_logits_low_weight_expert_explains_observation():
    z = torch.tensor([[1000., -1000.], [-1000., 1000.]], dtype=torch.float64, requires_grad=True)
    m = torch.tensor([[100., 0.], [0., 100.]], dtype=torch.float64)
    pair = TorchGaussianPair(m, torch.ones_like(m), z)
    nll, crps = pair.scores(torch.zeros(2, dtype=torch.float64))
    torch.testing.assert_close(nll, torch.full_like(nll, 2000 + .5 * math.log(2*math.pi)))
    expected = torch.tensor([[1., -1.], [-1., 1.]], dtype=torch.float64)
    torch.testing.assert_close(torch.autograd.grad(nll.sum(), z, retain_graph=True)[0], expected)
    assert torch.isfinite(crps).all()
    assert torch.isfinite(torch.autograd.grad(crps.sum(), z)[0]).all()


def test_permutation_of_scores_and_gradients():
    m, s, z, y = batch()
    z.requires_grad_()
    a = TorchGaussianPair(m, s, z)
    b = TorchGaussianPair(m.flip(1), s.flip(1), z.flip(1))
    for x, v in zip((*a.moments(), *a.scores(y)), (*b.moments(), *b.scores(y))):
        torch.testing.assert_close(x, v, rtol=1e-12, atol=1e-12)
        g1 = torch.autograd.grad(x.sum(), z, retain_graph=True)[0]
        g2 = torch.autograd.grad(v.sum(), z, retain_graph=True)[0]
        torch.testing.assert_close(g1, g2, rtol=1e-12, atol=1e-12)


def test_gradcheck():
    m, s, z, y = batch()
    def outputs(logits):
        pair = TorchGaussianPair(m, s, logits)
        return (*pair.moments(), *pair.scores(y))
    assert torch.autograd.gradcheck(outputs, (z.requires_grad_(),), eps=1e-6, atol=1e-7, rtol=1e-6)


def test_independent_central_differences():
    m, s, z, y = batch()
    z.requires_grad_()
    scores = TorchGaussianPair(m, s, z).scores(y)
    gradients = np.stack([torch.autograd.grad(v.sum(), z, retain_graph=True)[0].numpy() for v in scores])
    step = 1e-5
    discrepancies = []
    for i in range(len(y)):
        def reference(logits):
            w = np.exp(logits)
            ref = GaussianPair(m[i:i+1].numpy(), s[i:i+1].numpy(), w / w.sum())
            return np.asarray(ref.scores(y[i:i+1].numpy())).ravel()
        for j in range(2):
            delta = np.eye(2)[j] * step
            row = z[i].detach().numpy()
            numerical = (reference(row + delta) - reference(row - delta)) / (2 * step)
            discrepancies.append(np.abs(gradients[:, i, j] - numerical))
            np.testing.assert_allclose(gradients[:, i, j], numerical, atol=1e-9, rtol=1e-8)
    nll, crps = np.max(discrepancies, axis=0)
    print(f"Maximum absolute gradient differences: NLL {nll:.6e}, CRPS {crps:.6e}")
