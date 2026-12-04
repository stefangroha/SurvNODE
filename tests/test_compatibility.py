import importlib

import numpy as np
import pytest
import torch

from SurvNODE import MultiStateModel, VariationalMultiStateModel
from SurvNODE.EarlyStopping import EarlyStopping
from SurvNODE.variational import normal_kl, sample_cumhaz, sample_latent, sample_probs


@pytest.mark.parametrize(
    "module_name,expected_stay,expected_rate",
    [
        ("SurvNODE", [0.56042737, 0.69902575], [0.59291965, 0.81368893]),
        ("SurvNODE_x", [0.55755752, 0.69804877], [0.60036737, 0.81729424]),
    ],
)
def test_original_nonconstant_outputs(module_name, expected_stay, expected_rate):
    # Recorded from the original implementation with these explicit weights.
    module = importlib.import_module("SurvNODE." + module_name)
    graph = [[0, 1, 1], [1, 0, 1], [0, 0, 0]]
    block = module.ODEBlock(module.ODEFunc(torch.tensor(graph), 2, 2, [7]))
    model = module.SurvNODE(block, module.Encoder(2, 2, [4], [0.0]))
    with torch.no_grad():
        for weight in model.parameters():
            weight.copy_(torch.linspace(-0.2, 0.25, weight.numel()).reshape_as(weight))
    x = torch.tensor([[0.4, -0.9], [0.1, 1.0]])
    stay, rate, _ = model(
        x,
        torch.tensor([0.13, 0.27]),
        torch.tensor([0.63, 0.51]),
        torch.tensor([1, 2]),
        torch.tensor([2, 3]),
    )
    torch.testing.assert_close(stay, torch.tensor(expected_stay))
    torch.testing.assert_close(rate, torch.tensor(expected_rate))


def test_loading_graph_and_research_weight_format():
    graph = [[0, 1], [0, 0]]
    model = MultiStateModel.from_graph(graph, 1)
    clone = MultiStateModel.from_graph(graph, 1)
    clone.load_state_dict(model.state_dict(), strict=True)
    weights = {k: v for k, v in model.state_dict().items() if k != "odeblock.odefunc.edge_index"}
    clone.load_state_dict(weights, strict=True)
    x = torch.zeros(1, 1)
    torch.testing.assert_close(model.predict(x, [0.4]), clone.predict(x, [0.4]))
    other = MultiStateModel.from_graph([[0, 0], [1, 0]], 1)
    with pytest.raises(RuntimeError, match="graph"):
        other.load_state_dict(model.state_dict())


def test_gaussian_kl():
    torch.manual_seed(9)
    mean1, lv1, mean2, lv2 = torch.randn(4, 5, dtype=torch.double)
    normal = torch.distributions.Normal
    expected = torch.distributions.kl_divergence(
        normal(mean1, (0.5 * lv1).exp()), normal(mean2, (0.5 * lv2).exp())
    )
    torch.testing.assert_close(normal_kl(mean1, lv1, mean2, lv2), expected)


@pytest.mark.parametrize("graph,shape", [([[0, 1], [0, 0]], (2, 4)), ([[0, 1], [1, 0]], (2, 4, 2))])
def test_variational_sampling_helpers(graph, shape):
    model = VariationalMultiStateModel.from_graph(graph, 1)
    x = torch.ones(2, 1)
    mean, lo, hi = sample_cumhaz(model, x, points=4, inner_samples=2, outer_samples=2)
    assert mean.shape == lo.shape == hi.shape == shape
    np.testing.assert_array_almost_equal(mean[:, 0], 0)
    mean, lo, hi = sample_probs(model, x, [1.0, 0.0], points=4, inner_samples=2, outer_samples=2)
    assert mean.shape == lo.shape == hi.shape == (2, 4)
    np.testing.assert_array_almost_equal(mean[:, 0], 1)
    covariates, latents = sample_latent(model, x, inner_samples=2, outer_samples=3)
    assert covariates.shape == (12, 1) and latents.shape == (12, 8)


def test_early_stopping_save_failure_keeps_previous_best(tmp_path, monkeypatch):
    model = MultiStateModel.from_graph([[0, 1], [0, 0]], 1)
    early = EarlyStopping(tmp_path / "best", patience=2)
    early(2.0, model)
    checkpoint = tmp_path / "best_checkpoint.pt"
    previous = checkpoint.read_bytes()

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError):
        early(1.0, model)
    assert checkpoint.read_bytes() == previous
    assert early.val_loss_min == 2 and early.best_score == -2
    early(3.0, model)
    early(3.0, model)
    assert early.early_stop
