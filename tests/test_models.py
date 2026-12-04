import math

import pytest
import torch

from SurvNODE import MultiStateModel, VariationalMultiStateModel

# Recurrent 0 <-> 1, transient 2, absorbing 3. Some endpoints can be
# reached only via an intermediate state.
GRAPH = [[0, 1, 0, 0], [1, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]]
RATES = [0.35, 0.6, 0.15, 0.7]


@pytest.fixture
def constant_model():
    model = MultiStateModel.from_graph(GRAPH, 2, hidden_sizes=[6], memory_size=3).double()
    func = model.odeblock.odefunc
    with torch.no_grad():
        func.net[-1].weight.zero_()
        func.net[-1].bias[:4].copy_(torch.tensor(RATES, dtype=torch.double).expm1().log())
    return model


def generator():
    q = torch.zeros(4, 4, dtype=torch.double)
    q[0, 1], q[1, 0], q[1, 2], q[2, 3] = RATES
    return q - q.sum(1).diag()


def test_prediction_order_generator_and_integrals(constant_model):
    x = torch.zeros(2, 2, dtype=torch.double)
    times = x.new_tensor([0.7, 0.2, 0.7, 0.0])
    q = generator()
    expected = torch.matrix_exp(times[:, None, None] * q)
    probs = constant_model.predict(x, times)
    torch.testing.assert_close(probs, expected[:, None].expand_as(probs))
    hazards = constant_model.predict_hazard(x, times)
    torch.testing.assert_close(hazards, q.expand_as(hazards))
    cumulative = constant_model.cumulative_hazards(x, times)
    actual = times[:, None, None, None] * (q - q.diag().diag())
    torch.testing.assert_close(cumulative, actual.expand_as(cumulative))
    assert not probs.requires_grad
    torch.testing.assert_close(constant_model.predict(x, [0.0])[0, 0], torch.eye(4).double())


def test_exact_spells_with_return_paths_and_absorbing_censoring(constant_model):
    x = torch.zeros(4, 2, dtype=torch.double)
    start = x.new_tensor([0.0, 0.2, 0.7, 1.0])
    stop = x.new_tensor([1.3, 0.8, 0.7, 2.0])
    nll = constant_model.negative_log_likelihood(
        x, start, stop, [0, 1, 2, 3], [1, 1, 2, 3], [1, 0, 0, 0]
    )
    expected = (1.3 * 0.35 + 0.6 * 0.75 - math.log(0.35)) / 4
    torch.testing.assert_close(nll, x.new_tensor(expected))
    nll.backward()
    # d softplus(b) / db = 1 - exp(-rate).
    expected_grad = x.new_tensor([1.3 - 1 / 0.35, 0.6, 0.6, 0]) / 4
    expected_grad *= 1 - (-x.new_tensor(RATES)).exp()
    torch.testing.assert_close(constant_model.odeblock.odefunc.net[-1].bias.grad[:4], expected_grad)


def test_panel_multihop_and_equal_times(constant_model):
    x = torch.zeros(3, 2, dtype=torch.double)
    start, stop = x.new_tensor([0.3, 0.5, 0.7]), x.new_tensor([1.6, 0.5, 1.3])
    expected = torch.matrix_exp((stop - start)[:, None, None] * generator())
    probs = constant_model(x, start, stop)
    torch.testing.assert_close(probs, expected)
    torch.testing.assert_close(
        constant_model(x, torch.zeros_like(start), stop),
        torch.matrix_exp(stop[:, None, None] * generator()),
    )
    nll = constant_model.panel_nll(x, start, stop, [0, 1, 1], [2, 1, 1])
    torch.testing.assert_close(nll, -expected[[0, 1, 2], [0, 1, 1], [2, 1, 1]].log().mean())
    nll.backward()
    assert constant_model.odeblock.odefunc.net[-1].bias.grad.isfinite().all()
    assert constant_model.panel_nll(x[:1], start[:1], stop[:1], [3], [0]).isposinf()


def test_rare_exact_event_has_finite_log_rate_and_gradient(constant_model):
    output = constant_model.odeblock.odefunc.net[-1]
    with torch.no_grad():
        output.bias[0] = -1000
    x = torch.zeros(1, 2, dtype=torch.double)
    nll = constant_model.negative_log_likelihood(x, [0], [1], [0], [1], [1])
    torch.testing.assert_close(nll, x.new_tensor(1000.0))
    nll.backward()
    torch.testing.assert_close(output.bias.grad[0], x.new_tensor(-1.0))


@pytest.mark.parametrize("direct", [True, False])
def test_nonconstant_conditional_composition(direct):
    torch.manual_seed(12)
    model = MultiStateModel.from_graph(GRAPH, 2, direct_covariates=direct).double().eval()
    with torch.no_grad():
        model.odeblock.odefunc.net[-1].weight.normal_(std=0.16)
    x = torch.tensor([[2.0, -1.0], [1.0, 0.0]], dtype=torch.double)
    start, stop = x.new_tensor([0.25, 0.35]), x.new_tensor([0.8, 0.9])
    p = model.predict(x, torch.cat([start, stop]))
    rows = torch.arange(2)
    conditional = model.transition_probabilities(x, start, stop)
    torch.testing.assert_close(p[rows, rows] @ conditional, p[rows + 2, rows], atol=2e-7, rtol=2e-7)
    assert (
        model.predict_hazard(x, [0.1, 0.8])[0] - model.predict_hazard(x, [0.8])[0]
    ).abs().max() > 0.001


@pytest.mark.parametrize("matrix", [[[1, 0], [0, 0]], [[0, 1]], [[0, 2], [0, 0]], [[0, 0], [0, 0]]])
def test_invalid_graph(matrix):
    with pytest.raises(ValueError):
        MultiStateModel.from_graph(matrix, 1)


@pytest.mark.parametrize(
    "start,stop,origin,dest,event,message",
    [
        ([2], [1], [0], [1], [1], "interval"),
        ([-1], [1], [0], [1], [1], "nonnegative"),
        ([0], [float("nan")], [0], [1], [1], "finite"),
        ([0], [1], [-1], [1], [0], "state index"),
        ([0], [1], [0.5], [1], [1], "integers"),
        ([0], [1], [0], [3], [1], "allowed directed edge"),
        ([0], [1], [0], [1], [2], "binary"),
        ([0, 1], [1], [0], [1], [0], "interval"),
    ],
)
def test_invalid_observations(constant_model, start, stop, origin, dest, event, message):
    with pytest.raises(ValueError, match=message):
        constant_model.negative_log_likelihood(
            torch.zeros(1, 2).double(), start, stop, origin, dest, event
        )


def test_training_recovers_constant_rate():
    # Two observed jumps over five units of exposure have MLE 2/5.
    model = MultiStateModel.from_graph([[0, 1], [0, 0]], 1, hidden_sizes=(), memory_size=1)
    output = model.odeblock.odefunc.net[-1]
    with torch.no_grad():
        output.weight.zero_()
    output.weight.requires_grad_(False)
    x = torch.ones(3, 1)
    args = (x, [0, 0, 1], [1, 2, 3], [0] * 3, [1, 1, 0], [1, 1, 0])
    optimizer = torch.optim.LBFGS([output.bias], max_iter=15, tolerance_grad=1e-6)

    def closure():
        optimizer.zero_grad()
        objective = model.negative_log_likelihood(*args)
        objective.backward()
        return objective.detach()

    optimizer.step(closure)
    rate = model.predict_hazard(x[:1], [0])[0, 0, 0, 1]
    torch.testing.assert_close(rate, torch.tensor(0.4), atol=1e-4, rtol=0.0)


def test_variational_prediction_and_training():
    torch.manual_seed(3)
    model = VariationalMultiStateModel.from_graph(GRAPH, 2, hidden_sizes=[6]).double()
    with torch.no_grad():
        model.odeblock.odefunc.net[-1].weight.normal_(std=0.2)
    x = torch.ones(3, 2, dtype=torch.double)
    nll = model.negative_elbo(x, [0, 0, 0.2], [0.2, 0.5, 0.7], [0, 1, 2], [1, 2, 2], [1, 1, 0])
    nll.backward()
    for encoder in (model.prior_mean, model.prior_var, model.post_mean, model.post_var):
        assert encoder.net[-1].bias.grad.abs().sum() > 0
    first = model.predict_hazard(x, [0.2, 0.4])
    second = model.predict_hazard(x, [0.2, 0.4])
    assert first.shape == (2, 3, 4, 4)
    assert not torch.equal(first, second)
    torch.testing.assert_close(first.sum(-1), torch.zeros_like(first[..., 0]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_graph_and_backward(constant_model):
    model = constant_model.cuda()
    x = torch.zeros(2, 2, device="cuda", dtype=torch.double)
    loss = model.negative_log_likelihood(x, [0, 0.1], [0.4, 0.5], [0, 1], [1, 1], [1, 0])
    loss.backward()
    assert model.odeblock.odefunc.edge_index.is_cuda
    assert model.odeblock.odefunc.net[-1].bias.grad.isfinite().all()
