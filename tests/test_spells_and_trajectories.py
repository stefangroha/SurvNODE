import pytest
import torch

from SurvNODE import MultiStateModel, VariationalMultiStateModel


def test_short_delayed_spell_preserves_exposure_and_gradient():
    model = MultiStateModel.from_graph([[0, 1], [0, 0]], 1, hidden_sizes=[4], memory_size=1)
    output = model.odeblock.odefunc.net[-1]
    with torch.no_grad():
        output.weight.zero_()
        output.bias.zero_()
        output.bias[0] = torch.tensor(0.35).expm1().log()
    start = torch.tensor([8.0])
    stop = torch.nextafter(start, torch.full_like(start, torch.inf))
    duration = (stop - start).squeeze()
    nll = model.negative_log_likelihood(torch.zeros(1, 1), start, stop, [0], [0], [False])
    torch.testing.assert_close(nll, 0.35 * duration, atol=0.0, rtol=2e-5)
    nll.backward()
    torch.testing.assert_close(
        output.bias.grad[0], output.bias[0].detach().sigmoid() * duration, atol=0.0, rtol=2e-5
    )


@pytest.mark.parametrize("model_class", [MultiStateModel, VariationalMultiStateModel])
def test_time_varying_spell_loss_and_endpoint_gradients(model_class):
    model = model_class.from_graph([[0, 1], [0, 0]], 1, hidden_sizes=(), memory_size=1).double()
    output = model.odeblock.odefunc.net[-1]
    with torch.no_grad():
        output.weight.zero_()
        output.bias.zero_()
        output.weight[0, -1] = 0.8
        output.bias[0] = 0.1
    start = torch.tensor([0.0, 0.4, 0.75], dtype=torch.double, requires_grad=True)
    stop = torch.tensor([0.8, 1.1, 0.75], dtype=torch.double, requires_grad=True)
    event = torch.tensor([False, True, False])
    args = (torch.zeros(3, 1, dtype=torch.double), start, stop, [0] * 3, [0, 1, 0], event)
    if model_class is MultiStateModel:
        loss = model.negative_log_likelihood(*args)
    else:
        loss = model.negative_elbo(*args, beta=0)

    def rate(t):
        return torch.nn.functional.softplus(0.1 + 0.8 * t)

    # Independent quadrature of the known time-dependent hazard, including a zero-length spell.
    u = torch.linspace(0, 1, 1025, dtype=torch.double)
    duration = stop - start
    exposure = duration * torch.trapezoid(rate(start[:, None] + duration[:, None] * u), u)
    expected = (exposure - event * rate(stop).log()).mean()
    torch.testing.assert_close(loss, expected)
    grad_start, grad_stop = torch.autograd.grad(loss, (start, stop))
    torch.testing.assert_close(grad_start, -rate(start) / 3)
    torch.testing.assert_close(
        grad_stop, (rate(stop) - event * 0.8 * (0.1 + 0.8 * stop).sigmoid() / rate(stop)) / 3
    )


@pytest.mark.parametrize("model_class", [MultiStateModel, VariationalMultiStateModel])
def test_joint_prediction_uses_one_solve_and_reproduces_each_quantity(model_class, monkeypatch):
    torch.manual_seed(27)
    model = model_class.from_graph([[0, 1], [1, 0]], 2, hidden_sizes=[5]).double().eval()
    with torch.no_grad():
        model.odeblock.odefunc.net[-1].weight.normal_(std=0.2)
    x = torch.randn(3, 2, dtype=torch.double)
    times = [0.6, 0.0, 0.15, 0.6]
    calls = []
    solve = model.odeblock.trajectory

    def counted(*args):
        calls.append(None)
        return solve(*args)

    monkeypatch.setattr(model.odeblock, "trajectory", counted)
    rng = torch.get_rng_state()
    curves = model.predict_trajectory(x, times)
    assert len(calls) == 1
    for result, method in (
        (curves.probabilities, model.predict),
        (curves.generator, model.predict_hazard),
        (curves.cumulative_hazards, model.cumulative_hazards),
    ):
        torch.set_rng_state(rng)
        torch.testing.assert_close(result, method(x, times))
        assert result.shape == (4, 3, 2, 2)
        assert not result.requires_grad
