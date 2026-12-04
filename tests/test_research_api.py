"""Compatibility checks for the constructors and calls used by the paper notebooks."""

import importlib
import math

import pytest
import torch


@pytest.fixture(params=["SurvNODE", "SurvNODE_x", "SurvNODE_variational"])
def research(request):
    module = importlib.import_module("SurvNODE." + request.param)
    graph = torch.tensor([[float("nan"), 1, 1], [0, 0, 1], [0, 0, 0]])
    args = (2, 2, [6], [0.0])
    if request.param == "SurvNODE_variational":
        block = module.ODEBlock(module.ODEFunc(graph, 2, 2, [8], []))
        model = module.VarSurvNODE(
            block,
            module.Prior(*args),
            module.Prior(*args),
            module.Post(*args),
            module.Post(*args),
        )
    else:
        block = module.ODEBlock(module.ODEFunc(graph, 2, 2, [8]))
        model = module.SurvNODE(block, module.Encoder(*args))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    return module, model


def test_constant_generator_predictions(research):
    _, model = research
    x = torch.zeros(2, 2)
    times = torch.tensor([0.0, 0.125, 0.75])
    rates = torch.tensor([[0, 1, 1], [0, 0, 1], [0, 0, 0]]) * math.log(2)
    generator = rates - torch.diag(rates.sum(1))
    expected = torch.matrix_exp(times[:, None, None] * generator)
    probs = model.predict(x, times)
    torch.testing.assert_close(probs, expected[:, None].expand_as(probs))
    cumulative = model.predict_cumhazard(x, times[1:])
    torch.testing.assert_close(
        cumulative, (times[:, None, None, None] * rates).expand_as(cumulative)
    )


def test_delayed_entry_censoring_and_regularization(research):
    module, model = research
    x = torch.zeros(4, 2)
    start = torch.tensor([0.25, 0.0, 0.25, 0.0])
    stop = torch.tensor([0.75, 0.5, 0.75, 0.1])
    origin = torch.tensor([2, 1, 1, 3], dtype=torch.int32)
    dest = torch.tensor([3, 3, 2, 1], dtype=torch.int32)
    status = torch.tensor([1.0, 0.0, 1.0, 0.0])
    # The historical loss filters the impossible 3 -> 1 candidate row.
    result = module.loss(model, x, start, stop, origin, dest, None, status)
    rate = math.log(2.0)
    expected = (2.5 * rate - 2 * math.log(rate)) / 3
    torch.testing.assert_close(result[1], torch.tensor(expected))
    if module.__name__.endswith("variational"):
        assert len(result) == 4
        assert result[2].item() == result[3].item() == 0.0
    else:
        expected_reg = 0.0 if module.__name__.endswith("_x") else math.sqrt(3) * rate
        torch.testing.assert_close(result[-1], torch.tensor(expected_reg))
    result[0].backward()
    assert torch.isfinite(model.odeblock.odefunc.net[-1].bias.grad).all()
