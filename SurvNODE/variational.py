"""Gaussian initial-memory model with conditional prior and posterior encoders."""

import numpy as np
import torch

from .dynamics import Encoder, ODEBlock, ODEFunc
from .models import _BaseModel, _legacy_rows


class Prior(Encoder):
    """Encode baseline covariates into Gaussian parameters."""


class Post(Encoder):
    """Encode stop time, event indicator and covariates into Gaussian parameters."""

    def __init__(self, num_in, num_latent, layers, p_dropout):
        super().__init__(num_in + 2, num_latent, layers, p_dropout)
        self.num_in = num_in


def normal_kl(mu1, lv1, mu2, lv2):
    """Elementwise KL(q || p) for normals parameterized by mean and log variance."""
    return 0.5 * (lv2 - lv1 + (lv1 - lv2).exp() + (mu1 - mu2).square() * (-lv2).exp() - 1)


def _draw(mean, logvar):
    return mean + (0.5 * logvar).exp() * torch.randn_like(mean)


class VariationalMultiStateModel(_BaseModel):
    """Variational SurvNODE with one latent draw per observation row."""

    def __init__(self, odeblock, prior_mean, prior_var, post_mean, post_var):
        super().__init__(odeblock)
        self.prior_mean, self.prior_var = prior_mean, prior_var
        self.post_mean, self.post_var = post_mean, post_var

    @classmethod
    def from_graph(
        cls,
        transition_matrix,
        n_features: int,
        *,
        memory_size: int = 8,
        hidden_sizes=(32, 32),
        dropout: float = 0.0,
        rtol: float = 1e-8,
        atol: float = 1e-8,
    ):
        """Build a Gaussian prior and posterior with the specified memory size."""
        if memory_size < 1:
            raise ValueError("The variational model requires at least one memory state")
        args = (n_features, memory_size, hidden_sizes, [dropout] * len(hidden_sizes))
        func = ODEFunc(transition_matrix, n_features, memory_size, hidden_sizes, zero_output=True)
        return cls(
            ODEBlock(func, rtol=rtol, atol=atol),
            Prior(*args),
            Prior(*args),
            Post(*args),
            Post(*args),
        ).to(func.transition_matrix.device)

    def _predict_memory(self, x):
        return _draw(self.prior_mean(x), self.prior_var(x))

    def _posterior(self, x, stop, event):
        data = torch.cat((stop[:, None], event[:, None].to(x.dtype), x), 1)
        mean, logvar = self.post_mean(data), self.post_var(data)
        kl = normal_kl(mean, logvar, self.prior_mean(x), self.prior_var(x)).sum(-1)
        return _draw(mean, logvar), kl

    @torch.no_grad()
    def sample_latent(self, x):
        """Return x and a sample from the conditional prior."""
        self._check_features(x)
        return x, self._predict_memory(x)

    def negative_elbo(self, x, start, stop, origin, destination, event, *, beta=1.0):
        """Single-sample exact-spell negative ELBO with zero-based states."""
        start, stop = self._intervals(x, start, stop)
        origin, dest, event = self._observations(x, origin, destination, event)
        memory, kl = self._posterior(x, stop, event)
        return self._exact_nll(x, memory, start, stop, origin, dest, event) + beta * kl.mean()


def _sample_counts(inner, outer):
    if not all(isinstance(n, int) and n > 0 for n in (inner, outer)):
        raise ValueError("Sample counts must be positive integers")


def loss(
    odesurv,
    x,
    Tstart,
    Tstop,
    From,
    To,
    trans,
    status,
    mu=1e-4,
    beta=1.0,
    inner_samples=1,
    outer_samples=1,
):
    """Monte Carlo notebook objective, returning total, NLL, KL and regularizer."""
    _sample_counts(inner_samples, outer_samples)
    rows = _legacy_rows(odesurv, x, Tstart, Tstop, From, To, status)
    x, *columns = rows
    args = (x.repeat(inner_samples, 1), *(v.repeat(inner_samples) for v in columns))
    components = []
    for _ in range(outer_samples):
        kl, stay, hazard, terminal = odesurv(*args)
        nll = -(stay.log() + hazard.masked_fill(args[-1] == 0, 1).log()).mean()
        drift = terminal[:, odesurv.number_of_hazards :]
        reg = drift.norm(dim=1).mean() / drift.shape[1]
        components.append(torch.stack((nll, kl.mean(), reg)))
    nll, kl, reg = torch.stack(components).mean(0)
    return nll + beta * kl + mu * reg, nll, kl, reg


def _summary(samples):
    draws = torch.cat(samples).cpu().numpy()
    lower, upper = np.percentile(draws, (5, 95), axis=0)
    return draws.mean(0), lower, upper


@torch.no_grad()
def sample_probs(odesurv, x, initial, points=500, inner_samples=1, outer_samples=1, multiplier=1.0):
    """Summarize prior draws of state-zero occupation, as in the original helper."""
    _sample_counts(inner_samples, outer_samples)
    times = torch.linspace(0, multiplier, points, device=x.device, dtype=x.dtype)
    xrep = x.repeat(inner_samples, 1)
    initial = torch.as_tensor(initial, device=x.device, dtype=x.dtype)
    samples = []
    for _ in range(outer_samples):
        probs = odesurv.predict(xrep, times)
        curves = probs[..., 0] @ initial
        samples.append(curves.T.reshape(inner_samples, len(x), points))
    return _summary(samples)


@torch.no_grad()
def sample_cumhaz(odesurv, x, points=500, inner_samples=1, outer_samples=1):
    """Summarize edge cumulative hazards (batch, time, edge), squeezing a sole edge."""
    _sample_counts(inner_samples, outer_samples)
    times = torch.linspace(0, 1, points, device=x.device, dtype=x.dtype)
    samples = []
    for _ in range(outer_samples):
        cumulative = odesurv.cumulative_hazards(x.repeat(inner_samples, 1), times)
        rates = cumulative.flatten(-2).index_select(-1, odesurv.odeblock.odefunc.edge_index)
        curves = rates.transpose(0, 1).reshape(inner_samples, len(x), points, -1)
        samples.append(curves.squeeze(-1))
    return _summary(samples)


def sample_latent(odesurv, xin, inner_samples=1, outer_samples=1):
    """Return all sampled covariate and latent rows as tensors."""
    _sample_counts(inner_samples, outer_samples)
    x = xin.repeat(inner_samples, 1)
    draws = [odesurv.sample_latent(x) for _ in range(outer_samples)]
    return tuple(torch.cat(column) for column in zip(*draws))
