"""Deterministic multistate models and shared observation/prediction logic."""

from typing import NamedTuple

import torch
from torch import Tensor, nn

from .dynamics import Encoder, ODEBlock, ODEFunc


class Trajectory(NamedTuple):
    """Curves from one solve, each shaped (time, batch, source, destination)."""

    probabilities: Tensor
    generator: Tensor
    cumulative_hazards: Tensor


class _BaseModel(nn.Module):
    def __init__(self, odeblock):
        super().__init__()
        self.odeblock = odeblock
        self.trans_dim = odeblock.trans_dim
        self.num_probs = odeblock.num_probs
        self.number_of_hazards = odeblock.number_of_hazards

    @property
    def transition_matrix(self):
        return self.odeblock.transition_matrix

    def _check_features(self, x):
        if x.ndim != 2 or not x.is_floating_point() or not x.shape[0]:
            raise ValueError("x must be a nonempty floating-point (batch, features) tensor")
        if x.shape[1] != self.odeblock.odefunc.num_in:
            raise ValueError("x has the wrong number of features")
        if not x.isfinite().all():
            raise ValueError("x must contain finite values")

    def _times(self, x, times):
        times = torch.as_tensor(times, device=x.device, dtype=x.dtype)
        if times.ndim != 1 or not times.numel() or not (times.isfinite() & (times >= 0)).all():
            raise ValueError("Times must be a nonempty vector of finite nonnegative values")
        return times

    def _intervals(self, x, start, stop):
        self._check_features(x)
        start, stop = self._times(x, start), self._times(x, stop)
        if start.shape != (len(x),) or stop.shape != start.shape or (stop < start).any():
            raise ValueError("Provide one interval per row with start <= stop")
        return start, stop

    def _states(self, x, ids):
        ids = torch.as_tensor(ids, device=x.device)
        if ids.dtype not in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
            raise ValueError("State indices must be integers")
        if ids.shape != (len(x),) or ((ids < 0) | (ids >= self.trans_dim)).any():
            raise ValueError("Provide one in-range state index per row")
        return ids.long()

    def _status(self, x, event):
        event = torch.as_tensor(event, device=x.device)
        if event.shape != (len(x),) or not ((event == 0) | (event == 1)).all():
            raise ValueError("Provide one binary event indicator per row")
        return event.bool()

    def _observations(self, x, origin, dest, event):
        origin, dest = self._states(x, origin), self._states(x, dest)
        event = self._status(x, event)
        if (event & (self.transition_matrix[origin, dest] != 1)).any():
            raise ValueError("An observed jump must follow an allowed directed edge")
        return origin, dest, event

    def _predict_memory(self, x):
        raise NotImplementedError

    def transition_probabilities(self, x: Tensor, start: Tensor, stop: Tensor) -> Tensor:
        """Return differentiable P(start, stop) for each row, shape (batch, K, K)."""
        start, stop = self._intervals(x, start, stop)
        memory = self._predict_memory(x)
        return self.odeblock.interval_probabilities(
            memory, self.odeblock.context(memory, x), start, stop
        )

    def forward(self, x: Tensor, start: Tensor, stop: Tensor) -> Tensor:
        return self.transition_probabilities(x, start, stop)

    def _solve_grid(self, x, times):
        self._check_features(x)
        times = self._times(x, times)
        grid, inverse = torch.unique(torch.cat((times.new_zeros(1), times)), return_inverse=True)
        memory = self._predict_memory(x)
        block = self.odeblock
        context = block.context(memory, x)
        states = block.trajectory(memory, context, grid)
        return states, context, grid, inverse[1:]

    def _forward_matrix(self, states):
        return states[..., : self.num_probs].unflatten(-1, (self.trans_dim, self.trans_dim))

    def _cumulative_matrix(self, states):
        rates = states.narrow(-1, 2 * self.num_probs, self.number_of_hazards)
        return self.odeblock.odefunc.rate_matrix(rates, diagonal=False)

    def _generator(self, states, context, grid):
        func = self.odeblock.odefunc
        rates, _ = func.coefficients(grid[:, None, None], states, context)
        return func.rate_matrix(rates, diagonal=True)

    @torch.no_grad()
    def predict_trajectory(self, x: Tensor, times: Tensor) -> Trajectory:
        """Predict all three curves at the requested times from the same initial memory."""
        states, context, grid, order = self._solve_grid(x, times)
        return Trajectory(
            probabilities=self._forward_matrix(states)[order],
            generator=self._generator(states, context, grid)[order],
            cumulative_hazards=self._cumulative_matrix(states)[order],
        )

    @torch.no_grad()
    def predict(self, x: Tensor, tvec: Tensor) -> Tensor:
        """Return P(0,t) of shape (time, batch, source, destination)."""
        states, _, _, order = self._solve_grid(x, tvec)
        return self._forward_matrix(states)[order]

    @torch.no_grad()
    def predict_hazard(self, x: Tensor, tvec: Tensor) -> Tensor:
        """Return the instantaneous generator Q(t), including its diagonal."""
        states, context, grid, order = self._solve_grid(x, tvec)
        return self._generator(states, context, grid)[order]

    @torch.no_grad()
    def cumulative_hazards(self, x: Tensor, times: Tensor) -> Tensor:
        """Return integrated off-diagonal rates at exactly the requested times."""
        states, _, _, order = self._solve_grid(x, times)
        return self._cumulative_matrix(states)[order]

    @torch.no_grad()
    def predict_cumhazard(self, x, tvec):
        """Historical output grid: sorted unique requested times, including zero."""
        states, _, _, _ = self._solve_grid(x, tvec)
        return self._cumulative_matrix(states)

    def _paper_endpoints(self, x, memory, start, stop):
        context = self.odeblock.context(memory, x)
        # A common origin at time zero is the known initial condition. Likewise
        # a common stop already supplies the terminal regularizer's state.
        has_entry = start.requires_grad or bool(start.any())
        extra_terminal = stop.requires_grad or not torch.all(stop == stop[0])
        targets = [start, stop] if has_entry else [stop]
        if extra_terminal:
            targets.append(stop.max().expand_as(stop))
        count = len(targets)
        states = self.odeblock.endpoints(
            memory.repeat(count, 1), context.repeat(count, 1), torch.cat(targets)
        )
        parts = list(states.chunk(count))
        if not has_entry:
            parts.insert(0, self.odeblock.initial_state(memory))
        if not extra_terminal:
            parts.append(parts[-1])
        return context, parts

    def _transition(self, left, right, start, stop):
        backward = left[:, self.num_probs : 2 * self.num_probs].unflatten(
            -1, (self.trans_dim, self.trans_dim)
        )
        matrix = backward @ self._forward_matrix(right)
        identity = torch.eye(self.trans_dim, dtype=matrix.dtype, device=matrix.device)
        return torch.where((start == stop)[:, None, None], identity, matrix)

    def _paper_terms(self, x, memory, start, stop, origin, dest):
        context, (left, right, last) = self._paper_endpoints(x, memory, start, stop)
        rows = torch.arange(len(x), device=x.device)
        stay = self._transition(left, right, start, stop)[rows, origin, origin]
        func = self.odeblock.odefunc
        rates, _ = func.coefficients(stop[:, None], right, context)
        hazard = func.rate_matrix(rates, diagonal=False)[rows, origin, dest]
        rates, drift = func.coefficients(stop.max(), last, context)
        terminal = drift if func.direct_covariates else torch.cat((rates, drift), 1)
        return stay, hazard, terminal

    def _exact_nll(self, x, memory, start, stop, origin, dest, event):
        context = self.odeblock.context(memory, x)
        right, exposure = self.odeblock.spell_endpoint(memory, context, start, stop, origin)
        func = self.odeblock.odefunc
        log_rate = func.log_jump_rates(stop[:, None], right, context, origin, dest)
        return (exposure - log_rate.masked_fill(~event, 0)).mean()


class MultiStateModel(_BaseModel):
    """Neural ODE with a deterministic covariate encoder."""

    def __init__(self, odeblock, encoder):
        super().__init__(odeblock)
        self.encoder = encoder

    @classmethod
    def from_graph(
        cls,
        transition_matrix,
        n_features: int,
        *,
        memory_size: int = 8,
        hidden_sizes=(32, 32),
        direct_covariates: bool = False,
        dropout: float = 0.0,
        rtol: float = 1e-8,
        atol: float = 1e-8,
    ):
        """Build a model from a square adjacency matrix in state-index order."""
        func = ODEFunc(
            transition_matrix,
            n_features,
            memory_size,
            hidden_sizes,
            direct_covariates=direct_covariates,
            zero_output=direct_covariates,
        )
        encoder = Encoder(n_features, memory_size, hidden_sizes, [dropout] * len(hidden_sizes))
        return cls(ODEBlock(func, rtol=rtol, atol=atol), encoder).to(func.transition_matrix.device)

    def _predict_memory(self, x):
        return self.encoder(x)

    def negative_log_likelihood(self, x, start, stop, origin, destination, event):
        """Mean exact-jump NLL for fully observed spells, with zero-based states.

        One row is one uninterrupted spell. A censored row uses only its origin
        and exposure time. The destination can be any valid state on that row.
        """
        start, stop = self._intervals(x, start, stop)
        origin, dest, event = self._observations(x, origin, destination, event)
        return self._exact_nll(x, self.encoder(x), start, stop, origin, dest, event)

    def panel_nll(self, x, start, stop, origin, destination):
        """Mean negative log P_ij(start, stop) for panel-observed endpoints."""
        origin, dest = self._states(x, origin), self._states(x, destination)
        probabilities = self.transition_probabilities(x, start, stop)
        rows = torch.arange(len(x), device=x.device)
        p = probabilities[rows, origin, dest]
        return -p.log().mean()


def _legacy_rows(model, x, start, stop, origin, dest, status):
    """Select allowed candidate-transition rows in notebook-format data."""
    start, stop = model._intervals(x, start, stop)
    origin, dest = model._states(x, origin - 1), model._states(x, dest - 1)
    status = model._status(x, status).to(x.dtype)
    keep = model.transition_matrix[origin, dest] == 1
    if not keep.any():
        raise ValueError("No allowed candidate transitions in this batch")
    return x[keep], start[keep], stop[keep], origin[keep] + 1, dest[keep] + 1, status[keep]


def loss(odesurv, x, Tstart, Tstop, From, To, trans, status, mu=1e-4):
    """Original one-based objective and terminal regularizer."""
    x, start, stop, origin, dest, status = _legacy_rows(odesurv, x, Tstart, Tstop, From, To, status)
    stay, hazard, terminal = odesurv(x, start, stop, origin, dest)
    nll = -(stay.log() + hazard.masked_fill(status == 0, 1).log()).mean()
    reg = terminal.norm(dim=1).mean()
    return nll + mu * reg, nll, reg
