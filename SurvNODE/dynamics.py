"""Neural transition rates and differentiable Kolmogorov equations."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchdiffeq import odeint


def _network(inputs, outputs, widths, activation, dropout=None):
    if dropout is not None and len(dropout) != len(widths):
        raise ValueError("Provide one dropout probability per hidden layer")
    layers = []
    for i, width in enumerate(widths):
        if width < 1:
            raise ValueError("Hidden widths must be positive")
        layers.extend([nn.Linear(inputs, width), activation()])
        if dropout is not None:
            layers.append(nn.Dropout(dropout[i]))
        inputs = width
    layers.append(nn.Linear(inputs, outputs))
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.normal_(layer.weight, std=0.1)
            nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers)


class Encoder(nn.Module):
    """Map baseline features to initial memory coordinates."""

    def __init__(self, num_in, num_latent, layers, p_dropout):
        super().__init__()
        self.net = _network(num_in, num_latent, layers, nn.ReLU, p_dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class ODEFunc(nn.Module):
    """Evaluate the generator and memory drift on a fixed directed graph."""

    _version = 2  # v1 research checkpoints contained only neural weights.

    def __init__(
        self,
        transition_matrix,
        num_in: int,
        num_latent: int,
        layers: Sequence[int],
        softplus_beta: float = 1.0,
        *,
        direct_covariates: bool = False,
        zero_output: bool = False,
    ):
        super().__init__()
        matrix = torch.as_tensor(transition_matrix).detach().clone()
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("transition_matrix must be square")
        if not ((matrix == 0) | (matrix == 1) | matrix.isnan()).all():
            raise ValueError("Use 1 for allowed edges and 0 or NaN elsewhere")
        edges = matrix == 1
        if edges.diagonal().any() or not edges.any():
            raise ValueError("Specify at least one off-diagonal edge and no self-edges")
        if num_in < 0 or num_latent < 0:
            raise ValueError("Use nonnegative feature and memory sizes")
        if not math.isfinite(softplus_beta) or softplus_beta <= 0:
            raise ValueError("softplus_beta must be finite and positive")
        self.register_buffer("transition_matrix", matrix, persistent=False)
        edge_index = edges.flatten().nonzero().flatten()
        self.register_buffer("edge_index", edge_index)
        self.trans_dim = matrix.shape[0]
        self.num_probs = self.trans_dim**2
        self.number_of_hazards = edge_index.numel()
        self.register_buffer("edge_sources", edge_index // self.trans_dim, persistent=False)
        edge_lookup = torch.zeros_like(edges, dtype=torch.long)
        edge_lookup[edges] = torch.arange(edge_index.numel(), device=matrix.device)
        self.register_buffer("edge_lookup", edge_lookup, persistent=False)
        self.num_in = num_in
        self.num_latent = num_latent
        self.direct_covariates = direct_covariates
        self.softplus_beta = softplus_beta
        self.state_size = 2 * self.num_probs + self.number_of_hazards + num_latent
        context_size = num_latent + (num_in if direct_covariates else 0)
        self.net = _network(
            self.state_size + context_size + 1,
            self.number_of_hazards + num_latent,
            layers,
            nn.Tanh,
        )
        if zero_output:
            nn.init.zeros_(self.net[-1].weight)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        key = prefix + "edge_index"
        if key in state_dict:
            if not torch.equal(state_dict[key].cpu(), self.edge_index.cpu()):
                raise RuntimeError("The checkpoint transition graph differs from the model graph")
        elif local_metadata.get("version", 1) < 2:
            # Old state_dicts require the user to reconstruct the original graph.
            state_dict[key] = self.edge_index
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)

    def rate_matrix(self, rates: Tensor, *, diagonal: bool) -> Tensor:
        """Expand row-major edge rates with arbitrary leading dimensions."""
        flat = rates.new_zeros((*rates.shape[:-1], self.num_probs))
        flat.index_copy_(-1, self.edge_index, rates)
        matrix = flat.unflatten(-1, (self.trans_dim, self.trans_dim))
        if diagonal:
            matrix = matrix - torch.diag_embed(matrix.sum(-1))
        return matrix

    def _network_output(self, time: Tensor, state: Tensor, context: Tensor):
        time = time.expand(*state.shape[:-1], 1)
        values = self.net(torch.cat((state, context.expand(*state.shape[:-1], -1), time), -1))
        return values.split((self.number_of_hazards, self.num_latent), dim=-1)

    def coefficients(self, time: Tensor, state: Tensor, context: Tensor):
        logits, drift = self._network_output(time, state, context)
        return F.softplus(logits, beta=self.softplus_beta), drift

    def log_jump_rates(self, time, state, context, origin, destination):
        """Gather observed edge logits and evaluate log-softplus without underflow."""
        logits, _ = self._network_output(time, state, context)
        edge = self.edge_lookup[origin, destination]
        selected = logits.gather(1, edge[:, None]).squeeze(1)
        beta = self.softplus_beta
        # Below this point log(softplus(x)) = beta*x - log(beta) to working precision.
        cutoff = math.log(torch.finfo(selected.dtype).eps) / beta
        regular = F.softplus(selected.clamp_min(cutoff), beta=beta).log()
        return torch.where(selected < cutoff, beta * selected - math.log(beta), regular)

    def derivatives(self, time: Tensor, state: Tensor, context: Tensor):
        rates, drift = self.coefficients(time, state, context)
        generator = self.rate_matrix(rates, diagonal=True)
        shape = (self.trans_dim, self.trans_dim)
        forward = state[:, : self.num_probs].unflatten(-1, shape)
        backward = state[:, self.num_probs : 2 * self.num_probs].unflatten(-1, shape)
        derivative = torch.cat(
            ((forward @ generator).flatten(1), -(generator @ backward).flatten(1), rates, drift), 1
        )
        return derivative, generator

    def forward(self, time: Tensor, state: Tensor, context: Tensor) -> Tensor:
        return self.derivatives(time, state, context)[0]


class ODEBlock(nn.Module):
    """Solve with per-call conditioning and configurable Dormand-Prince tolerances."""

    def __init__(self, odefunc: ODEFunc, *, rtol: float = 1e-8, atol: float = 1e-8):
        super().__init__()
        if not all(math.isfinite(v) and v > 0 for v in (rtol, atol)):
            raise ValueError("Solver tolerances must be finite and positive")
        self.odefunc = odefunc
        self.rtol, self.atol = rtol, atol
        self.num_probs = odefunc.num_probs
        self.trans_dim = odefunc.trans_dim
        self.number_of_hazards = odefunc.number_of_hazards

    @property
    def transition_matrix(self):
        return self.odefunc.transition_matrix

    def context(self, memory, x):
        if self.odefunc.direct_covariates:
            return torch.cat((memory, x), -1)
        return memory

    def initial_state(self, memory):
        identity = torch.eye(self.trans_dim, device=memory.device, dtype=memory.dtype)
        identity = identity.flatten().expand(memory.shape[0], -1)
        zeros = memory.new_zeros(memory.shape[0], self.number_of_hazards)
        return torch.cat((identity, identity, zeros, memory), 1)

    def forward(self, y0, x, tinterval):
        context = self.context(y0, x)
        return self.trajectory(y0, context, tinterval)

    def trajectory(self, y0, context, tinterval):
        return odeint(
            lambda t, y: self.odefunc(t, y, context),
            self.initial_state(y0),
            tinterval,
            method="dopri5",
            rtol=self.rtol,
            atol=self.atol,
        )

    def endpoints(self, memory, context, times):
        """Evaluate one endpoint per row by changing clocks to u in [0, 1].

        For row b, t = u * times[b] and dy/du = times[b] * dy/dt.
        The network still receives absolute time. Only two solver outputs are
        materialized even when every observation has a different endpoint.
        """
        duration = times.reshape(-1, 1)

        def rhs(u, state):
            return duration * self.odefunc(u * duration, state, context)

        return odeint(
            rhs,
            self.initial_state(memory),
            times.new_tensor([0.0, 1.0]),
            method="dopri5",
            rtol=self.rtol,
            atol=self.atol,
        )[-1]

    def interval_probabilities(self, memory, context, start, stop):
        """Integrate P(s,t) from identity while continuing the absolute-time dynamics.

        This avoids multiplying a potentially ill-conditioned inverse by P(0,t).
        The neural rates still see the full state evolved from time zero.
        """
        shape = (self.trans_dim, self.trans_dim)
        if not start.requires_grad and not start.any():
            right = self.endpoints(memory, context, stop)
            return right[:, : self.num_probs].unflatten(-1, shape)
        identity = torch.eye(self.trans_dim, dtype=memory.dtype, device=memory.device)
        identity = identity.expand(len(memory), -1, -1)
        _, conditional = self._continue_interval(memory, context, start, stop, identity, torch.bmm)
        return conditional

    def spell_endpoint(self, memory, context, start, stop, origin):
        """Return the state at exit and the integrated exit rate over each spell."""
        if not start.requires_grad and not start.any():
            right = self.endpoints(memory, context, stop)
            cumulative = right.narrow(1, 2 * self.num_probs, self.number_of_hazards)
            exposure = cumulative.masked_fill(origin[:, None] != self.odefunc.edge_sources, 0)
            return right, exposure.sum(1)

        rows = torch.arange(len(origin), device=origin.device)

        def exit_rate(_, generator):
            return -generator[rows, origin, origin].unsqueeze(1)

        # Start the scalar integral at zero even when the absolute-time dynamics
        # already contain large cumulative hazards at delayed entry.
        right, exposure = self._continue_interval(
            memory, context, start, stop, memory.new_zeros((len(memory), 1)), exit_rate
        )
        return right, exposure.squeeze(1)

    def _continue_interval(self, memory, context, start, stop, initial, auxiliary_rhs):
        """Evolve the neural state from entry alongside a conditional quantity."""
        left = self.endpoints(memory, context, start)
        duration = stop - start
        state_scale = duration[:, None]
        auxiliary_scale = duration.reshape((-1,) + (1,) * (initial.ndim - 1))

        def rhs(u, values):
            state, auxiliary = values
            derivative, generator = self.odefunc.derivatives(
                start[:, None] + u * state_scale, state, context
            )
            return state_scale * derivative, auxiliary_scale * auxiliary_rhs(auxiliary, generator)

        states, auxiliaries = odeint(
            rhs,
            (left, initial),
            start.new_tensor([0.0, 1.0]),
            method="dopri5",
            rtol=self.rtol,
            atol=self.atol,
        )
        return states[-1], auxiliaries[-1]
