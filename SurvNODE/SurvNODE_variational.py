"""Original variational notebook API."""

from .dynamics import ODEBlock as _ODEBlock
from .SurvNODE import ODEFunc as _ODEFunc
from .variational import (
    Post,
    Prior,
    VariationalMultiStateModel,
    loss,
    normal_kl,
    sample_cumhaz,
    sample_latent,
    sample_probs,
)

__all__ = [
    "ODEBlock",
    "ODEFunc",
    "Post",
    "Prior",
    "VarSurvNODE",
    "loss",
    "normal_kl",
    "sample_cumhaz",
    "sample_latent",
    "sample_probs",
]


class VarSurvNODE(VariationalMultiStateModel):
    def forward(self, x, tstart, tstop, from_state, to_state, status):
        """Original one-based forward API with per-row KL divergence."""
        start, stop = self._intervals(x, tstart, tstop)
        origin, dest = self._states(x, from_state - 1), self._states(x, to_state - 1)
        event = self._status(x, status)
        memory, kl = self._posterior(x, stop, event)
        return (kl, *self._paper_terms(x, memory, start, stop, origin, dest))


class ODEFunc(_ODEFunc):
    def __init__(self, transition_matrix, num_in, num_latent, layers, p_dropout, softplus_beta=1.0):
        super().__init__(
            transition_matrix, num_in, num_latent, layers, softplus_beta, zero_output=True
        )

    def set(self, y0):
        self.set_y0(y0)


class ODEBlock(_ODEBlock):
    def forward(self, y0, tinterval):
        return self.trajectory(y0, y0, tinterval)
