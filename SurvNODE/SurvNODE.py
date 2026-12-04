"""Original deterministic notebook API."""

from .dynamics import Encoder, ODEBlock
from .dynamics import ODEFunc as _ODEFunc
from .models import MultiStateModel, loss

__all__ = ["Encoder", "ODEBlock", "ODEFunc", "SurvNODE", "loss"]


class SurvNODE(MultiStateModel):
    def forward(self, x, tstart, tstop, from_state, to_state):
        """One-based notebook API returning stay probability, jump rate and terminal terms."""
        start, stop = self._intervals(x, tstart, tstop)
        origin = self._states(x, from_state - 1)
        dest = self._states(x, to_state - 1)
        return self._paper_terms(x, self.encoder(x), start, stop, origin, dest)


class ODEFunc(_ODEFunc):
    """Also support evaluating a standalone RHS after setting its conditioning."""

    def set_y0(self, y0):
        self.y0 = y0

    def forward(self, t, y, context=None):
        if context is None:
            context = self.y0
        return super().forward(t, y, context)
