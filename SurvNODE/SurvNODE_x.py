"""Original direct-covariate notebook API."""

import torch

from .dynamics import Encoder, ODEBlock
from .dynamics import ODEFunc as _ODEFunc
from .models import loss
from .SurvNODE import SurvNODE

__all__ = ["Encoder", "ODEBlock", "ODEFunc", "SurvNODE", "loss", "make_norm", "rms_norm"]


class ODEFunc(_ODEFunc):
    def __init__(self, transition_matrix, num_in, num_latent, layers, softplus_beta=1.0):
        super().__init__(
            transition_matrix,
            num_in,
            num_latent,
            layers,
            softplus_beta,
            direct_covariates=True,
            zero_output=True,
        )

    def set_x(self, x):
        self.x = x

    def set_y0(self, y0):
        self.y0 = y0

    def forward(self, t, y, context=None):
        if context is None:
            context = torch.cat((self.y0, self.x), 1)
        return super().forward(t, y, context)


def rms_norm(tensor):
    return tensor.square().mean().sqrt()


def make_norm(state):
    size = state.numel()

    def norm(aug_state):
        return torch.maximum(
            rms_norm(aug_state[1 : 1 + size]), rms_norm(aug_state[1 + size : 1 + 2 * size])
        )

    return norm
