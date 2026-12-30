from dataclasses import dataclass
from typing import NamedTuple, override

import numpy as np

import drnb.embed.umap
from drnb.embed import fit_transform_embed
from drnb.embed.context import EmbedContext
from drnb.embed.umap.custom import CustomGradientUMAP, epoch_func
from drnb.types import EmbedResult


class PacUMAPGradientArgs(NamedTuple):
    """Parameters for the PacUMAP gradient.

    For squared distance ``d2`` and ``w = 1 / (1 + d2)``, the attractive cost
    is ``a / (1 + b * w)`` and the repulsive cost is ``gamma * w / (1 + w)``.
    """

    a: float
    b: float
    gamma: float = 1.0


def pacumap_grad_coeff_attr(d2: float, grad_args: PacUMAPGradientArgs) -> float:
    """Gradient coefficient for the attractive cost function in PacUMAP."""
    a = grad_args.a
    b = grad_args.b

    w = 1 / (1 + d2)
    bw1 = 1 + b * w
    grad_coeff = -2.0 * a * b * w * w
    grad_coeff /= bw1 * bw1
    return grad_coeff


def pacumap_grad_coeff_rep(d2: float, grad_args: PacUMAPGradientArgs) -> float:
    """Gradient coefficient for the repulsive cost function in PacUMAP."""
    w = 1 / (1 + d2)
    w1 = 1 + w
    grad_coeff = 2.0 * grad_args.gamma * w * w
    grad_coeff /= w1 * w1
    return grad_coeff


class PacUMAP(CustomGradientUMAP):
    """PacUMAP implementation."""

    @override
    def get_gradient_args(self):
        return PacUMAPGradientArgs(a=self._a, b=self._b, gamma=self.repulsion_strength)

    def __init__(self, **kwargs):
        if "anneal_lr" not in kwargs:
            kwargs["anneal_lr"] = True
        if "a" not in kwargs:
            kwargs["a"] = 1.0
        if "b" not in kwargs:
            kwargs["b"] = 10.0
        super().__init__(
            custom_epoch_func=epoch_func,
            custom_attr_func=pacumap_grad_coeff_attr,
            custom_rep_func=pacumap_grad_coeff_rep,
            **kwargs,
        )


@dataclass
class Pacumap(drnb.embed.umap.Umap):
    """Embedder for PacUMAP."""

    @override
    def embed_impl(
        self, x: np.ndarray, params: dict, ctx: EmbedContext | None = None
    ) -> EmbedResult:
        params = self.update_params(x, params, ctx)
        return fit_transform_embed(x, params, PacUMAP, "PacUMAP")
