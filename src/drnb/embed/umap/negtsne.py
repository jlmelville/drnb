from dataclasses import dataclass
from typing import NamedTuple, override

import numpy as np
from numba import prange
from umap.layouts import clip, rdist, tau_rand_int

import drnb.embed.umap
from drnb.embed import fit_transform_embed
from drnb.embed.context import EmbedContext
from drnb.embed.umap.custom import CustomGradientUMAP, worker_rng
from drnb.types import EmbedResult


class NegTsneGradientArgs(NamedTuple):
    """Parameters for Neg-t-SNE gradients."""

    z_bar: np.float32
    gamma: np.float32


def negtsne_grad_coeff_attr(
    dist_squared: float, grad_args: NegTsneGradientArgs
) -> float:
    w = 1 / (1 + dist_squared)
    grad_coeff = -2.0 * grad_args.gamma * w
    grad_coeff /= w + grad_args.gamma
    return float(grad_coeff)


def negtsne_grad_coeff_rep(
    dist_squared: float, grad_args: NegTsneGradientArgs
) -> float:
    w = 1 / (1 + dist_squared)
    grad_coeff = 2.0 * w * w
    grad_coeff /= w + grad_args.gamma
    return float(grad_coeff)


def negtsne_epoch_func(
    head_embedding,
    tail_embedding,
    head,
    tail,
    n_vertices,
    epochs_per_sample,
    rng_state,
    dim,
    move_other,
    epochs_per_negative_sample,
    epoch_of_next_negative_sample,
    epoch_of_next_sample,
    n,
    alpha,
    grad_coeff_attr,
    grad_coeff_rep,
    grad_args,
):
    """Perform a single Neg-t-SNE epoch update."""
    z_bar_xi = 2.0 * grad_args.z_bar / (n_vertices * (n_vertices - 1))

    for i in prange(epochs_per_sample.shape[0]):
        if epoch_of_next_sample[i] > n:
            continue
        n_neg_samples = int(
            (n - epoch_of_next_negative_sample[i]) / epochs_per_negative_sample[i]
        )
        epoch_of_next_sample[i] += epochs_per_sample[i]
        epoch_of_next_negative_sample[i] += (
            n_neg_samples * epochs_per_negative_sample[i]
        )
        # The draw count belongs to this edge, even during parallel updates.
        edge_args = NegTsneGradientArgs(
            grad_args.z_bar, np.float32(z_bar_xi * n_neg_samples)
        )

        j = head[i]
        k = tail[i]

        current = head_embedding[j]
        other = tail_embedding[k]

        dist_squared = rdist(current, other)

        if dist_squared > 0.0:
            grad_coeff = grad_coeff_attr(dist_squared, edge_args)
        else:
            grad_coeff = 0.0

        for d in range(dim):
            grad_d = clip(grad_coeff * (current[d] - other[d]))

            current[d] += grad_d * alpha
            if move_other:
                other[d] += -grad_d * alpha

        state = worker_rng(rng_state)
        for _ in range(n_neg_samples):
            k = tau_rand_int(state) % n_vertices
            if j == k:
                continue

            other = tail_embedding[k]

            dist_squared = rdist(current, other)

            if dist_squared == 0.0:
                # Without this separation, annealed Neg-t-SNE can collapse.
                for d in range(dim):
                    current[d] += 4.0 * alpha
                continue

            grad_coeff = grad_coeff_rep(dist_squared, edge_args)
            for d in range(dim):
                grad_d = clip(grad_coeff * (current[d] - other[d]))
                current[d] += grad_d * alpha


class NegTSNE(CustomGradientUMAP):
    """Neg-t-SNE implementation."""

    @override
    def get_gradient_args(self):
        return NegTsneGradientArgs(
            z_bar=np.float32(self.repulsion_strength), gamma=np.float32(0)
        )

    def __init__(self, **kwargs):
        if "anneal_lr" not in kwargs:
            kwargs["anneal_lr"] = False
        super().__init__(
            custom_attr_func=negtsne_grad_coeff_attr,
            custom_rep_func=negtsne_grad_coeff_rep,
            custom_epoch_func=negtsne_epoch_func,
            **kwargs,
        )


@dataclass
class NegTsne(drnb.embed.umap.Umap):
    """Embedder for Neg-t-SNE."""

    @override
    def embed_impl(
        self, x: np.ndarray, params: dict, ctx: EmbedContext | None = None
    ) -> EmbedResult:
        params = self.update_params(x, params, ctx)
        return fit_transform_embed(x, params, NegTSNE, "Neg-t-SNE")
