from dataclasses import dataclass
from typing import override

import numpy as np
from scipy.linalg import orth
from sklearn.decomposition import PCA

from drnb.embed.context import EmbedContext

from .base import EmbeddingEval, EvalResult


@dataclass
class GlobalScore(EmbeddingEval):
    """Compare linear reconstruction from an embedding with PCA (see global_score)."""

    @override
    def evaluate(
        self, X: np.ndarray, coords: np.ndarray, ctx: EmbedContext | None = None
    ) -> EvalResult:
        return EvalResult(
            eval_type="GS",
            label=str(self),
            info={},
            value=global_score(X, coords),
        )

    def __str__(self):
        return "Global Score Evaluation"


def global_loss(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Compute the global structure preservation error between X and Y.

    This function measures how well Y (after mean-centering) can
    linearly reconstruct X (also mean-centered). It finds the least
    squares linear transformation A mapping Y to X, then returns
    the mean squared error between X and Y @ A. A lower value
    indicates better preservation of global structure.

    Used in Trimap: https://github.com/eamid/trimap/blob/master/trimap/trimap_.py
    """
    centered, _ = _center_input(X)
    return _projection_loss(centered, Y)


def _center_input(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Accumulate and subtract in float64, rounding only the centered values.
    # Keep the working matrix and the PCA tolerance at the input precision.
    mean = X.mean(axis=0, dtype=np.float64)
    dtype = np.float32 if X.dtype == np.float32 else np.float64
    centered = np.empty_like(X, dtype=dtype)
    np.subtract(X, mean, out=centered)
    return centered, mean


def _projection_loss(centered: np.ndarray, Y: np.ndarray) -> float:
    # Project onto the span of Y even when some coordinates are redundant.
    basis = orth(Y - Y.mean(axis=0, dtype=np.float64))
    residual = basis @ (basis.T @ centered)
    residual -= centered
    return float(np.mean(np.square(residual, out=residual)))


def global_score(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Compare the global structure preservation of Y against a PCA baseline.

    The function performs PCA on X to obtain Y_pca (same dimension as Y),
    computes their respective global_loss values, and returns an
    exponential comparison score:

        exp( -(global_loss(X, Y) - global_loss(X, Y_pca)) / global_loss(X, Y_pca) )

    A score of 1 matches the fitted PCA baseline. A lower score indicates
    greater reconstruction loss. The randomized PCA solver can yield a
    suboptimal baseline, so a score above 1 is possible. If the unexplained
    fraction of variance is at or below machine precision, return NaN.
    """
    n_dims = Y.shape[1]
    if n_dims >= min(X.shape[0] - 1, X.shape[1]) or np.array_equal(
        X.min(axis=0), X.max(axis=0)
    ):
        return np.nan

    # Center before PCA so that the covariance solver avoids large raw moments.
    centered, mean = _center_input(X)
    pca = PCA(n_components=n_dims, random_state=42, copy=False)
    Y_pca = pca.fit_transform(centered)
    # PCA may overwrite its input. Restore it in place for both projections.
    np.subtract(X, mean, out=centered)
    variance = (
        np.einsum("ij,ij->", centered, centered, dtype=np.float64) / centered.size
    )
    gs_pca = _projection_loss(centered, Y_pca)
    if gs_pca <= np.finfo(Y_pca.dtype).eps * variance:
        return np.nan
    gs_emb = _projection_loss(centered, Y)
    return float(np.exp(-(gs_emb - gs_pca) / gs_pca))
