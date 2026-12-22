"""Gaussian clusters, density contrasts and hierarchies. See NOTICE for sources."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from drnb.dataset import gaussnd
from drnb.synthetic._common import Sample, check_counts, check_scales, shuffled


def gaussian(
    n: int = 1_000, d: int = 50, *, elongated: bool = False, seed: int = 0
) -> Sample:
    """Draw a standard Gaussian, optionally dividing successive axes by 1, 2, ... d."""
    check_counts(n=n, d=d)
    x = gaussnd(n, d, seed=seed)
    if elongated:
        x /= np.arange(1, d + 1)
    return x, pd.DataFrame({"radius": np.linalg.norm(x, axis=1)})


def gaussian_clusters(
    per: int = 100,
    d: int | Sequence[int] = 50,
    *,
    centers: Sequence[float] = (0, 10),
    spreads: float | Sequence[float] = 1,
    seed: int = 0,
) -> Sample:
    """Draw equal-sized groups centered on axis one, in the order given.

    Give one dimension and spread for all groups or one per center. Extra
    coordinates in lower-dimensional groups are zero. Use coincident centers
    and unequal spreads for snedata's subset clusters.
    """
    check_counts(per=per, clusters=len(centers))
    dims = np.broadcast_to(d, len(centers))
    scales = np.broadcast_to(spreads, len(centers))
    if not np.isfinite(centers).all():
        raise ValueError("centers must be finite")
    for dim, scale in zip(dims, scales, strict=True):
        check_counts(d=dim)
        check_scales(spreads=scale)

    rng = np.random.default_rng(seed)
    x = np.zeros((len(centers), per, max(dims)))
    for group, center, dim, scale in zip(x, centers, dims, scales, strict=True):
        group[:, :dim] = rng.normal(0, scale, (per, dim))
        group[:, 0] += center
    return x.reshape(len(centers) * per, -1), pd.DataFrame(
        {
            "center": np.repeat(centers, per),
            "spread": np.repeat(scales, per),
            "dimension": np.repeat(dims, per),
            "cluster": np.repeat(np.arange(len(centers)), per),
        }
    )


def parallel_clusters(per: int = 100, *, noise: float = 0.03, seed: int = 0) -> Sample:
    """Two parallel diagonals offset by (per/5, -per/5), with noise scaled by per."""
    check_counts(per=per)
    check_scales(noise=noise)
    cluster = np.repeat([0, 1], per)
    step = np.tile(np.arange(per), 2)
    x = np.random.default_rng(seed).normal(0, noise * per, (2 * per, 2))
    x += step[:, None]
    x[per:] += np.array([per, -per]) / 5
    return x, pd.DataFrame({"step": step, "cluster": cluster})


def embdensity(
    background: int = 1_000, *, per: int = 250, spread: float = 0.1, seed: int = 0
) -> Sample:
    """Place two compact normal clusters in a uniform square (cluster 0)."""
    check_counts(background=background, per=per)
    check_scales(spread=spread)
    rng = np.random.default_rng(seed)
    x = np.vstack(
        (
            rng.uniform(-5, 5, (background, 2)),
            rng.normal((0, 2.5), spread, (per, 2)),
            rng.normal((0, -2.5), spread, (per, 2)),
        )
    )
    cluster = np.repeat([0, 1, 2], [background, per, per])
    color = np.array(["#666666", "#1f77b4", "#d62728"])[cluster]
    return x, pd.DataFrame({"cluster": cluster, "color": color})


def gauss_line(
    n: int = 20_000,
    d: int = 50,
    *,
    clusters: int = 10,
    spacing: float = 6,
    spread: float = 1,
    seed: int = 0,
) -> Sample:
    """AnchorMap's equally spaced means on a random line. Cluster ID gives order."""
    check_counts(n=n, d=d, clusters=clusters)
    check_scales(spacing=spacing, spread=spread)
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=d)
    direction /= np.linalg.norm(direction)
    cluster = rng.integers(clusters, size=n)
    x = cluster[:, None] * spacing * direction + rng.normal(0, spread, (n, d))
    return x.astype(np.float32), pd.DataFrame({"cluster": cluster})


def gaussian_mixture(
    n: int = 20_000,
    d: int = 50,
    *,
    clusters: int = 20,
    center_scale: float = 6,
    spread: float = 1,
    seed: int = 0,
) -> Sample:
    """AnchorMap scaling mixture with uniform weights and a fresh stream per call."""
    check_counts(n=n, d=d, clusters=clusters)
    check_scales(center_scale=center_scale, spread=spread)
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, center_scale, (clusters, d)).astype(np.float32)
    cluster = rng.integers(clusters, size=n)
    x = centers[cluster]
    # Bound the temporary double-precision noise for million-row samples.
    block_size = 10_000
    for start in range(0, n, block_size):
        block = x[start : start + block_size]
        block += rng.normal(0, spread, block.shape)
    return x, pd.DataFrame({"cluster": cluster})


def _blobs(
    rng: np.random.Generator,
    centers: np.ndarray,
    sizes: np.ndarray,
    spreads: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample in cluster order without holding all groups in double precision."""
    x = np.empty((sizes.sum(), centers.shape[1]), dtype=np.float32)
    start = 0
    for center, size, spread in zip(centers, sizes, spreads, strict=True):
        x[start : start + size] = rng.normal(center, spread, (size, x.shape[1]))
        start += size
    return x, np.repeat(np.arange(len(sizes)), sizes)


def blobs_density(n: int = 20_000, d: int = 50, *, seed: int = 0) -> Sample:
    """Eight Gaussian groups spanning tenfold in expected size and twentyfold in SD."""
    check_counts(n=n, d=d)
    rng = np.random.default_rng(seed)
    weights = np.geomspace(1, 10, 8)
    expected = weights / weights.sum() * n
    sizes = np.floor(expected).astype(int)
    # Largest remainders keep the requested total even when rounding would not.
    sizes[np.argsort(sizes - expected)[: n - sizes.sum()]] += 1
    spreads = np.geomspace(0.25, 5, len(sizes))
    centers = rng.normal(0, 12, (len(sizes), d))
    x, cluster = _blobs(rng, centers, sizes, spreads)
    return shuffled(
        rng, x, size=sizes[cluster], spread=spreads[cluster], cluster=cluster
    )


def hierarchy(n: int = 100_000, d: int = 50, *, seed: int = 0) -> Sample:
    """AnchorMap's five families, each with four common subtypes, plus four rare ones.

    Rare clusters 20 and 21 belong to families 0 and 3. Clusters 22 and 23
    lie near family midpoints. For these, family and other_family give the
    two endpoints. For a single family, other_family is -1.
    """
    check_counts(n=n, d=d)
    rng = np.random.default_rng(seed)
    families = rng.normal(0, 10, (5, d))
    single = np.r_[np.repeat(np.arange(5), 4), 0, 3]
    pairs = np.array([[1, 2], [2, 4]])
    centers = np.vstack(
        (
            families[single] + rng.normal(0, 3, (len(single), d)),
            families[pairs].mean(axis=1) + rng.normal(size=(len(pairs), d)),
        )
    )
    rare = np.array([0.005, 0.003, 0.004, 0.002])
    common = np.full(20, (1 - rare.sum()) / 20)
    sizes = rng.multinomial(n, np.r_[common, rare])
    x, cluster = _blobs(rng, centers, sizes, np.ones(len(sizes)))
    family = np.r_[single, pairs[:, 0]]
    other = np.r_[np.full(len(single), -1), pairs[:, 1]]
    return shuffled(
        rng,
        x,
        family=family[cluster],
        other_family=other[cluster],
        rare=cluster >= len(common),
        cluster=cluster,
    )


def balanced_hierarchy(
    per: int = 500,
    d: int = 50,
    *,
    widths: tuple[int, int, int] = (5, 5, 5),
    seed: int = 123,
) -> Sample:
    """Wang et al. three-level hierarchy with `per` rows per micro cluster.

    Widths give the number of children at each level. Variances from macro
    centers through observations are 10000, 1000, 100 and 10.
    """
    macro, meso, micro = widths
    check_counts(per=per, d=d, macro=macro, meso=meso, micro=micro)
    # Diagonal covariances let us keep the notebook's draw order without SVDs.
    rng = np.random.RandomState(seed)
    x = np.empty((macro, meso, micro, per, d))
    labels = []
    for i, a in enumerate(rng.normal(0, 100, (macro, d))):
        for j, b in enumerate(rng.normal(a, np.sqrt(1_000), (meso, d))):
            for k, c in enumerate(rng.normal(b, 10, (micro, d))):
                x[i, j, k] = rng.normal(c, np.sqrt(10), (per, d))
                labels.append((str(i), f"{i}_{j}", f"{i}_{j}_{k}"))
    target = pd.DataFrame(
        np.repeat(labels, per, axis=0),
        columns=["macro_label", "meso_label", "micro_label"],
    )
    return x.reshape(-1, d), target
