"""Walks, branches and ordered paths. See NOTICE for sources."""

import numpy as np
import pandas as pd

from drnb.synthetic._common import Sample, check_counts, check_scales, shuffled


def tree(
    d: int = 100,
    *,
    branches: int = 12,
    per: int = 2_000,
    step_scale: float = 0.02,
    drift: float = 0.08,
    noise: float = 0.15,
    seed: int = 0,
) -> Sample:
    """Generate AnchorMap's branching paths, with `per` steps per branch.

    Each path starts at a clean point in the second half of an earlier path.
    The first observation is one step beyond the attachment. Look up the
    parent point by (parent, attachment_step) in (branch, step), even after
    shuffling. Both parent fields are -1 for the root.
    """
    check_counts(d=d, branches=branches, per=per)
    check_scales(step_scale=step_scale, drift=drift, noise=noise)
    rng = np.random.default_rng(seed)
    paths = np.empty((branches, per, d))
    parent = np.full(branches, -1)
    attachment = np.full(branches, -1)
    for branch, path in enumerate(paths):
        if branch:
            parent[branch] = rng.integers(branch)
            attachment[branch] = rng.integers(per // 2, per)
        path[:] = rng.normal(0, step_scale, path.shape)
        path += rng.normal(0, drift, d)
        np.cumsum(path, axis=0, out=path)
        if branch:
            path += paths[parent[branch], attachment[branch]]

    x = paths.reshape(-1, d)
    x += rng.normal(0, noise, x.shape)
    return shuffled(
        rng,
        x,
        step=np.tile(np.arange(per), branches),
        parent=np.repeat(parent, per),
        attachment_step=np.repeat(attachment, per),
        branch=np.repeat(np.arange(branches), per),
    )


def random_walk(
    n: int = 1_000, d: int = 50, *, walks: int = 1, noise: float = 0, seed: int = 0
) -> Sample:
    """Take n independent unit Gaussian steps per walk, then add observation noise.

    The first row of each walk is the first step from the origin. The local
    RandomState preserves the randomwalks notebook's seeded paths.
    """
    check_counts(n=n, d=d, walks=walks)
    check_scales(noise=noise)
    rng = np.random.RandomState(seed)
    paths = rng.standard_normal((walks, n, d))
    np.cumsum(paths, axis=1, out=paths)
    if noise:
        paths += rng.normal(0, noise, paths.shape)
    return paths.reshape(-1, d), pd.DataFrame(
        {
            "walk_id": pd.Categorical(np.repeat(np.arange(walks), n)),
            "step": np.tile(np.arange(n), walks),
        }
    )


def random_jump(
    n: int = 1_000, d: int = 50, *, walks: int = 1, seed: int = 0
) -> Sample:
    """Observe random_walk with independent jumps of standard deviation sqrt(d)."""
    return random_walk(n, d, walks=walks, noise=np.sqrt(d), seed=seed)


def ortho_curve(n: int = 1_000) -> Sample:
    """Walk along a new coordinate axis at each step, starting at zero (n by n)."""
    check_counts(n=n)
    return np.tri(n, k=-1), pd.DataFrame({"step": np.arange(n)})


def curve2d(*, noise: float = 0.01, seed: int = 0) -> Sample:
    """Sample the PaCMAP polynomial at 1,450 fixed abscissae, with noise in y."""
    check_scales(noise=noise)
    t = np.arange(-5.5, 9, 0.01)
    y = 0.01 * (t + 5) * (t + 2) * (t - 2) * (t - 6) * (t - 8)
    y += np.random.default_rng(seed).normal(0, noise, t.size)
    return np.column_stack((t, y)), pd.DataFrame({"t": t})
