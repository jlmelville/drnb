"""Simplex, grid, solid and spherical samples. See NOTICE for sources."""

from typing import Literal

import numpy as np
import pandas as pd

from drnb.synthetic._common import Sample, check_counts, check_scales, shuffled


def simplex(n: int = 1_000, *, noise: float = 0.5, seed: int = 0) -> Sample:
    """Perturb only the diagonal of an n by n identity matrix.

    Squared distance between distinct vertices is the sum of their squared
    radii. Small-radius vertices therefore become hubs.
    """
    check_counts(n=n)
    check_scales(noise=noise)
    diagonal = np.random.default_rng(seed).normal(1, noise, n)
    return np.diag(diagonal), pd.DataFrame(
        {"vertex": np.arange(n), "diagonal": diagonal, "radius": np.abs(diagonal)}
    )


def grid(n: int = 10, *, d: int = 2) -> Sample:
    """Square grid with n points per side. Use d=3 for grid2d's zero z column."""
    check_counts(n=n, d=d)
    if d < 2:
        raise ValueError("d must be at least 2")
    axis = np.arange(1, n + 1)
    x, y = np.tile(axis, n), np.repeat(axis, n)
    coords = np.zeros((n * n, d))
    coords[:, 0], coords[:, 1] = x, y
    channels = np.floor((axis - 1) / max(1, n - 1) * 255).astype(int)
    colors = [f"#14{g:02X}{b:02X}" for b in channels for g in channels]
    return coords, pd.DataFrame({"x": x, "y": y, "color": colors})


def cube(n: int = 1_000, d: int = 3, *, seed: int = 0) -> Sample:
    """Uniform points in the unit hypercube with distance from its center."""
    check_counts(n=n, d=d)
    x = np.random.default_rng(seed).random((n, d))
    return x, pd.DataFrame({"radius": np.linalg.norm(x - 0.5, axis=1)})


def _surface(
    rng: np.random.Generator | np.random.RandomState, n: int, d: int, radius: float
) -> np.ndarray:
    directions = rng.standard_normal((n, d))
    return radius * directions / np.linalg.norm(directions, axis=1, keepdims=True)


def ball(n: int = 1_000, d: int = 3, *, radius: float = 1, seed: int = 0) -> Sample:
    """Sample uniformly by volume inside a d-dimensional ball."""
    check_counts(n=n, d=d)
    check_scales(radius=radius)
    rng = np.random.default_rng(seed)
    radii = radius * rng.random(n) ** (1 / d)
    x = _surface(rng, n, d, 1) * radii[:, None]
    return x, pd.DataFrame({"radius": radii})


def sphere(n: int = 1_000, d: int = 3, *, radius: float = 1, seed: int = 0) -> Sample:
    """Uniform surface in d ambient dimensions, with azimuth from +y and last coordinate."""
    check_counts(n=n, d=d)
    check_scales(radius=radius)
    if d < 2:
        raise ValueError("d must be at least 2")
    x = _surface(np.random.default_rng(seed), n, d, radius)
    theta = np.arctan2(x[:, 0], x[:, 1])
    return x, pd.DataFrame({"theta": theta, "height": x[:, -1]})


def spheres(
    d: int = 101,
    *,
    per: int = 1_000,
    big: int | None = None,
    inner: int = 10,
    radius: float = 5,
    sampling: Literal["anchormap", "drnb"] = "anchormap",
    seed: int = 0,
) -> Sample:
    """Translated small spheres plus a centered sphere of five times the radius.

    d counts feature columns. The last sphere has ID `inner` and defaults
    to 10 * per points. The drnb notebook uses sampling="drnb", per=500,
    seed=42. Its translation scale uses intrinsic dimension and its rows
    stay in sphere order.
    """
    if big is None:
        big = 10 * per
    check_counts(d=d, per=per, big=big, inner=inner)
    check_scales(radius=radius)
    if d < 2:
        raise ValueError("d must be at least 2")
    if sampling == "anchormap":
        rng = np.random.default_rng(seed)
        shifts = rng.normal(0, 10 / np.sqrt(d), (inner, d))
    elif sampling == "drnb":
        rng = np.random.RandomState(seed)
        # The notebook draws one unused shift for the outer sphere.
        shifts = rng.normal(0, 10 / np.sqrt(d - 1), (inner + 1, d))[:-1]
    else:
        raise ValueError("sampling must be 'anchormap' or 'drnb'")

    groups = [_surface(rng, per, d, radius) + shift for shift in shifts]
    groups.append(_surface(rng, big, d, radius * 5))
    x = np.vstack(groups)
    labels = np.repeat(np.arange(inner + 1), [per] * inner + [big])
    radii = np.where(labels == inner, 5 * radius, radius)
    if isinstance(rng, np.random.Generator):
        return shuffled(rng, x, radius=radii, sphere=labels)
    return x, pd.DataFrame({"radius": radii, "sphere": labels})
