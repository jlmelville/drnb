"""Rolled sheets, curves and rings. See NOTICE for sources."""

import numpy as np
import pandas as pd
from sklearn.datasets import make_s_curve, make_swiss_roll

from drnb.synthetic._common import Sample, check_counts, check_scales

_TAU = 2 * np.pi


def _sheet(maker, n: int, noise: float, seed: int):
    check_counts(n=n)
    check_scales(noise=noise)
    # sklearn returns the clean angle but only the observed height. Replay
    # the same integer seed without noise to recover the intrinsic height.
    x, angle = maker(n, noise=noise, random_state=int(seed))
    clean = maker(n, random_state=int(seed))[0] if noise else x
    angle = np.atleast_1d(angle)
    band = 8 * angle.argsort().argsort() // n
    return x, angle, clean[:, 1].copy(), band


def scurve(
    n: int = 20_000, *, noise: float = 0.05, hole: bool = False, seed: int = 0
) -> Sample:
    """Sample sklearn's S-curve with clean intrinsic (t, height) and eight rank bands.

    With hole=True, discard observations within squared distance 0.3 of
    (0, 1, 0) after adding noise. The bands refer to the original sample.
    """
    x, t, height, band = _sheet(make_s_curve, n, noise, seed)
    if hole:
        keep = np.sum((x - [0, 1, 0]) ** 2, axis=1) > 0.3
        x, t, height, band = x[keep], t[keep], height[keep], band[keep]
    return x.astype(np.float32), pd.DataFrame({"t": t, "height": height, "band": band})


def swissroll(
    n: int = 20_000, *, noise: float = 0.05, height: float = 21, seed: int = 0
) -> Sample:
    """Sample sklearn's Swiss roll. Unroll with (arc_length, height), before noise.

    The angular parameter phi measures radius as well as angle. Arc length
    is measured along the spiral from phi = 0.
    """
    check_scales(height=height)
    x, phi, y, band = _sheet(make_swiss_roll, n, noise, seed)
    if height != 21:
        # Rescale just the clean height, keeping isotropic observation noise.
        new_y = y * (height / 21)
        x[:, 1] += new_y - y
        y = new_y
    arc = (phi * np.sqrt(1 + phi**2) + np.arcsinh(phi)) / 2
    return x.astype(np.float32), pd.DataFrame(
        {"phi": phi, "height": y, "arc_length": arc, "band": band}
    )


def _embed(x: np.ndarray, d: int, noise: float, seed: int) -> np.ndarray:
    """Keep native coordinates in 3D, otherwise use AnchorMap's random isometry."""
    if d < 3:
        raise ValueError("d must be at least 3")
    rng = np.random.default_rng(seed)
    if d > 3:
        axes, _ = np.linalg.qr(rng.normal(size=(d, 3)))
        x = x @ axes.T
    if noise:
        x += rng.normal(0, noise, x.shape)
    return x.astype(np.float32)


def _torus_xyz(u: np.ndarray, v: np.ndarray, major: float, minor: float) -> np.ndarray:
    check_scales(major=major, minor=minor)
    width = major + minor * np.cos(v)
    return np.column_stack((width * np.cos(u), width * np.sin(u), minor * np.sin(v)))


def torus(
    n: int = 20_000,
    d: int = 50,
    *,
    major: float = 3,
    minor: float = 1,
    noise: float = 0.05,
    seed: int = 0,
) -> Sample:
    """Draw two uniform angles u and v. Add noise in the final d dimensions."""
    check_counts(n=n, d=d)
    check_scales(noise=noise)
    u, v = np.random.default_rng(seed).uniform(0, _TAU, (2, n))
    x = _torus_xyz(u, v, major, minor)
    band = (u / _TAU * 8).astype(int)
    return _embed(x, d, noise, seed), pd.DataFrame({"u": u, "v": v, "band": band})


def helix(
    n: int = 1_000, *, major: float = 2, minor: float = 1, winds: int = 8
) -> Sample:
    """Wind a closed helix around a torus once with `winds` turns around its tube."""
    check_counts(n=n, winds=winds)
    u = np.linspace(-np.pi, np.pi, n, endpoint=False)
    v = u * winds
    return _torus_xyz(u, v, major, minor), pd.DataFrame({"u": u, "v": v})


def trefoil(n: int = 1_000) -> Sample:
    """Trace the trefoil knot at equally spaced angles, omitting the endpoint."""
    check_counts(n=n)
    t = np.arange(n) * (_TAU / n)
    x = np.sin(t) + 2 * np.sin(2 * t)
    y = np.cos(t) - 2 * np.cos(2 * t)
    z = -np.sin(3 * t)
    return np.column_stack((x, y, z)), pd.DataFrame({"theta": t})


def _ring_xyz(theta: np.ndarray, ring: np.ndarray, offset: float) -> np.ndarray:
    """Circles in the xy and xz planes and an optional surrounding ring."""
    c, s = np.cos(theta), np.sin(theta)
    x = np.column_stack((c, s, np.zeros_like(c)))
    second = ring == 1
    x[second, 0] += offset
    x[second, 1] = 0
    x[second, 2] = s[second]
    outer = ring == 2
    x[outer] = 4 * x[outer] + [0.5, 0, 0.5]
    return x


def rings(
    n: int = 20_000, d: int = 50, *, noise: float = 0.05, seed: int = 0
) -> Sample:
    """AnchorMap's two linked circles and outer ring. Add noise in 3D before lifting."""
    check_counts(n=n, d=d)
    check_scales(noise=noise)
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0, _TAU, n)
    ring = rng.integers(3, size=n)
    x = _ring_xyz(theta, ring, 1)
    x += rng.normal(0, noise, x.shape)
    return _embed(x, d, 0, seed), pd.DataFrame({"theta": theta, "ring": ring})


def linked_rings(per: int = 100, *, linked: bool = True) -> Sample:
    """snedata's matched link and unlink pair. Only the second ring's x offset changes."""
    check_counts(per=per)
    theta = np.tile(np.arange(per) * (_TAU / per), 2)
    ring = np.repeat([0, 1], per)
    x = _ring_xyz(theta, ring, 1 if linked else 3)
    c, s = np.cos(0.4), np.sin(0.4)
    x[:, 1:] = x[:, 1:] @ np.array([[c, -s], [s, c]])
    return x, pd.DataFrame({"theta": theta, "ring": ring})


def circle(n: int = 100, *, random: bool = False, seed: int = 0) -> Sample:
    """Sample a unit circle at equally spaced or independent uniform angles."""
    check_counts(n=n)
    if random:
        theta = np.random.default_rng(seed).uniform(0, _TAU, n)
    else:
        theta = np.arange(n) * (_TAU / n)
    return np.column_stack((np.cos(theta), np.sin(theta))), pd.DataFrame(
        {"theta": theta}
    )


def circle_clusters(
    clusters: int = 100, *, per: int = 20, spread: float = 0.1, seed: int = 0
) -> Sample:
    """Place isotropic Gaussian clusters at equally spaced points on the unit circle."""
    check_counts(per=per)
    check_scales(spread=spread)
    centers, target = circle(clusters)
    cluster = np.repeat(np.arange(clusters), per)
    theta = target["theta"].to_numpy()[cluster]
    x = np.random.default_rng(seed).normal(centers[cluster], spread)
    return x, pd.DataFrame({"theta": theta, "cluster": cluster})
