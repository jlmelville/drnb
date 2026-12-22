"""Synthetic datasets as (feature matrix, row-aligned target DataFrame) pairs."""

from drnb.synthetic.clusters import (
    balanced_hierarchy,
    blobs_density,
    embdensity,
    gauss_line,
    gaussian,
    gaussian_clusters,
    gaussian_mixture,
    hierarchy,
    parallel_clusters,
)
from drnb.synthetic.manifolds import (
    circle,
    circle_clusters,
    helix,
    linked_rings,
    rings,
    scurve,
    swissroll,
    torus,
    trefoil,
)
from drnb.synthetic.paths import curve2d, ortho_curve, random_jump, random_walk, tree
from drnb.synthetic.shapes import ball, cube, grid, simplex, sphere, spheres

__all__ = [
    "balanced_hierarchy",
    "ball",
    "blobs_density",
    "circle",
    "circle_clusters",
    "cube",
    "curve2d",
    "embdensity",
    "gauss_line",
    "gaussian",
    "gaussian_clusters",
    "gaussian_mixture",
    "grid",
    "helix",
    "hierarchy",
    "linked_rings",
    "ortho_curve",
    "parallel_clusters",
    "random_jump",
    "random_walk",
    "rings",
    "scurve",
    "simplex",
    "sphere",
    "spheres",
    "swissroll",
    "torus",
    "tree",
    "trefoil",
]
