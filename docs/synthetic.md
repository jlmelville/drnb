# Generating synthetic datasets

Suppose you want to see how well an embedding unrolls a Swiss roll. With
`drnb.synthetic` you can get the noisy observations and the coordinates of
the unrolled sheet in one go.

```python
import drnb.synthetic as syn

x, target = syn.swissroll(n=2_000, seed=42)
unrolled = target[["arc_length", "height"]].to_numpy()
print(x.shape, unrolled.shape)  # (2000, 3) (2000, 2)
```

The further out you are on the spiral, the further you travel for the same
change in angle. So `phi` is fine for coloring a plot, but use `arc_length`
to measure distances along the roll. For `syn.scurve()`, the parameter `t`
already measures signed distance along the S. Both generators keep the
height and distance **before** adding noise.

For the default geometry of snedata's `swiss_roll`, use
`syn.swissroll(n=1_000, height=10, noise=0)`. The height is in the second
column, following scikit-learn. Use `x[:, [0, 2, 1]]` for snedata's axis order.

Each generator returns a NumPy feature matrix and a pandas DataFrame with
one target row per observation. You can use them entirely in memory. Random
samples use a local stream with a fixed default seed. Pass an integer
`seed` to get another sample. IDs and steps start at zero. Angles are in
radians. In the examples below, `d` counts feature columns and `per` counts
points per group.

## Using the data pipeline

Pass just `x` to the embedding method. To prepare a dataset for reuse, pass
the labels and other ground truth separately with `target=`. This example
writes the features and targets to a temporary directory and reads them back.

```python
from tempfile import TemporaryDirectory

from drnb.io.dataset import read_dataset
from drnb.io.pipeline import create_data_pipeline

with TemporaryDirectory() as home:
    pipeline = create_data_pipeline("npy", target_export="feather", drnb_home=home)
    pipeline.run("roll", data=x, target=target, tags=["synthetic"])
    data, labels = read_dataset("roll", drnb_home=home)
    print(labels.columns.tolist())  # ['index', 'phi', 'height', 'arc_length', 'band']
```

To keep neighbors and triplets too, use
[`create_default_pipeline()`](../README.md#importing-data) with a fresh
dataset name in your chosen `DRNB_HOME`. Add `target_cols=["band"]` to
`run` if you only want to save the eight color bands.

## AnchorMap examples

The defaults follow the [AnchorMap benchmark generators](https://github.com/jacobgil/anchormap/blob/36de6098d5961f68f7b7c9fb64cbbd7a1c0961cd/bench/data.py)
with seed 0 and float32 features. The benchmark label comes last because
drnb uses the last target column for plot colors. To color the Swiss roll
continuously, pass `labels=labels["phi"]` to `drnb.plot.plot_embedding`.

| Call | Default shape | What to look for |
| --- | --- | --- |
| `tree()` | 24,000 × 100 | 12 branches with 2,000 steps each. Each new branch attaches to the second half of an earlier branch. |
| `gauss_line()` | 20,000 × 50 | Ten centers on a random line, six units apart. `cluster` gives their order. |
| `blobs_density()` | 20,000 × 50 | Eight clusters with increasing `size` and `spread` (standard deviation). |
| `hierarchy()` | 100,000 × 50 | Five families of four common clusters each, plus four rare clusters. |
| `torus()` | 20,000 × 50 | `u` goes around the torus and `v` around the tube. `band` divides `u` into eight equal intervals. |
| `rings()` | 20,000 × 50 | Rings 0 and 1 link. Ring 2 surrounds both. `theta` gives the angle around each ring. |
| `scurve()` | 20,000 × 3 | Eight bands by rank of `t`, plus `t` and `height`. |
| `swissroll()` | 20,000 × 3 | Eight bands by rank of `phi`, plus `phi`, `height` and `arc_length`. |
| `spheres()` | 20,000 × 101 | Ten translated spheres of radius 5 and one centered sphere of radius 25. `sphere` identifies each group. |

The tree rows are shuffled. To find where a branch started, look up
`(parent, attachment_step)` among the `(branch, step)` pairs.

```python
x, target = syn.tree(branches=4, per=100, d=10)
rows = target.reset_index().set_index(["branch", "step"])
child = rows.loc[(2, 0)]
parent = rows.loc[(child.parent, child.attachment_step)]
points = x[[parent["index"], child["index"]]]
```

These two points will usually be close. The child has already taken one
step and both observations have noise. Branch 0 starts at the origin and
has `-1` in both parent fields.

For the hierarchy, `cluster` runs from 0 to 23 and `rare` marks IDs 20–23.
Clusters 20 and 21 belong to families 0 and 3. Clusters 22 and 23 lie near
the midpoints of families (1, 2) and (2, 4). Both endpoints are recorded in
`family` and `other_family`, with `other_family = -1` for single-family
clusters. Small samples can miss a rare cluster. For the larger benchmarks
set `n=1_000_000` or `n=2_000_000`.

A few details matter when changing the defaults.

- `blobs_density(n=...)` assigns leftover rows to the largest fractional
  group sizes so you always get exactly `n` observations.
- For `torus` and `rings`, set `d=3, noise=0` to see the original shapes.
  Higher dimensions use a random rotation into the larger space. The torus
  adds noise after this operation and the rings add it beforehand.
- `gaussian_mixture(n=100_000)` uses the [scaling example](https://github.com/jacobgil/anchormap/blob/36de6098d5961f68f7b7c9fb64cbbd7a1c0961cd/bench/scaling.py)'s
  20 equally likely components in 50 dimensions. Each call starts from its
  seed, independently of any warm-up or earlier sample sizes.

## Comparing clusters

These variants of `gaussian_clusters` reproduce the setups from
[How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/)
via [snedata](https://github.com/jlmelville/snedata/tree/ad34c9ef784700aeca15d2ad425ac8583f52900a/R).
The centers specify positions along the first axis. Each group has
`per` observations, with the center, spread and dimension saved alongside
its cluster ID.

| Example | Call |
| --- | --- |
| Two groups with equal spread | `syn.gaussian_clusters(per=100)` |
| Different dimensions, with zero padding | `syn.gaussian_clusters(d=(2, 50))` |
| Different spreads | `syn.gaussian_clusters(centers=(0, 20), spreads=(1, 0.1))` |
| Three groups with unequal separation | `syn.gaussian_clusters(centers=(0, 10, 50))` |
| One cluster inside another (`subset_clusters_data`) | `syn.gaussian_clusters(d=2, centers=(0, 0), spreads=(1, 50))` |

For one Gaussian try `gaussian()` or `gaussian(elongated=True)`. The latter
divides successive coordinates by 1, 2, 3 and so on. `parallel_clusters()`
makes two long diagonal groups in the plane. `embdensity()` puts two compact
groups in a uniform background, labeled 0.

For the balanced hierarchy from [Wang et al.](https://jmlr.org/papers/v22/20-1061.html),
`balanced_hierarchy()` generates 500 observations in each of 125 micro
clusters. Try `widths=(2, 3, 4)` for two macro clusters, three meso clusters
per macro cluster and four micro clusters per meso cluster. The labels
`macro_label`, `meso_label` and `micro_label` give the complete path at each
level, e.g. `1`, `1_2`, `1_2_3`. The samples are generated locally using the
notebook's model. They can differ from the downloaded observations used in
the [notebook](../notebooks/data-pipeline/synthetic-hierarchical.ipynb).

## Paths, knots and shapes

| Call | Geometry and target |
| --- | --- |
| `random_walk(n=100, walks=10)` | Ten independent walks of 100 steps each. Use `walk_id` and `step` to follow a path. |
| `random_jump(n=100, walks=10)` | Same paths with independent observation noise of standard deviation √d. Jumps don't accumulate. |
| `ortho_curve(n=100)` | Each step follows a new axis, starting at the origin. |
| `curve2d()` | A fifth-degree polynomial with vertical noise at 1,450 fixed values of `t`. |
| `linked_rings(linked=True)` | Change to `False` to slide the second ring two units along x. Point order, `ring` and `theta` stay fixed. |
| `circle()`, `circle(random=True)` | Equally spaced or random angles `theta` on a unit circle. |
| `circle_clusters()` | 20 observations per cluster around equally spaced centers. `theta` is the center angle. |
| `trefoil()`, `helix(winds=8)` | Follow a knot by `theta`, or a toroidal helix by its two angles `u` and `v`. |
| `grid(n=20, d=3)` | The grid2d notebook's 20 × 20 grid with a zero third column and hex colors. Omit `d` for two dimensions. |
| `cube()`, `ball()` | Uniform by volume. `radius` measures distance from the center. |
| `sphere()` | Uniform on the surface. `theta` measures azimuth from the positive y axis and `height` is the last coordinate. |

For an extreme example of hubness, try `simplex(n=1000)`. Only the diagonal
of the identity matrix gets perturbed. For two distinct rows, the squared
Euclidean distance is the sum of their squared radii. So the row with the
smallest radius is the nearest neighbor of every other row, assuming
there are no ties. This is a separate example from drnb's `s1k`. Both
`simplex` and `ortho_curve` allocate dense `n` by `n` matrices.
When calling `drnb.embed.pipeline.embed` with UMAP, pass `params={"metric": "euclidean"}` to treat these square arrays as features.

## Matching notebook settings

- [randomwalks](../notebooks/data-pipeline/randomwalks.ipynb) uses
  `random_walk(n=7_000, d=768, walks=10, seed=42)`. For the short walks
  use `n=100, walks=700`. The notebook left that sample unseeded.
- [scurvehole](../notebooks/data-pipeline/scurvehole.ipynb) uses
  `scurve(10_000, noise=0, hole=True, seed=20200202)`. The hole removes
  observations within squared distance 0.3 of (0, 1, 0), leaving 9,505 rows.
- [spheres](../notebooks/data-pipeline/spheres.ipynb) uses
  `spheres(per=500, sampling="drnb", seed=42)`. This preserves the notebook's
  translation scale, sampling order and unshuffled labels for the
  [Topological Autoencoders](https://proceedings.mlr.press/v119/moor20a.html)
  example. The default `d=101` corresponds to a 100-dimensional surface.

The [source notices](../src/drnb/synthetic/NOTICE) give attribution and
license terms for the adapted generators.
