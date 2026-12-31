# Meridian

Run the data pipelines for the [S-curve with a hole](../../notebooks/data-pipeline/scurvehole.ipynb)
and [s1k](../../notebooks/data-pipeline/s1k.ipynb) once. The
[Meridian notebook](../../notebooks/embed-pipeline/meridian.ipynb) shows what
`use_geodesic` changes on the S-curve and what `gamma_macro` changes on `s1k`.

The first fit sets up the locked Python 3.13 environment with uv. The plugin
defaults to CPU. On macOS, Numba also compiles kernels on the first run.

To fit a dense feature matrix `x` directly, pass
[Meridian](https://github.com/openevidence/meridian) options in `params`.

```python
from drnb.embed.pipeline import embed

result = embed(x, "meridian", params={"seed": 42})
coords = result["coords"]
```

Meridian builds its own neighbors and starting layout. In a chain, put it first.
Omit `use_precomputed_knn=True`, `drnb_init` and `precomputed_init`. Evaluation
can still use cached reference neighbors.

The input metric can be `"euclidean"` (default), `"cosine"` or `"correlation"`.
Meridian's `metric="precomputed"` expects a graph and selects a different
optimizer. The plugin accepts feature matrices only.

The plugin returns coordinates and the installed `meridian-embed` version.
It discards the fitted model, so you cannot use it to transform new rows.
