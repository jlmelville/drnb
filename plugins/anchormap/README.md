# AnchorMap

Run the data pipelines for the [S-curve with a hole](../../notebooks/data-pipeline/scurvehole.ipynb)
and [s1k](../../notebooks/data-pipeline/s1k.ipynb) once.
The [AnchorMap notebook](../../notebooks/embed-pipeline/anchormap.ipynb) compares
`global_target="sheet"` and `"euclidean"` on the S-curve, then runs the default on `s1k`.
The first fit sets up the locked Python 3.13 CPU environment with uv.

To fit a dense feature matrix `x` directly, pass
[AnchorMap](https://github.com/jacobgil/anchormap) options in `params`.

```python
from drnb.embed.pipeline import embed

result = embed(x, "anchormap", params={"random_state": 42, "n_jobs": 1})
coords = result["coords"]
```

AnchorMap builds its own neighbors and starting layout. Omit
`use_precomputed_knn=True`, `drnb_init` and `precomputed_init`. In a chain,
put AnchorMap first. Evaluation can still reuse a cached reference graph.

The plugin returns coordinates and the installed package version. It discards the
fitted model, so you cannot use it to transform new rows.
