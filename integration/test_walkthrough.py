"""Run the introductory notebooks against an empty collection in fresh kernels."""

import re
import sys
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd

from drnb.experiment import list_experiments, read_experiment

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


def _execute(kernel, source):
    reply = kernel.execute_interactive(
        source, timeout=180, allow_stdin=False, output_hook=lambda _: None
    )["content"]
    assert reply["status"] == "ok", "\n".join(reply.get("traceback", [source]))


def _run_in_kernel(home, *cells, cwd=None):
    from jupyter_client.manager import run_kernel

    with run_kernel(kernel_name="python3", cwd=cwd) as kernel:
        # A local kernelspec can override the interpreter or the data home.
        _execute(
            kernel,
            "import os, sys\n"
            f"assert sys.prefix == {sys.prefix!r}\n"
            f"assert os.environ['DRNB_HOME'] == {str(home)!r}",
        )
        for source in cells:
            _execute(kernel, source)


def _cells(path):
    for cell in nbformat.read(path, as_version=4).cells:
        if cell.cell_type == "code" and cell.source.strip():
            yield cell.source
        elif cell.cell_type == "markdown":
            yield from re.findall(r"```python\n(.*?)\n```", cell.source, re.DOTALL)


def _snapshot(folder):
    return {
        path: (path.stat().st_mtime_ns, path.read_bytes())
        for path in folder.rglob("*")
        if path.is_file()
    }


def test_resume_walkthrough_after_kernel_restart(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("DRNB_HOME", str(home))
    monkeypatch.setenv("DRNB_NN_PLUGINS_ROOT", str(tmp_path / "absent"))
    monkeypatch.setenv("IPYTHONDIR", str(tmp_path / "ipython"))
    monkeypatch.setenv("JUPYTER_PLATFORM_DIRS", "1")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    for key in ("NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        monkeypatch.setenv(key, "1")

    for notebook in ("data-pipeline/iris", "data-pipeline/s1k", "basics/experiments"):
        path = NOTEBOOKS / f"{notebook}.ipynb"
        _run_in_kernel(home, *_cells(path), cwd=path.parent)

    (name,) = list_experiments()
    comparison = read_experiment(name)
    scores = comparison.to_df()
    assert list(scores.index) == ["iris", "s1k"]
    assert list(scores.columns) == [
        (method, metric)
        for method in ("pca", "randproj")
        for metric in ("rte-5", "nnp-15")
    ]
    assert np.isfinite(scores.to_numpy()).all()
    for method in ("pca", "randproj"):
        for dataset, size in (("iris", 150), ("s1k", 1000)):
            assert comparison.result(method, dataset)["coords"].shape == (size, 2)

    # Leave the same gap as the tutorial and give the new kernel only the saved name.
    comparison.clear_task("pca", "iris")
    partial = read_experiment(name).status()
    assert partial.loc["iris", "pca"] == "missing"
    assert partial.eq("completed").sum().sum() == 3
    folder = home / "experiments" / name
    preserved = _snapshot(folder / "results")
    assert sum(path.name == "coords.npz" for path in preserved) == 3
    _run_in_kernel(
        home,
        "from drnb.experiment import read_experiment\n"
        f"exp = read_experiment({name!r})\n"
        "exp.run()",
    )

    resumed = read_experiment(name)
    assert resumed.status().eq("completed").all().all()
    pd.testing.assert_frame_equal(resumed.to_df(), scores)
    complete = _snapshot(folder)
    assert preserved.items() <= complete.items()
    resumed.run()
    assert _snapshot(folder) == complete
