from importlib import metadata as importlib_metadata
from types import SimpleNamespace

import numpy as np

from drnb.embed.factory import create_single_embedder
from drnb.embed.pca import Pca
from drnb.embed.version import get_embedder_version_info
from drnb.experiment import Experiment, read_experiment
from drnb.plugins.external import ExternalEmbedder


def test_missing_runner_version_stays_unknown_after_reopening(tmp_path, monkeypatch):
    # A runner can return coordinates without the optional version payload.
    def run(self, x, params, ctx):
        return {"coords": x[:, :2]}

    monkeypatch.setattr(ExternalEmbedder, "embed_impl", run)
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", np.arange(12, dtype=float).reshape(4, 3))
    exp = Experiment(name="versions", datasets=["toy"], drnb_home=tmp_path)
    exp.add_method("pacmap")
    exp.add_method(["pacmap", "rescale"], name="scaled")
    exp.run()

    saved = read_experiment(exp.name, drnb_home=tmp_path)
    versions = saved.versions()
    unknown = {"package": "unknown", "version": "unknown"}
    assert versions["pacmap"] == unknown
    assert versions["scaled"] == [
        unknown,
        {"package": "drnb", "version": importlib_metadata.version("drnb")},
    ]
    assert saved.result("scaled", "toy")["version_info"] == versions["scaled"]


def test_mds_versions_distinguish_local_implementations_from_sklearn():
    methods = [
        "sklearn-mmds",
        "skmmds",
        "sikmmds",
        "rsikmmds",
        "mrsikmmds",
        "lcmmds",
        "sklearn-nmds",
    ]
    steps = [create_single_embedder(method) for method in methods]
    versions = get_embedder_version_info(steps, "+".join(methods))
    sklearn = {
        "package": "scikit-learn",
        "version": importlib_metadata.version("scikit-learn"),
    }
    local = {"package": "drnb", "version": importlib_metadata.version("drnb")}
    assert versions == [sklearn, local, local, local, local, local, sklearn]


def test_get_embedder_version_info_prefers_metadata(monkeypatch) -> None:
    calls: list[str] = []

    def fake_version(name: str) -> str:
        calls.append(name)
        mapping = {"scikit-learn": "1.2.3"}
        if name in mapping:
            return mapping[name]
        raise importlib_metadata.PackageNotFoundError

    monkeypatch.setattr(
        "drnb.embed.version.metadata",
        SimpleNamespace(
            version=fake_version,
            PackageNotFoundError=importlib_metadata.PackageNotFoundError,
        ),
    )

    info = get_embedder_version_info(Pca(), "pca")
    assert info == {"package": "scikit-learn", "version": "1.2.3"}
    assert "scikit-learn" in calls


def test_experiment_versions_returns_dict_and_df() -> None:
    exp = Experiment(name="versions-exp")
    exp.datasets = ["ds1", "ds2"]
    exp.methods = [(("dummy", {"params": {}}), "dummy")]

    exp.run_info = {
        "dummy": {"ds1": {"version_info": {"package": "pkg1", "version": "0.1"}}}
    }
    exp.results = {
        "dummy": {
            "ds1": {"coords": np.zeros((1, 2), dtype=np.float32)},
            "ds2": {
                "coords": np.zeros((1, 2), dtype=np.float32),
                "version_info": {
                    "package": "pkg1",
                    "version": "0.1",
                },
            },
        }
    }

    versions = exp.versions()
    assert versions["dummy"]["package"] == "pkg1"
    assert versions["dummy"]["version"] == "0.1"

    df = exp.versions(as_df=True)
    assert set(df["method"]) == {"dummy"}
    assert set(df["dataset"]) == {"ds1", "ds2"}
    row_ds2 = df[df["dataset"] == "ds2"].iloc[0]
    assert row_ds2["package"] == "pkg1"
    assert row_ds2["version"] == "0.1"

    unknown_exp = Experiment(name="empty")
    assert unknown_exp.versions() == {}
    empty_df = unknown_exp.versions(as_df=True)
    assert empty_df.empty
    assert list(empty_df.columns) == [
        "method",
        "dataset",
        "package",
        "version",
        "component",
    ]


def test_experiment_versions_warns_on_mismatch(caplog) -> None:
    exp = Experiment(name="versions-mismatch")
    exp.datasets = ["a", "b"]
    exp.methods = [(("dummy", {"params": {}}), "dummy")]
    exp.results = {
        "dummy": {
            "a": {"version_info": {"package": "pkg", "version": "1.0"}},
            "b": {"version_info": {"package": "pkg", "version": "2.0"}},
        }
    }
    with caplog.at_level("WARNING"):
        versions = exp.versions()
    assert "Multiple versions for method dummy" in caplog.text
    assert isinstance(versions["dummy"], dict)
    assert versions["dummy"]["a"]["version"] == "1.0"
    assert versions["dummy"]["b"]["version"] == "2.0"
