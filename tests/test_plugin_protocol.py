import os
import sys
from pathlib import Path

import numpy as np
import pytest
from drnb_plugin_sdk import sanitize_params

from drnb.embed.context import EmbedContext
from drnb.nnplugins.external import run_external_neighbors
from drnb.nnplugins.registry import NNPluginSpec
from drnb.plugins.external import ExternalEmbedder
from drnb.plugins.protocol import (
    context_from_payload,
    context_to_payload,
)
from drnb.plugins.registry import PluginSpec


@pytest.mark.parametrize("kind", ["embedder", "neighbors"])
def test_plugin_process_does_not_inherit_host_environment(kind, tmp_path, monkeypatch):
    monkeypatch.setenv("VIRTUAL_ENV", "activated")
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "host")
    monkeypatch.setenv("MPLBACKEND", "inline")
    runner = [
        sys.executable,
        "-c",
        """
import json, os, sys
from pathlib import Path

keys = ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "MPLBACKEND")
Path("inherited").write_text(",".join(key for key in keys if key in os.environ))
request = json.loads(Path(sys.argv[-1]).read_text())
response = {"ok": True, "result_npz": str(Path("out.npz").resolve())}
Path(request["output"]["response_path"]).write_text(json.dumps(response))
""",
    ]
    x = np.zeros((2, 2))
    np.savez(tmp_path / "out.npz", coords=x, idx=[[0], [1]], dist=[[0.0], [0.0]])
    if kind == "embedder":
        spec = PluginSpec("demo", tmp_path, runner)
        embedder = ExternalEmbedder(
            method="demo", use_precomputed_knn=False, use_sandbox_copies=True
        )
        monkeypatch.setattr(embedder, "_require_plugin_spec", lambda: spec)
        embedder.embed(x)
    else:
        run_external_neighbors(
            method="demo",
            spec=NNPluginSpec("demo", tmp_path, runner),
            data=x,
            n_neighbors=1,
            metric="euclidean",
            params={},
        )
    assert (tmp_path / "inherited").read_text() == ""
    assert os.environ["UV_PROJECT_ENVIRONMENT"] == "host"


def test_sanitize_params_converts_numpy_and_path_types() -> None:
    params = {
        "int": np.int64(3),
        "float": np.float32(1.25),
        "bool": np.bool_(True),
        "path": Path("/tmp/data.npy"),
        "nested": {"values": [np.int32(2), "ok"]},
    }
    sanitized = sanitize_params(params)
    assert sanitized == {
        "int": 3,
        "float": pytest.approx(1.25),
        "bool": True,
        "path": "/tmp/data.npy",
        "nested": {"values": [2, "ok"]},
    }


def test_sanitize_params_rejects_unsupported_types() -> None:
    class Foo:
        pass

    with pytest.raises(TypeError):
        sanitize_params({"bad": Foo()})


def test_context_round_trip() -> None:
    ctx = EmbedContext(
        dataset_name="digits",
        embed_method_name="pacmap-plugin",
        embed_method_variant="debug",
        drnb_home=Path("/tmp/drnb"),
        data_sub_dir="data",
        nn_sub_dir="nn",
        triplet_sub_dir="trip",
        experiment_name="exp1",
    )
    payload = context_to_payload(ctx)
    restored = context_from_payload(payload)
    assert restored is not None
    assert restored.dataset_name == ctx.dataset_name
    assert restored.embed_method_name == ctx.embed_method_name
    assert restored.embed_method_variant == ctx.embed_method_variant
    assert restored.drnb_home == ctx.drnb_home
