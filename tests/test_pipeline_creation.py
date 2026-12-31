from typing import assert_type, override

import numpy as np
import pytest
from scipy.spatial.distance import pdist

from drnb.embed import check_embed_method, embedder, get_coords, get_embedder_name
from drnb.embed.base import Embedder
from drnb.embed.factory import create_embedder
from drnb.embed.pca import Pca
from drnb.embed.pipeline import (
    create_pipeline,
    embed,
    standard_eval,
    standard_pipeline,
    standard_run,
)
from drnb.embed.umap import Umap
from drnb.eval.globalscore import GlobalScore
from drnb.eval.nbrpres import NbrPreservationEval
from drnb.eval.rpc import RandomPairCorrelEval
from drnb.eval.rte import RandomTripletEval
from drnb.plugins.external import ExternalEmbedder
from drnb.types import PipelineResult


@pytest.mark.parametrize(
    "method",
    [
        embedder(
            "pacmap", local_scale=False, params={"n_neighbors": 15, "apply_pca": True}
        ),
        (
            "pacmap",
            {"local_scale": False, "params": {"n_neighbors": 15, "apply_pca": True}},
        ),
    ],
)
def test_parameter_override_preserves_wrapper_and_other_settings(method):
    assert check_embed_method(method, params={"apply_pca": False}) == (
        "pacmap",
        {"local_scale": False, "params": {"n_neighbors": 15, "apply_pca": False}},
    )


def test_chain_requires_per_method_parameters():
    chain = ["pca", embedder("rescale", max_coord=3)]
    assert check_embed_method(chain) == [
        ("pca", {"params": {}}),
        ("rescale", {"max_coord": 3, "params": {}}),
    ]
    with pytest.raises(ValueError, match="params must be None"):
        check_embed_method(chain, params={"whiten": True})


def test_embed_directs_chains_to_create_pipeline():
    rows = np.random.default_rng(42).normal(size=(20, 4))
    with pytest.raises(ValueError, match="create_pipeline"):
        embed(rows, method=["pca", "rescale"])


@pytest.mark.parametrize(
    "options", [{}, {"random_state": 0}, {"params": {"whiten": True}}]
)
def test_chain_rejects_shared_options_before_building_any_step(options):
    def unexpected_factory(**kwargs):
        pytest.fail("constructed a step with invalid chain options")

    with pytest.raises(ValueError, match="embed_kwds.*chain"):
        create_embedder([unexpected_factory, "rescale"], embed_kwds=options)


def test_mixed_chain_keeps_wrapper_and_plugin_options_separate(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    pipeline = standard_pipeline(
        [
            embedder("umap", use_precomputed_knn=False),
            "rescale",
            ("tsne", {"perplexity": 7}),
        ],
        extra_plot=False,
    )
    assert pipeline.embed_method_name == "umap+rescale+tsne"
    assert isinstance(pipeline.embedder, list)
    umap, _, tsne = pipeline.embedder
    assert isinstance(umap, Umap) and not umap.use_precomputed_knn
    assert isinstance(tsne, ExternalEmbedder) and tsne.method == "tsne"
    assert tsne.params == {"perplexity": 7}


@pytest.mark.parametrize("extra", ["gs", ["gs"], ("gs", {})])
def test_extra_evaluator_appends_to_standard_metrics(extra):
    pipeline = standard_pipeline("pca", extra_eval=extra, extra_plot=False)
    assert pipeline.evaluators[-1] == GlobalScore()
    assert len(pipeline.evaluators) == 4


def test_invalid_method_tuple():
    with pytest.raises(ValueError, match="Unexpected format"):
        get_embedder_name(("umap",))


@pytest.mark.parametrize("method", ["pca", embedder("pca", params={"whiten": False})])
def test_standard_pipeline_applies_override(method, tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    pipeline = standard_pipeline(method, params={"whiten": True}, extra_plot=False)
    assert pipeline.embed_method_name == "pca"
    assert pipeline.evaluators == [
        RandomTripletEval(),
        RandomPairCorrelEval(),
        NbrPreservationEval(n_neighbors=[15, 50, 150]),
    ]
    x = np.array([[0, 0], [4, 0], [0, 1], [4, 1]], dtype=float)
    assert not isinstance(pipeline.embedder, list)
    coords = get_coords(pipeline.embedder.embed(x))
    assert pipeline.embedder.params == {"whiten": True}
    np.testing.assert_allclose(np.cov(coords, rowvar=False), np.eye(2), atol=1e-12)


def test_pipeline_uses_tuple_coordinates_without_changing_the_raw_embedder(tmp_path):
    class WithExtra(Embedder):
        @override
        def embed_impl(self, x, params, ctx=None):
            return x[:, :2], {"iterations": 3}

    data = np.arange(12).reshape(4, 3)
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", data)
    pipeline = create_pipeline(
        WithExtra, data_config={"drnb_home": tmp_path}, plot=False
    )
    result = pipeline.run("toy")
    np.testing.assert_array_equal(result["coords"], data[:, :2])
    assert "evaluations" not in result
    raw = WithExtra().embed(data)
    assert isinstance(raw, tuple) and raw[1] == {"iterations": 3}


def test_in_place_pca_preserves_the_features_used_for_scoring(tmp_path):
    data = np.random.default_rng(123).normal(size=(30, 7)).astype(np.float32) + 3
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", data)
    original = data.copy()
    coords = get_coords(Pca(params={"copy": False}).embed(data))
    np.testing.assert_array_equal(data, original)
    pipeline = create_pipeline(
        ("pca", {"params": {"copy": False}}),
        data_config={"drnb_home": tmp_path},
        plot=False,
        eval_metrics=[("rpc", {"metric": "cosine", "random_state": 42})],
    )
    (score,) = pipeline.run("toy")["evaluations"]
    expected = RandomPairCorrelEval(metric="cosine", random_state=42)
    assert score.value == pytest.approx(expected.evaluate(original, coords).value)


def test_chain_rescales_pca_coordinates_for_each_dataset(tmp_path):
    # Both inputs lie in a plane, so PCA preserves all pairwise distances.
    x = np.array([[0, 0, 1], [4, 0, 1], [0, 1, 1], [4, 1, 1], [2, 3, 1]], dtype=float)
    datasets = {"first": x[:4], "second": x}
    (tmp_path / "data").mkdir()
    for name, data in datasets.items():
        np.save(tmp_path / "data" / f"{name}-data.npy", data)

    pipeline = create_pipeline(
        [embedder("pca"), ("rescale", {"max_coord": 3.5})],
        data_config={"drnb_home": tmp_path},
        plot=False,
    )
    assert pipeline.embed_method_name == "pca+rescale"
    results = pipeline.run_many(list(datasets))
    for name, data in datasets.items():
        coords = results[name]["coords"]
        assert coords.shape == (len(data), 2)
        assert np.abs(coords).max() == pytest.approx(3.5)
        before, after = pdist(data), pdist(coords)
        # Rescale returns float32. Allow for rounding and arbitrary PCA axis signs.
        np.testing.assert_allclose(
            after / after.max(), before / before.max(), rtol=1e-6
        )


def test_chain_keeps_the_first_initializer_across_datasets_and_refits(
    tmp_path, monkeypatch
):
    from drnb.experiment import Experiment, read_experiment

    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    rng = np.random.default_rng(27)
    (tmp_path / "data").mkdir()
    datasets = ["first", "second"]
    for name in datasets:
        x = rng.normal(size=(16, 4)).astype(np.float32)
        np.save(tmp_path / "data" / f"{name}-data.npy", x)

    first = embedder(
        "smmds",
        precomputed_init=rng.normal(size=(16, 2)).astype(np.float32),
        params=dict(n_epochs=1, opt="steepd", learning_rate=0.05, random_state=6),
    )
    trial = Experiment(name="starts", datasets=datasets)
    trial.add_method(first)
    trial.add_method([first, embedder("rescale", max_coord=1.0)])
    trial.run()
    saved = read_experiment("starts")
    assert saved.status().eq("completed").all().all()
    expected = {}
    for name in datasets:
        coords = saved.result("smmds", name)["coords"]
        expected[name] = coords / np.abs(coords).max()
        np.testing.assert_allclose(
            saved.result("smmds+rescale", name)["coords"], expected[name], atol=1e-6
        )
    assert not np.allclose(expected["first"], expected["second"])
    saved.clear_task("smmds+rescale", "first")
    saved.run()
    np.testing.assert_allclose(
        saved.result("smmds+rescale", "first")["coords"], expected["first"], atol=1e-6
    )


def test_same_named_datasets_keep_their_own_graph_and_triplets(tmp_path):
    from drnb.io.pipeline import create_data_pipeline

    rng = np.random.default_rng(84)
    writer = create_data_pipeline(
        "npy",
        neighbors={"method": "sklearn", "n_neighbors": 5},
        triplets={"seed": 42},
        drnb_home=tmp_path,
    )
    for folder in ("data", "alternate"):
        writer.data_sub_dir = folder
        writer.run("toy", rng.normal(size=(32, 2)))

    # Both lossless fits must match their own input after the second write.
    for folder in ("data", "alternate"):
        result = create_pipeline(
            "pca",
            data_config={"drnb_home": tmp_path, "sub_dir": folder},
            eval_metrics=[("nnp", {"n_neighbors": 5}), ("rte", {"random_state": 42})],
            plot=False,
        ).run("toy")
        assert [score.value for score in result["evaluations"]] == [1, 1]


@pytest.mark.parametrize(("name", "other"), [("v[1]", "v1"), ("v.2", "v")])
def test_saved_graphs_and_triplets_belong_to_the_literal_name(tmp_path, name, other):
    from drnb.io.pipeline import create_data_pipeline
    from drnb.neighbors.store import read_neighbors
    from drnb.triplets import find_precomputed_triplets

    rows = np.random.default_rng(84).normal(size=(32, 2)).astype(np.float32)
    writer = create_data_pipeline(
        "npy",
        neighbors={"method": "sklearn", "n_neighbors": 5},
        triplets={"seed": 42},
        drnb_home=tmp_path,
    )
    writer.run(name, rows)
    # A shorter or glob-matching name must have an independent cache.
    writer.run(other, rows)
    writer.run(other, rows[::-1])
    graph = read_neighbors(name, 6, exact=True, drnb_home=tmp_path)
    assert graph is not None and graph.info is not None
    assert graph.info.name == name
    idx, dist = find_precomputed_triplets(name, "triplets", 5, drnb_home=tmp_path)
    assert idx is not None and dist is not None
    np.testing.assert_allclose(
        dist, np.linalg.norm(rows[:, None, None] - rows[idx], axis=-1), rtol=1e-6
    )
    result = create_pipeline(
        "pca",
        data_config={"drnb_home": tmp_path},
        eval_metrics=[("nnp", {"n_neighbors": 5}), ("rte", {"random_state": 42})],
        plot=False,
    ).run(name)
    assert [score.value for score in result["evaluations"]] == [1, 1]


@pytest.mark.parametrize("legacy", [False, True])
def test_dataset_replacement_respects_filesystem_case(tmp_path, legacy):
    from drnb.io.pipeline import create_data_pipeline

    rows = np.random.default_rng(314).normal(size=(50, 8))
    original = tmp_path / "data/demo-data.npy"
    alternate = tmp_path / "data/Demo-data.npy"
    if legacy:
        original.parent.mkdir()
        np.save(original, rows)
    else:
        create_data_pipeline(
            "npy",
            neighbors={"method": "sklearn", "n_neighbors": 5},
            triplets={"seed": 1337},
            drnb_home=tmp_path,
        ).run("demo", rows)
    update = create_data_pipeline("npy", drnb_home=tmp_path)
    if alternate.exists():
        before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        with pytest.raises(FileExistsError, match="demo"):
            update.run("Demo", rows[::-1])
        assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    else:
        update.run("Demo", rows[::-1])
        np.testing.assert_allclose(np.load(alternate), rows[::-1])
    np.testing.assert_allclose(np.load(original), rows)


def test_replacing_rows_requires_refreshing_all_graph_widths(tmp_path):
    from drnb.io.pipeline import create_data_pipeline

    def prepare(rows, widths):
        return create_data_pipeline(
            "npy",
            neighbors={"method": "sklearn", "n_neighbors": widths},
            drnb_home=tmp_path,
        ).run("toy", rows)

    data = np.random.default_rng(84).normal(size=(32, 2))
    prepare(data, 5)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    # The old width would win a five-neighbor lookup even with a fresh wider graph.
    with pytest.raises(FileExistsError, match="toy.6.euclidean"):
        prepare(data[::-1], 15)
    # Requesting the old width does not mean a shorter dataset can supply it.
    with pytest.raises(FileExistsError, match="toy.6.euclidean"):
        prepare(data[:3], 5)
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    # Rewriting the same converted rows can add another width.
    prepare(data.astype(np.float32), 15)
    with pytest.raises(FileExistsError, match="toy.16.euclidean"):
        prepare(data[::-1], 5)
    prepare(data[::-1], [5, 15])
    result = create_pipeline(
        "pca",
        data_config={"drnb_home": tmp_path},
        eval_metrics=[("nnp", {"n_neighbors": k}) for k in (5, 15)],
        plot=False,
    ).run("toy")
    assert [score.value for score in result["evaluations"]] == [1, 1]


@pytest.mark.parametrize(
    ("folder", "suffix"), [("data", "other"), ("alternate", "data")]
)
def test_replot_uses_selected_features_even_with_same_size_default_caches(
    tmp_path, folder, suffix
):
    from drnb.embed.context import read_neighbors_with_ctx
    from drnb.experiment.common import context_from_dict, context_to_dict
    from drnb.neighbors.compute import get_exact_neighbors
    from drnb.plot import plot_interactive
    from drnb.triplets import TripletsRequest

    rng = np.random.default_rng(432)
    default = rng.normal(size=(32, 6))
    selected = rng.normal(size=(32, 2))
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", default)
    (tmp_path / folder).mkdir(exist_ok=True)
    np.save(tmp_path / folder / f"toy-{suffix}.npy", selected)
    get_exact_neighbors("toy", 16, data=default, drnb_home=tmp_path)
    TripletsRequest(seed=42).create_triplets(
        default, "toy", "triplets", drnb_home=tmp_path
    )

    # Two-dimensional PCA should preserve all comparisons in the selected data.
    spec = ("rte", {"random_state": 42})
    run = create_pipeline(
        "pca",
        data_config={"drnb_home": tmp_path, "sub_dir": folder, "data_suffix": suffix},
        eval_metrics=spec,
        plot=False,
    ).run("toy")
    assert run["evaluations"][0].value == 1
    ctx = context_from_dict(context_to_dict(run["context"]))
    assert read_neighbors_with_ctx("euclidean", 16, ctx) is None
    fig = plot_interactive({"coords": run["coords"], "context": ctx}, color_by=spec)
    np.testing.assert_array_equal(fig.data[0].marker.color, np.ones(len(selected)))


def test_standard_run_keeps_the_embedding_and_standard_eval_returns_its_scores(
    tmp_path, monkeypatch
):
    from drnb.neighbors.compute import get_exact_neighbors
    from drnb.triplets import TripletsRequest

    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    data = np.random.default_rng(541).normal(size=(160, 4))
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", data)
    get_exact_neighbors("toy", 151, data=data, drnb_home=tmp_path)
    TripletsRequest(seed=42).create_triplets(
        data, "toy", "triplets", drnb_home=tmp_path
    )

    result = standard_run(
        "pca", "toy", params={"whiten": True}, extra_eval="gs", extra_plot=False
    )
    assert_type(result, PipelineResult)
    assert_type(result["coords"], np.ndarray)
    assert result["context"].dataset_name == "toy"
    np.testing.assert_allclose(
        np.cov(result["coords"], rowvar=False), np.eye(2), atol=1e-12
    )
    scores = standard_eval(
        "pca", "toy", params={"whiten": True}, extra_eval="gs", extra_plot=False
    )
    assert [score.label for score in scores] == [
        score.label for score in result["evaluations"]
    ]
    np.testing.assert_allclose(
        [score.value for score in scores],
        [score.value for score in result["evaluations"]],
    )


@pytest.mark.parametrize(
    "steps", [[], ["randproj", "pca"], ["pca", "pca"], ["pca", "anchormap"]]
)
def test_chain_requires_an_initializer_for_each_subsequent_step(steps):
    with pytest.raises(ValueError, match="(?i)chain"):
        create_pipeline(steps, plot=False)


def test_standard_pipeline_accepts_a_factory_with_parameters():
    from drnb.embed.umap.custom import UMAP, CustomUmap, custom_umap

    model = standard_pipeline(
        custom_umap(UMAP), params={"n_neighbors": 5}, extra_plot=False
    ).embedder
    assert isinstance(model, CustomUmap)
    assert model.params == {"n_neighbors": 5}
