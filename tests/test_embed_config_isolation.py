from drnb.embed import check_embed_method
from drnb.embed.factory import create_embedder
from drnb.experiment import Experiment, merge_experiments


def test_merge_preserves_source_method_configuration(tmp_path):
    first = Experiment(name="first", drnb_home=tmp_path)
    first.add_method("pca", params={"whiten": True})
    second = Experiment(name="second", drnb_home=tmp_path)
    merged = merge_experiments(first, second)
    assert (
        first.methods
        == merged.methods
        == [(("pca", {"params": {"whiten": True}}), "pca")]
    )


def test_reusing_tuple_after_overrides_preserves_original_parameters():
    method = ("pca", {"params": {"whiten": True}, "random_state": 42})
    overridden = create_embedder(method, embed_kwds={"params": {"whiten": False}})
    assert not isinstance(overridden, list)
    assert not overridden.params["whiten"]
    assert check_embed_method(method) == (
        "pca",
        {"params": {"whiten": True}, "random_state": 42},
    )
    original = create_embedder(method)
    assert not isinstance(original, list)
    assert original.params == {"whiten": True}


def test_learning_rate_override_stays_local_to_one_method(tmp_path, monkeypatch):
    import numpy as np

    from drnb.experiment import read_experiment

    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    (tmp_path / "data").mkdir()
    source = tmp_path / "data/toy-data.npy"
    np.save(source, np.random.default_rng(413).normal(size=(24, 5)))

    # Reuse the same optimizer options for a pair of controlled runs.
    options = {"alpha": 0.01, "decay_alpha": False}
    params = dict(opt="steepd", optargs=options, init="rand", n_epochs=3)
    exp = Experiment(name="rates", datasets=["toy"])
    exp.add_method("smmds", params=params | {"learning_rate": 0.05}, name="override")
    exp.add_method("smmds", params=params, name="base")
    exp.run()

    saved = read_experiment("rates")
    assert not np.allclose(
        saved.result("override", "toy")["coords"], saved.result("base", "toy")["coords"]
    )
    assert options == {"alpha": 0.01, "decay_alpha": False}
    assert saved.methods == exp.methods
    # Reopening a completed experiment should not trigger a fit with changed options.
    source.unlink()
    saved.run()


def test_custom_umap_preserves_constant_learning_rate():
    from drnb.embed.umap.custom import UMAP

    assert UMAP(anneal_lr=False).get_params()["anneal_lr"] is False
