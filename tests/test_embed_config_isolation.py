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
    assert not overridden.params["whiten"]
    assert check_embed_method(method)[1]["params"] == {"whiten": True}
    assert create_embedder(method).params == {"whiten": True}
