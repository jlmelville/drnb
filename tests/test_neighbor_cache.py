"""Check neighbor identities and distances across fresh searches and cache reads."""

import numpy as np
import pytest

from drnb.neighbors import compute, nbrinfo

X = np.array([[0.0], [0.0], [2.0], [5.0]])


def test_exact_preference_applies_only_to_usable_files(tmp_path):
    for suffix in ("2.euclidean.exact.sklearn", "4.euclidean.approximate.hnsw"):
        (tmp_path / f"toy.{suffix}.idx.npy").touch()
        (tmp_path / f"toy.{suffix}.dist.npy").touch()

    def lookup(**kwargs):
        return nbrinfo.find_candidate_neighbors_info(
            tmp_path, "toy", metric="euclidean", **kwargs
        )

    assert lookup(n_neighbors=2).method == "sklearn"
    assert lookup(n_neighbors=3).method == "hnsw"
    assert lookup(n_neighbors=3, exact=True) is None
    assert lookup(method="hnsw").method == "hnsw"
    assert lookup(method="annoy") is None
    (tmp_path / "toy.2.euclidean.exact.sklearn.dist.npy").unlink()
    assert lookup(n_neighbors=2).method == "hnsw"
    assert lookup(n_neighbors=2, require_distance=False).method == "sklearn"


def test_request_does_not_publish_an_impossible_width(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    request = compute.NeighborsRequest(
        method="sklearn", n_neighbors=[2, 5], file_types=["npy"]
    )
    paths = request.create_neighbors(X, "toy")
    assert {p.name for p in paths} == {
        "toy.2.euclidean.exact.sklearn.idx.npy",
        "toy.2.euclidean.exact.sklearn.dist.npy",
    }
    assert len(list((tmp_path / "nn").iterdir())) == 2


def test_short_legacy_file_is_a_cache_miss(tmp_path):
    np.save(tmp_path / "toy.5.euclidean.exact.sklearn.idx.npy", np.zeros((4, 4)))
    assert (
        nbrinfo.read_neighbors(
            tmp_path, "toy", n_neighbors=5, metric="euclidean", require_distance=False
        )
        is None
    )


@pytest.mark.parametrize("distances", [True, False])
def test_self_is_identified_by_row_even_when_distances_tie(distances):
    nearest = compute.calculate_neighbors(
        X, 1, method="sklearn", include_self=False, return_distance=distances
    )
    assert nearest.idx[0, 0] == 1
    assert nearest.idx[1, 0] == 0
    if distances:
        np.testing.assert_allclose(nearest.dist[:, 0], [0, 0, 2, 3])
    else:
        assert nearest.dist is None
    for k in (1, 10):
        result = compute.calculate_neighbors(X, k, method="sklearn")
        assert result.info.n_nbrs == result.idx.shape[1] == min(k, len(X))
        np.testing.assert_array_equal(result.idx[:, 0], np.arange(len(X)))
        np.testing.assert_allclose(result.dist, np.abs(X - X[result.idx, 0]))


def test_legacy_ties_match_fresh_self_queries_without_rewriting_files(tmp_path):
    path = tmp_path / "toy.2.euclidean.exact.sklearn.idx.npy"
    np.save(path, [[0, 1], [0, 1], [2, 0], [3, 2]])
    np.save(nbrinfo.idx_to_dist(path), [[0, 0], [0, 0], [0, 2], [0, 3]])
    cached = nbrinfo.read_neighbors(tmp_path, "toy", n_neighbors=2, metric="euclidean")
    np.testing.assert_array_equal(cached.idx[1], [1, 0])
    np.testing.assert_allclose(cached.dist, np.abs(X - X[cached.idx, 0]))
    np.testing.assert_array_equal(np.load(path)[1], [0, 1])
