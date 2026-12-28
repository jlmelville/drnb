import faiss
import numpy as np
import pacmap
from numba import njit
from pacmap.pacmap import compute_nearest_neighbors, scale_dist


def _repair_self_neighbors(tree, x, indices, distances, metric):
    """Recover tied peers discarded by PaCMAP 0.9.1's unconditional [:, 1:]."""
    rows = np.flatnonzero((indices == np.arange(len(x))[:, None]).any(axis=1))
    if not len(rows):
        return

    # Repeat only the affected queries on the same index, in its original units.
    queries = x[rows]
    if metric == "angular":
        faiss.normalize_L2(queries)
    width = indices.shape[1]
    dist, ids = tree.search(queries, width + 1)
    if metric == "euclidean":
        dist = np.sqrt(dist)
    elif metric == "angular":
        dist = np.sqrt(2 * (1 - np.minimum(dist, 1)))
    for row, peers, values in zip(rows, ids, dist, strict=True):
        keep = peers != row
        indices[row] = peers[keep][:width]
        distances[row] = values[keep][:width]


def make_pacmap(*, local_scale: bool, model=pacmap.PaCMAP, **params) -> pacmap.PaCMAP:
    """Select non-self neighbors after the estimator's optional PCA."""
    if params.get("pair_neighbors") is not None:
        return model(**params)

    class NonSelfNeighbors(model):
        def sample_pairs(self, X, save_tree):
            self.tree, indices, distances = compute_nearest_neighbors(
                X,
                min(self.n_neighbors + 50, len(X) - 1),
                self.distance,
                self.knn_backend,
                params.get("random_state"),
            )
            if self.knn_backend == "faiss":
                _repair_self_neighbors(self.tree, X, indices, distances, self.distance)
            if local_scale:
                # Match generate_pair's ranks 4-6 after excluding self.
                sigma = np.maximum(distances[:, 3:6].mean(axis=1), 1e-10)
                distances = scale_dist(distances, sigma, indices)
            self.pair_neighbors = pacmap.sample_neighbors_pair(
                X, distances, indices, self.n_neighbors
            )
            return super().sample_pairs(X, save_tree)

    return NonSelfNeighbors(**params)


# See also:
# https://github.com/YingfanWang/PaCMAP/blob/master/demo/specify_nn_demo.py
@njit(cache=True)
def create_neighbor_pairs(nbr_idx: np.ndarray, n_neighbors: int) -> np.ndarray:
    """Take the first non-self neighbors in order, even when distances tie."""
    if not 0 < n_neighbors <= nbr_idx.shape[1]:
        raise ValueError("Requested neighbor count must fit the supplied graph")
    pairs = np.empty((len(nbr_idx) * n_neighbors, 2), dtype=np.int32)
    for i in range(len(nbr_idx)):
        start = i * n_neighbors
        count = 0
        for j in nbr_idx[i]:
            if j == i:
                continue
            pairs[start + count, 0] = i
            pairs[start + count, 1] = j
            count += 1
            if count == n_neighbors:
                break
        if count < n_neighbors:
            raise ValueError("Too few non-self neighbors")
    return pairs
