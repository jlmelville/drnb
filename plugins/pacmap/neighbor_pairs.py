import numpy as np
import pacmap
from numba import njit


def make_pacmap(*, local_scale: bool, **params) -> pacmap.PaCMAP:
    """Honor plain k-NN even when PaCMAP has to do its own neighbor search."""
    if local_scale or params.get("pair_neighbors") is not None:
        return pacmap.PaCMAP(**params)

    from pacmap.pacmap import compute_nearest_neighbors

    class UnscaledPaCMAP(pacmap.PaCMAP):
        def sample_pairs(self, X, save_tree):
            # X has already gone through PaCMAP's optional PCA. Match its
            # candidate search, then rank by distance without local scaling.
            self.tree, indices, distances = compute_nearest_neighbors(
                X,
                min(self.n_neighbors + 50, len(X) - 1),
                self.distance,
                self.knn_backend,
                params.get("random_state"),
            )
            self.pair_neighbors = pacmap.sample_neighbors_pair(
                X, distances, indices, self.n_neighbors
            )
            return super().sample_pairs(X, save_tree)

    return UnscaledPaCMAP(**params)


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
