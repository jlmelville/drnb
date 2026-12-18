import numpy as np
import pacmap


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
def create_neighbor_pairs(nbr_idx: np.ndarray, n_neighbors: int) -> np.ndarray:
    """Create pairs of neighbor indices from k-nearest neighbor indices."""
    if n_neighbors > nbr_idx.shape[1]:
        raise ValueError(
            f"n_neighbors ({n_neighbors}) must be <= number of columns in "
            f"nbr_idx ({nbr_idx.shape[1]})"
        )

    n = len(nbr_idx)
    pairs = np.zeros((n * n_neighbors, 2), dtype=np.int32)
    for i in range(n):
        for j in range(n_neighbors):
            pairs[i * n_neighbors + j] = [i, nbr_idx[i, j + 1]]
    return pairs
