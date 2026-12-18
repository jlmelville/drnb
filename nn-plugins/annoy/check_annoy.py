"""Check the installed Annoy extension in a plugin's Python environment."""

from random import Random

from annoy import AnnoyIndex

rng = Random(124)
index = AnnoyIndex(12, "euclidean")
for i in range(96):
    index.add_item(i, [rng.gauss(0, 1) for _ in range(12)])
index.build(20, n_jobs=1)

for i in range(96):
    count = len(set(index.get_nns_by_item(i, 15)))
    if count != 15:
        raise SystemExit(f"Expected 15 distinct neighbors from Annoy, got {count}")
