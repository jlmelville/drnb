from drnb.types import DistanceFunc


def distance_function(name: str) -> DistanceFunc:
    """Get a distance function by name. The function must be implemented in
    pynndescent.distances."""
    # Importing PyNNDescent compiles kernels even for callers that only read graphs.
    from pynndescent import distances

    if hasattr(distances, name):
        return getattr(distances, name)
    raise ValueError(f"No distance function '{name}'.")
