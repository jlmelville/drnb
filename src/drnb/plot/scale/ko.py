from drnb.neighbors.hubness import k_occurrences
from drnb.plot.scale.occurrence import ColorByOccurrence


class ColorByKo(ColorByOccurrence):
    """Color by how often a point occurs in other points’ neighbor lists."""

    name = "ko"
    count = staticmethod(k_occurrences)
