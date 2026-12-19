from drnb.neighbors.hubness import s_occurrences
from drnb.plot.scale.occurrence import ColorByOccurrence


class ColorBySo(ColorByOccurrence):
    """Color by the number of mutual neighbors of each point."""

    name = "so"
    count = staticmethod(s_occurrences)
