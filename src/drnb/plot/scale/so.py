import math

from drnb.neighbors.hubness import s_occurrences
from drnb.plot.scale.occurrence import ColorByOccurrence


class ColorBySo(ColorByOccurrence):
    """Color by the number of mutual neighbors of each point."""

    name = "so"
    count = staticmethod(s_occurrences)

    @property
    def color_limits(self) -> tuple[float, float]:
        """Full range of possible scores for this diagnostic."""
        high = 1.0 if self.normalize else self.n_neighbors
        return 0.0, math.log1p(high) if self.log1p else high
