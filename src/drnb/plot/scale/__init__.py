from dataclasses import dataclass
from typing import Self

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Colormap


@dataclass
class ColorScale:
    """Wrapper for a color scale function. When called, returns a ScalarMappable for
    use with a colorbar. If vmin or vmax are not set, they are set to the min and max
    of the data. If palette is not set, it is set to the palette of the color_by
    function."""

    vmin: float | None = None
    vmax: float | None = None
    palette: str | Colormap | None = None

    @classmethod
    def new(cls, kwds: dict | None) -> Self:
        """Create a new ColorScale object from a dictionary of keyword arguments."""
        if kwds is None:
            return cls()
        return cls(**kwds)

    def resolve(
        self,
        y: np.ndarray,
        vmin: float | None,
        vmax: float | None,
        palette: str | Colormap | None,
    ) -> tuple[float, float, str | Colormap | None]:
        """Resolve the effective vmin, vmax and palette for a set of values."""
        low = self.vmin if self.vmin is not None else vmin
        high = self.vmax if self.vmax is not None else vmax
        values = np.asarray(y)
        valid = np.isfinite(values)
        if not valid.any():
            raise ValueError("No finite color values to plot")
        if low is None or high is None:
            finite = values[valid]
            if low is None:
                low = finite.min()
            if high is None:
                high = finite.max()
        if low > high:
            raise ValueError("Color minimum exceeds maximum")
        if low == high:
            # Match the expansion a Matplotlib colorbar applies to a constant.
            # Do it before coloring points, so they use the same midpoint.
            center = float(low)
            margin = 0.1 * abs(center) if center else 0.1
            low, high = center - margin, center + margin
        return low, high, self.palette or palette or "viridis"

    def __call__(
        self,
        y: np.ndarray,
        vmin: float | None,
        vmax: float | None,
        palette: str | Colormap | None,
    ) -> plt.cm.ScalarMappable:
        _vmin, _vmax, _palette = self.resolve(y, vmin, vmax, palette)

        norm = plt.Normalize(_vmin, _vmax)
        sm = plt.cm.ScalarMappable(cmap=_palette, norm=norm)
        sm.set_array([])

        return sm
