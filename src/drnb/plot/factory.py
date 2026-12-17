from __future__ import annotations

from collections.abc import Callable

from drnb.plot.protocol import PlotterProtocol
from drnb.util import get_method_and_args


def create_plotters(
    plot: bool | dict | str = True, plot_kwargs: dict | None = None
) -> list[PlotterProtocol]:
    """Create a list of plotters based on the plot and plot_kwargs arguments."""

    backend = "seaborn"

    def _load_seaborn_plotter():
        from drnb.plot.seaborn import SeabornPlotter

        return SeabornPlotter

    def _load_plotly_plotter():
        from drnb.plot.plotly import PlotlyPlotter

        return PlotlyPlotter

    plotter_cls_factory: Callable[[], type] = _load_seaborn_plotter

    if isinstance(plot, dict):
        plot_kwargs = plot
        plot = True
    plot_kwargs = dict(plot_kwargs or {})
    backend = plot_kwargs.pop("backend", backend)

    if isinstance(plot, str):
        backend = plot
        plot = True

    if backend == "seaborn":
        plotter_cls_factory = _load_seaborn_plotter
    elif backend == "plotly":
        plotter_cls_factory = _load_plotly_plotter
    else:
        raise ValueError(f"Unknown plot backend {backend}")

    if not plot:
        return []

    plotters: list[PlotterProtocol] = []
    plotter_cls = plotter_cls_factory()

    color_by = plot_kwargs.pop("color_by", [])
    if not isinstance(color_by, (list, tuple)):
        color_by = [color_by]

    if color_by:
        from drnb.plot.colorby import create_color_by

        color_by = [create_color_by(cby) for cby in color_by]

    extras = plot_kwargs.pop("extras", [])
    plotters.append(plotter_cls.new(**plot_kwargs))
    for cby in color_by:
        pkwargs1 = dict(plot_kwargs)
        pkwargs1["color_by"] = cby
        plotters.append(plotter_cls.new(**pkwargs1))

    for extra in extras:
        extra, extra_kwds = get_method_and_args(extra, {})

        if extra == "nnphist":
            from drnb.plot.nphistogram import NbrPreservationHistogram

            plotters.append(NbrPreservationHistogram(**extra_kwds))
        elif extra == "rthist":
            from drnb.plot.rthistogram import RandomTripletHistogram

            plotters.append(RandomTripletHistogram(**extra_kwds))
        elif extra == "rpscatter":
            from drnb.plot.rpdscatterplot import RandomPairDistanceScatterplot

            plotters.append(RandomPairDistanceScatterplot(**extra_kwds))
        elif extra == "lidhist":
            from drnb.plot.lidhistogram import LidHistogram

            plotters.append(LidHistogram(**extra_kwds))
        else:
            raise ValueError(f"Unknown plot type '{extra}'")
    return plotters
