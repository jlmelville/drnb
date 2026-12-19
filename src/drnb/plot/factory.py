from __future__ import annotations

from drnb.plot.protocol import PlotterProtocol
from drnb.util import as_action_list, get_method_and_args


def plotter_class(backend: str):
    """Load just the requested backend for a single plot or a whole recipe."""
    if backend == "seaborn":
        from drnb.plot.seaborn import SeabornPlotter

        return SeabornPlotter
    if backend == "plotly":
        from drnb.plot.plotly import PlotlyPlotter

        return PlotlyPlotter
    raise ValueError(f"Unknown plot backend {backend!r}")


def create_plotters(
    plot: bool | dict | str = True, plot_kwargs: dict | None = None
) -> list[PlotterProtocol]:
    """Create a list of plotters based on the plot and plot_kwargs arguments."""

    if isinstance(plot, dict):
        plot_kwargs = plot
        plot = True
    plot_kwargs = dict(plot_kwargs or {})
    backend = plot_kwargs.pop("backend", "seaborn")

    if isinstance(plot, str):
        backend = plot
        plot = True

    if not plot:
        return []
    plotter_cls = plotter_class(backend)
    color_by = as_action_list(plot_kwargs.pop("color_by", None))
    extras = as_action_list(plot_kwargs.pop("extras", None))
    plotters: list[PlotterProtocol] = [plotter_cls(**plot_kwargs)]
    if color_by:
        from drnb.plot.colorby import create_color_by

        for spec in color_by:
            plotters.append(plotter_cls(color_by=create_color_by(spec), **plot_kwargs))

    for extra in extras:
        extra, extra_kwds = get_method_and_args(extra)
        extra_kwds = extra_kwds | {"show": plot_kwargs.get("show", True)}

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
