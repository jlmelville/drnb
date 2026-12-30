"""Local styles for static plots. Themes never select a data palette."""

from contextlib import nullcontext
from dataclasses import dataclass, replace

DEFAULT_OTHER_COLOR = "#b8c5cf"


@dataclass(frozen=True)
class Theme:
    """Copy a preset with dataclasses.replace to customize one plot."""

    background: str | None = None
    text: str | None = None
    muted: str | None = None
    accent: str | None = None
    font_family: str | None = None
    rule: str = "#dddddd"
    title_size: float = 17
    row_title_size: float | str = "medium"
    heading_size: float | str = "large"
    caption_size: float | str = "small"
    horizontal_labels: bool = False
    row_dividers: bool = False


default = Theme()
paper = Theme(
    background="#fcfcfa",
    text="#163047",
    muted="#435d70",
    accent="#046d61",
    rule="#d4e0e3",
    row_title_size=11,
    heading_size=11,
    caption_size=10,
    horizontal_labels=True,
    row_dividers=True,
)
dark = replace(
    paper,
    background="#101d2b",
    text="#f1f6ff",
    muted="#b7c9d9",
    accent="#7fe5d5",
    rule="#364d5e",
)

type ThemeSpec = Theme | str


def resolve(theme: ThemeSpec) -> Theme:
    if isinstance(theme, Theme):
        return theme
    presets = {"default": default, "paper": paper, "dark": dark}
    if theme not in presets:
        raise ValueError(
            f"Unknown theme {theme!r}. Choose from {list(presets)} or pass a Theme"
        )
    return presets[theme]


def context(theme: Theme):
    """Style newly created artists, including legends and colorbars, for one call."""
    if theme == default:
        return nullcontext()

    import matplotlib as mpl

    settings = mpl.RcParams()
    if theme.font_family is not None:
        settings["font.family"] = theme.font_family
    if theme.background is not None:
        settings["figure.facecolor"] = settings["axes.facecolor"] = theme.background
    if theme.muted is not None:
        settings["axes.edgecolor"] = settings["axes.labelcolor"] = theme.muted
        settings["xtick.color"] = settings["ytick.color"] = theme.muted
    if theme.text is not None:
        settings["text.color"] = theme.text
    if theme.accent is not None:
        settings["axes.titlecolor"] = theme.accent
    return mpl.rc_context(settings)
