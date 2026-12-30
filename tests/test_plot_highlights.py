"""Label selection and annotations on existing embedding results."""

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgba_array
from matplotlib.figure import Figure
from matplotlib.text import Annotation

from drnb.embed.context import EmbedContext
from drnb.eval.base import EvalResult
from drnb.plot import Callout, embedding_labels, plot_embedding, plot_grid


def test_highlights_draw_last_with_their_original_colors_and_legend():
    coords = np.array([[0, 1], [2, 3], [0, 1], [6, 7]])
    labels = pd.Series(
        pd.Categorical(["C", "B", "A", "C"], categories=["A", "B", "C"]),
        index=[3, 1, 1, 2],
    )
    ax = plot_embedding(
        coords,
        ax=Figure().subplots(),
        labels=labels,
        palette=["red", "green", "blue"],
        highlight=["B", "C"],
        other_color="gray",
        alpha_scale=1,
    )
    background, foreground = ax.collections
    np.testing.assert_array_equal(background.get_offsets(), coords[[2]])
    np.testing.assert_array_equal(foreground.get_offsets(), coords[[0, 1, 3]])
    np.testing.assert_allclose(
        np.asarray(background.get_facecolor()), to_rgba_array("gray")
    )
    np.testing.assert_allclose(
        np.asarray(foreground.get_facecolor()), to_rgba_array(["blue", "green", "blue"])
    )
    legend = ax.get_legend()
    assert legend is not None
    assert [s.get_text() for s in legend.get_texts()] == ["B", "C"]
    assert labels.tolist() == ["C", "B", "A", "C"]


def test_callout_tracks_original_rows_after_alignment_reflection_and_filtering(
    tmp_path,
):
    (tmp_path / "data").mkdir()
    target = pd.DataFrame(
        {"batch": [1, 2, 3, 4, 5], "digit": ["5", "8", "3", "8", "8"]}
    )
    target.to_feather(tmp_path / "data/toy-digits.feather")
    ctx = EmbedContext("toy", "pca", drnb_home=tmp_path, target_suffix="digits")
    coords = np.array([[1.0, 0.0], [2.0, 4.0], [6.0, 2.0], [5.0, 3.0], [9.0, 8.0]])
    rotated = coords[:, ::-1] + 17
    original = rotated.copy()
    first = {"coords": coords, "context": ctx}
    second = {
        "coords": rotated,
        "context": ctx,
        "evaluations": [EvalResult("NNP", "nnp-15", 0.75)],
    }
    assert embedding_labels(first).tolist() == target["digit"].tolist()
    batch = embedding_labels(first, "batch")
    mask = batch.isin([2, 5])
    grid = plot_grid(
        {"toy": {"A": first, "B": second}},
        axes=Figure().subplots(1, 2),
        flipx=True,
        highlight={"5": "orange", "8": "purple"},
        other_color=None,
        label_centers=True,
        callouts=[Callout("Two eights", mask, offset=(10, 20))],
        metrics="nnp-15",
        alpha_scale=1,
    )
    assert grid is not None
    _, panels = grid
    for ax in panels[0]:
        (points,) = ax.collections
        np.testing.assert_allclose(
            points.get_offsets(), coords[[0, 1, 3, 4]] * [-1, 1], atol=1e-12
        )
        np.testing.assert_allclose(
            points.get_facecolor(),
            to_rgba_array(["orange", "purple", "purple", "purple"]),
        )
        texts = {t.get_text(): t for t in ax.texts}
        assert "3" not in texts
        np.testing.assert_allclose(texts["8"].get_position(), [-5, 4])
        arrow = texts["Two eights"]
        assert isinstance(arrow, Annotation)
        np.testing.assert_allclose(arrow.xy, [-5.5, 6])
        assert arrow.get_position() == (10, 20)
    assert "15-NN overlap   75.0%" in [t.get_text() for t in panels[0, 1].texts]
    np.testing.assert_array_equal(second["coords"], original)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"highlight": [8]}, "Unknown highlight"),
        ({"highlight": []}, "at least one label"),
        ({"callouts": [Callout("Short", [True])]}, "one boolean"),
        ({"callouts": [Callout("Empty", [False, False])]}, "at least one point"),
        (
            {
                "highlight": ["8"],
                "other_color": None,
                "callouts": [Callout("Hidden", [True, True])],
            },
            "hidden points",
        ),
        ({"highlight": ["8"], "color_by": "nbrpres"}, "color_by"),
    ],
)
def test_invalid_selections_fail_before_drawing(options, message):
    ax = Figure().subplots()
    with pytest.raises(ValueError, match=message):
        plot_embedding(np.eye(2), ax=ax, labels=np.array(["8", "5"]), **options)
    assert not ax.collections
