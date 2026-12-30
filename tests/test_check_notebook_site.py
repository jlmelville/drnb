import base64
import json
import subprocess
import sys
from io import BytesIO
from pathlib import Path

from PIL import Image


def test_comparison_figures_fit_the_published_size(monkeypatch):
    root = Path(__file__).parents[1]
    monkeypatch.syspath_prepend(root)
    from scripts.check_notebook_site import COMPARISON_ARTICLES

    for article in COMPARISON_ARTICLES:
        path = root / "notebooks" / "articles" / f"{article}.ipynb"
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        images = [
            output["data"]["image/png"]
            for cell in cells
            for output in cell.get("outputs", [])
            if "image/png" in output.get("data", {})
        ]
        assert images, f"No stored comparisons in {article}"
        for number, png in enumerate(images, 1):
            # The site optimizer shrinks a whole grid if either edge exceeds 3200.
            with Image.open(BytesIO(base64.b64decode(png))) as figure:
                assert max(figure.size) <= 3200, (article, number, figure.size)


def test_rendered_notebook_site(tmp_path):
    script = Path(__file__).parents[1] / "scripts/check_notebook_site.py"

    def check():
        return subprocess.run(
            [sys.executable, script, tmp_path], capture_output=True, text=True
        )

    articles = tmp_path / "articles"
    articles.mkdir()
    (tmp_path / "index.html").write_text(
        '<title>Home – drnb</title><h1 class="title">Home</h1>'
        '<a href="articles/one.html?mode=full#caf%C3%A9">Result</a>',
        encoding="utf-8",
    )
    one = articles / "one.html"
    one.write_text(
        '<title>First – drnb</title><h1 class="title visible">First</h1>'
        '<p id="café"><a href="#café">Result</a></p>'
        '<img src="../my%20plot.png"><a href="../">Home</a>'
        '<a href="https://example.invalid/#external">External</a>',
        encoding="utf-8",
    )
    (tmp_path / "my plot.png").touch()
    recall = articles / "recall.html"
    page = (
        '<title>Recall</title><h1 class="title">Recall</h1>'
        '<img class="figure-img img-fluid" src="../my%20plot.png" alt="Two groups">'
    )
    recall.write_text(page, encoding="utf-8")
    assert check().returncode == 0
    recall.write_text(page + '<img class="figure-img" alt=" ">', encoding="utf-8")

    # Quarto can give an article a browser title even with an empty heading.
    one.write_text(
        '<title>Home – drnb</title><h1 class="title"> </h1>'
        '<h1>Later section</h1><img src="missing.png">',
        encoding="utf-8",
    )
    (articles / "two.html").write_text(
        '<title>  </title><h1 class="title">Second</h1>', encoding="utf-8"
    )
    result = check()
    assert result.returncode != 0
    assert "one.html shares its title with index.html" in result.stderr
    assert "one.html has no page heading" in result.stderr
    assert "two.html has no browser title" in result.stderr
    assert "recall.html figure 2 has no description" in result.stderr
    assert "missing.png" in result.stderr
    assert "articles/one.html?mode=full#caf%C3%A9" in result.stderr
