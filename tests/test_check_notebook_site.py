import base64
import json
import subprocess
import sys
from io import BytesIO
from pathlib import Path

from PIL import Image


def test_comparison_figures_fit_the_published_size():
    def check_size(png, source):
        # The site optimizer shrinks a whole grid if either edge exceeds 3200.
        with Image.open(png) as figure:
            assert max(figure.size) <= 3200, (source, figure.size)

    articles = Path(__file__).parents[1] / "notebooks" / "articles"
    for path in (articles / "figures").glob("*.png"):
        check_size(path, path.name)
    for path in articles.glob("[!_]*.ipynb"):
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        images = (
            output["data"]["image/png"]
            for cell in cells
            for output in cell.get("outputs", [])
            if "image/png" in output.get("data", {})
        )
        for number, png in enumerate(images, 1):
            check_size(BytesIO(base64.b64decode(png)), (path.name, number))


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
        '<img class="figure-img" src="../my%20plot.png" alt="One group">'
        '<a href="../">Home</a>'
        '<a href="https://example.invalid/#external">External</a>',
        encoding="utf-8",
    )
    (tmp_path / "my plot.png").touch()
    comparison = articles / "new-comparison.html"
    page = (
        '<title>Recall</title><h1 class="title">Recall</h1>'
        '<img class="figure-img img-fluid" src="../my%20plot.png" alt="Two groups">'
    )
    comparison.write_text(page, encoding="utf-8")
    assert check().returncode == 0
    comparison.write_text(
        page + '<img class="figure-img" alt=" "><img class="figure-img">',
        encoding="utf-8",
    )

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
    assert "two.html has no comparison figures" in result.stderr
    assert "new-comparison.html figure 2 has no description" in result.stderr
    assert "new-comparison.html figure 3 has no description" in result.stderr
    assert "missing.png" in result.stderr
    assert "articles/one.html?mode=full#caf%C3%A9" in result.stderr
