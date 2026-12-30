import subprocess
import sys
from pathlib import Path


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
    assert check().returncode == 0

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
    assert "missing.png" in result.stderr
    assert "articles/one.html?mode=full#caf%C3%A9" in result.stderr
