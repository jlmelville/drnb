"""Check titles, local links and comparison figures in the rendered Quarto site."""

import argparse
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

# Older articles still have figures without descriptions.
COMPARISON_ARTICLES = (
    "recall",
    "pacmap-local-scaling",
    "pacmap-repeats",
    "tsne-affinity",
    "tsne-repeats",
    "umap-annealed-neighbors-01",
    "umap-annealed-neighbors-02-tumap",
    "umap-annealed-neighbors-03-pca",
    "umapspectral",
    "embed-distances",
)


class Page(HTMLParser):
    def __init__(self, path: Path):
        super().__init__()
        self.ids: set[str] = set()
        self.links: set[str] = set()
        self.figure_descriptions: list[str] = []
        self.title = ""
        self.heading = ""
        self.reading = None
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if anchor := attrs.get("id"):
            self.ids.add(anchor)
        if link := attrs.get("href") or attrs.get("src"):
            self.links.add(link)
        if tag == "img" and "figure-img" in (attrs.get("class") or "").split():
            self.figure_descriptions.append((attrs.get("alt") or "").strip())
        if tag == "title" or (
            tag == "h1" and "title" in (attrs.get("class") or "").split()
        ):
            self.reading = tag

    def handle_data(self, data):
        if self.reading == "title":
            self.title += data
        elif self.reading == "h1":
            self.heading += data

    def handle_endtag(self, tag):
        if tag == self.reading:
            self.reading = None


def check_site(site: Path) -> list[str]:
    site = site.resolve()
    index = site / "index.html"
    articles = sorted((site / "articles").glob("*.html"))
    if not index.is_file() or not articles:
        return [f"Expected a rendered index and articles in {site}"]

    pages = {path: Page(path) for path in [index, *articles]}
    errors = []
    titles = {}
    for path, page in pages.items():
        name = path.relative_to(site)
        title = " ".join(page.title.split())
        if not title:
            errors.append(f"{name} has no browser title")
        elif title in titles:
            errors.append(f"{name} shares its title with {titles[title]} ({title})")
        else:
            titles[title] = name
        # Quarto can supply a filename as the browser title for an empty heading.
        if not page.heading.strip():
            errors.append(f"{name} has no page heading")
        if path.stem in COMPARISON_ARTICLES:
            if not page.figure_descriptions:
                errors.append(f"{name} has no comparison figures")
            for number, description in enumerate(page.figure_descriptions, 1):
                if not description:
                    errors.append(f"{name} figure {number} has no description")

        for link in sorted(page.links):
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            target = (path.parent / unquote(url.path)).resolve() if url.path else path
            if target.is_dir():
                target /= "index.html"
            if not target.is_relative_to(site) or not target.is_file():
                errors.append(f"{name} links to a missing file: {link}")
            elif url.fragment and target in pages:
                if unquote(url.fragment) not in pages[target].ids:
                    errors.append(f"{name} links to a missing section: {link}")
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    errors = check_site(parser.parse_args().site)
    if errors:
        raise SystemExit("\n".join(errors))
    print("Rendered titles, headings, comparison figures and local links checked.")
