# Notebook site

The [drnb notebook site](https://jlmelville.github.io/drnb/) uses Quarto
to render checked-in Jupyter notebooks to static HTML for GitHub Pages.

The site publishes the index and articles in `notebooks/articles/` whose
names do not start with `_`. The other notebooks are examples and working notes.

## Running notebooks

Select the project's `.venv` as your Jupyter kernel. The
[walkthrough](../README.md#importing-data) uses a fresh directory for its
datasets and experiments.

Ruff handles formatting outside the kernel. Older saved output can include cell timings
from `autotime`. You can run the examples without `autotime` or `lab_black`.

Check the imports and data sources before running an older notebook. The cells that
import these packages need them in the kernel, even when a plugin has its own copy.

| Notebook | Additional imports |
| --- | --- |
| `cytometry`, `galaxy10sdss`, `tomoradar` | `h5py` |
| `isofaces`, `shuttle` | `ncompress` |
| `cifar10act` | `torch`, `torchvision` |
| `do-hubs-hurt` | `openTSNE` |

Use a fresh `DRNB_HOME` when preparing data. The MNIST-1D, CIFAR-10 and
Galaxy10 SDSS notebooks check download hashes. Other sources can change.

- For [CIFAR-10 activations](../notebooks/data-pipeline/cifar10act.ipynb), run
  [CIFAR-10](../notebooks/data-pipeline/cifar10.ipynb) first. Download
  [Huy Phan's backup](https://drive.google.com/file/d/17fmN8eQdLpq2jIMQ_X0IXDPXfI9oVWgq/view?usp=sharing),
  extract `state_dicts/vgg13_bn.pt` and set `weights_path` to its location.
  The notebook checks the file's SHA-256 before loading it.
- [scrna-dr2020](../notebooks/data-pipeline/scrna-dr2020.ipynb) downloads the
  Kazer and Stuart cell type labels directly from the authors' CSV files.
- The SCE downloads for [Cytometry](../notebooks/data-pipeline/cytometry.ipynb)
  and [Tomoradar](../notebooks/data-pipeline/tomoradar.ipynb) are unavailable.
  Both notebooks require local copies of the original files.
- [ICLR](../notebooks/data-pipeline/iclr.ipynb) makes anonymous requests, which
  OpenReview rejects. The [TF-IDF preparation notebook](../notebooks/articles/_tfidf-renorm-prep.ipynb)
  also needs the saved ICLR text, labels and palette.

For interactive plots, the core install includes Plotly and `anywidget`.
I use the VS Code notebook viewer with the project kernel. For
[JupyterLab](https://plotly.com/python/getting-started/#jupyterlab-support),
launch `uv run --locked --with jupyterlab jupyter lab` from the repository root.
Interactive Python callbacks require a live kernel.

## Local setup

Install the Quarto CLI from <https://quarto.org/docs/get-started/>.

Render the site and check the pages locally.

```bash
uv run --locked quarto render notebooks
uv run --locked python scripts/check_notebook_site.py notebooks/_site
```

Quarto has its own local preview server, which is useful while editing Quarto
configuration or article contents:

```bash
uv run --locked quarto preview notebooks
```

That server watches files and re-renders as needed. It does not run the
post-render PNG optimizer used by GitHub Pages.

For a preview that matches the GitHub Pages workflow more closely, run:

```bash
uv run --locked python scripts/preview_notebook_site.py
```

That script runs `quarto render notebooks`, optimizes rendered PNGs, and serves
`notebooks/_site/` with a local static HTTP server. It prints the preview URL,
using `http://127.0.0.1:4202/` by default or the next available port if that
port is already in use. Stop it with `Ctrl-C`.

To keep the static preview server running and rebuild when site inputs change:

```bash
uv run --locked python scripts/preview_notebook_site.py --watch
```

Watch mode rebuilds when you edit the Quarto configuration, index, HTML
include, theme files in `notebooks/styles/`, or notebooks in `notebooks/articles/`.
If a rebuild fails, the watcher waits for the next change. Save a watched file
again to retry. Refresh the browser after a successful rebuild.

To serve an already-rendered site without re-rendering:

```bash
uv run --locked python scripts/preview_notebook_site.py --no-render --no-optimize
```

Rendered output is written to `notebooks/_site/`, which is ignored by Git.

Using `uv run` is optional for the current stored-output render, but it makes
Quarto see the repository `.venv` first if a future notebook or `.qmd` render
does need Python/Jupyter execution.

Optimize rendered PNG images before publishing:

```bash
uv run --no-project scripts/optimize_site_images.py notebooks/_site --max-edge 3200
```

The optimizer skips PNGs smaller than 64 KiB. It recompresses larger PNGs,
downsampling those with an edge longer than `--max-edge`, and keeps the
new file only if it saves space. Notebook outputs stay unchanged. For tall
comparison grids, aim for five to seven datasets per figure. Keep the same
method order, color limits and panel sizes throughout. Check the last batch
and open one figure at full size on a narrow screen.

For example, to show all methods for 20 datasets from a saved experiment
in four groups, keep the experiment's dataset order.

```python
from itertools import batched
from drnb.plot import plot_grid

for batch in batched(exp.datasets, 5, strict=False):
    plot_grid(exp.select(datasets=batch), show=True)
```

Describe what a reader should compare in each plot. A single output can
use one `#| fig-alt:` line. For multiple figures in one cell, give the
descriptions in display order, as in [Recall](../notebooks/articles/recall.ipynb).

```python
#| fig-alt:
#|   - The two groups overlap in PCA and separate in the projection.
#|   - Both fits place the smallest group near the center.
```

Keep logs in a separate cell when possible. Quarto can count other outputs
when matching descriptions to images. For example, the stored loop in
[UMATO Evaluation](../notebooks/articles/umato-eval.ipynb) uses empty entries
for log output. After a rerun, check each description against the rendered
plot with the code folded, especially if the output order changed.

For a figure in Markdown, keep the PNG in `articles/figures/` so readers can
open the full-size image with the keyboard. Keep the visible caption and add
a description with `{fig-alt="..."}`, as in [SMMDS](../notebooks/articles/smmds.ipynb).

`scripts/check_notebook_site.py` checks all rendered articles for figures and
reports the page and figure number for a missing or blank description. The
check cannot tell whether a description matches the plot. The notebook tests
check PNGs in stored outputs and `articles/figures/` against the optimizer's
size limit.

For a historical figure without its original fits, preserve the plotted
observations. The Recall, PaCMAP, t-SNE and UMAP annealing grids were split
between complete rows of the stored images. Running the plotting cells again
requires the corresponding fits. New runs can give different layouts.

The GitHub Pages workflow runs this optimizer after Quarto renders the site and
before uploading the Pages artifact.

## Theme and navigation

Edit `notebooks/styles/drnb.scss` to change the typography, colors or layout.
The theme uses the bundled STIX Two Text font for prose and headings. Figures
and tables can use more space than the text. The sidebar can be resized on
desktop and collapses into the Articles menu below 1200 pixels. Articles
with just one contents link use that space for the article instead.

## Notebook controls

Quarto includes `notebooks/_open-image.html` after the body of each rendered
HTML page. That include adds small client-side behavior for stored notebook
outputs:

- Open a figure in a new tab at its published size. Screen readers announce
  the image number, the action and the plot description when available.
- Adjacent folded cells with the default "Code" label and no visible output
  share one disclosure. Each retains its own copy button. The "Code options"
  menu shows or hides all code independently of the logs.
- An opening cell that starts with imports is labeled "Imports" or "Setup"
  when it has its own default disclosure.
- Consecutive Rich logs and Python warnings share a disclosure. Each distinct
  warning stays visible once, with a count for repeats. Expand the disclosure
  to read the original messages in order. Errors and unrecognized stderr stay
  visible.

To identify a comparison while its code is folded, put a Quarto option such as
`#| code-summary: "Code · dof = 1.0, dens_scale = 0.5"` at the top of the cell.
The site emphasizes the parameters after `Code · ` and keeps each name and
value together on narrow screens. Update the label when the parameters change.

## Publishing an article

Move or copy the notebook into `notebooks/articles/`. Start with a heading
that distinguishes the article from the others, including any other parts
of the same series. Quarto can put a filename in the browser tab even when
the page heading is blank.

Prefix unpublished helper notebooks with `_`, as in `_tfidf-renorm-prep.ipynb`.
Quarto and the sidebar check skip them. They remain public in the repository.

Then add a sidebar entry to `notebooks/_quarto.yml`:

```yaml
website:
  sidebar:
    contents:
      - index.qmd
      - section: "Articles"
        contents:
          - text: my-article
            href: articles/my-article.ipynb
```

Use a short, descriptive sidebar label in `text`. Link to another article
with a relative link such as `[Hubness](hubness.ipynb)` so the link works
on GitHub and Quarto rewrites it to the HTML page. Link to unpublished
examples using their full GitHub URLs.

## Execution model

The site is configured with:

```yaml
execute:
  enabled: false
```

The site builds from saved outputs. A successful render says nothing about
whether the code still runs. For new or revised results, identify prerequisite
datasets and plugins, review any calls that clear saved experiments, then
restart the kernel and run the notebook in order. Check the tables and figures,
save the outputs, and preview the rendered article. For editorial changes,
leave the saved outputs intact.

The current HTML site does not require a global Jupyter installation, TinyTeX,
or Chrome Headless Shell. Those are only needed for other workflows:

- Jupyter execution: rendering `.qmd` Python chunks or running notebooks with
  `--execute`.
- TinyTeX/LaTeX: PDF output.
- Chrome Headless Shell: web screenshots, browser-backed PDF output, or other
  browser-dependent formats.

## GitHub Pages

The [Notebook site workflow](../.github/workflows/notebooks-site.yml) runs
when the article directory, index, Quarto configuration, HTML include, theme
files, site checker, image optimizer or workflow changes. Pull requests check
the sidebar, render the site, check the pages and optimize the PNGs. Only
pushes to `master` and manual runs upload the Pages artifact and deploy the site.

The page check looks for unique browser titles and nonempty headings. It
checks local files and links to sections in the index and articles without
making network requests. Preview links to confirm that they take readers
to the intended article or download.

Repository setup:

1. Go to repository Settings -> Pages.
2. Set Source to GitHub Actions.
3. Run the `Notebook site` workflow manually or merge a site change into `master`.
