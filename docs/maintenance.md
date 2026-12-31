# drnb Maintenance

This document records the repository maintenance contract: workspace layout, Python policy,
lockfile usage, dependency upgrade order, and CI scope.

## Workspace Matrix

Core and SDK workspaces:

| Workspace | Python requirement | Lockfile | SDK dependency | Install and CI intent |
| --- | --- | --- | --- | --- |
| `.` | `>=3.13,<3.14` | `uv.lock` | `drnb-plugin-sdk-313`, `drnb-nn-plugin-sdk-313` | Strict install and full root checks on Python 3.13. |
| `plugin-sdks/drnb-plugin-sdk-312` | `>=3.12,<3.13` | `plugin-sdks/drnb-plugin-sdk-312/uv.lock` | None | SDK for plugin workspaces not yet migrated to Python 3.13. |
| `plugin-sdks/drnb-plugin-sdk-313` | `>=3.13,<3.14` | `plugin-sdks/drnb-plugin-sdk-313/uv.lock` | None | Default SDK for new core-hosted Python 3.13 plugin work. |
| `plugin-sdks/drnb-plugin-sdk-310` | `==3.10.14` | `plugin-sdks/drnb-plugin-sdk-310/uv.lock` | None | Legacy SDK for `ncvis`; lock check and targeted tests. |
| `nn-plugin-sdks/drnb-nn-plugin-sdk-312` | `>=3.12,<3.13` | `nn-plugin-sdks/drnb-nn-plugin-sdk-312/uv.lock` | None | SDK for NN plugin workspaces not yet migrated to Python 3.13. |
| `nn-plugin-sdks/drnb-nn-plugin-sdk-313` | `>=3.13,<3.14` | `nn-plugin-sdks/drnb-nn-plugin-sdk-313/uv.lock` | None | Default SDK for new core-hosted Python 3.13 NN plugin work. |

Embedder plugin workspaces:

| Workspace | Python requirement | SDK dependency | Lockfile | CI intent |
| --- | --- | --- | --- | --- |
| [`plugins/anchormap`](../plugins/anchormap/README.md) | `>=3.13,<3.14` | `drnb-plugin-sdk-313` | `plugins/anchormap/uv.lock` | Lock check and CPU host integration on Python 3.13. |
| [`plugins/meridian`](../plugins/meridian/README.md) | `>=3.13,<3.14` | `drnb-plugin-sdk-313` | `plugins/meridian/uv.lock` | Lock check and CPU host integration on Python 3.13. |
| `plugins/pacmap` | `>=3.13,<3.14` | `drnb-plugin-sdk-313` | `plugins/pacmap/uv.lock` | Lock check and host-launched smoke on Python 3.13. |
| `plugins/cne` | `>=3.12` | `drnb-plugin-sdk-312` | `plugins/cne/uv.lock` | Lock check; GPU and PyKeOps behavior is manual. |
| `plugins/ncvis` | `==3.10.14` | `drnb-plugin-sdk-310` | `plugins/ncvis/uv.lock` | Lock check. Build manually on Python 3.10 with NumPy <2. |
| `plugins/pymde` | `>=3.13,<3.14` | `drnb-plugin-sdk-313` | `plugins/pymde/uv.lock` | Lock check; Torch/GPU behavior is manual. |
| `plugins/topometry` | `>=3.13,<3.14` | `drnb-plugin-sdk-313` | `plugins/topometry/uv.lock` | Lock check and manual host-launched smoke; heavier than selected CI plugin checks. |
| `plugins/trimap` | `>=3.13,<3.14` | `drnb-plugin-sdk-313` | `plugins/trimap/uv.lock` | Lock check and host-launched smoke on Python 3.13. |
| `plugins/tsne` | `>=3.13,<3.14` | `drnb-plugin-sdk-313` | `plugins/tsne/uv.lock` | Lock check and host integration on Python 3.13. |
| `plugins/umap0.5.12` | `>=3.13,<3.14` | `drnb-plugin-sdk-313` | `plugins/umap0.5.12/uv.lock` | Frozen comparison environment. Lock check and host integration on Python 3.13. |
| `plugins/umato` | `>=3.13,<3.14` | `drnb-plugin-sdk-313` | `plugins/umato/uv.lock` | Lock check and host integration on Python 3.13. |

Nearest-neighbor plugin workspaces:

| Workspace | Python requirement | SDK dependency | Lockfile | CI intent |
| --- | --- | --- | --- | --- |
| `nn-plugins/annoy` | `>=3.13,<3.14` | `drnb-nn-plugin-sdk-313` | `nn-plugins/annoy/uv.lock` | Lock check and host-launched smoke on Python 3.13. |
| `nn-plugins/faiss` | `>=3.12` | `drnb-nn-plugin-sdk-312` | `nn-plugins/faiss/uv.lock` | Lock check. Locked CPU Faiss on macOS. Manual Faiss build elsewhere. |
| `nn-plugins/hnsw` | `>=3.13,<3.14` | `drnb-nn-plugin-sdk-313` | `nn-plugins/hnsw/uv.lock` | Lock check and host-launched smoke on Python 3.13. |
| `nn-plugins/pynndescent0.7.0` | `>=3.13,<3.14` | `drnb-nn-plugin-sdk-313` | `nn-plugins/pynndescent0.7.0/uv.lock` | Frozen [graph comparison](nn-plugin-protocol.md#comparing-pynndescent-versions). Lock check and host integration on Python 3.13. |
| `nn-plugins/torchknn` | `>=3.12` | `drnb-nn-plugin-sdk-312` | `nn-plugins/torchknn/uv.lock` | Lock check; GPU and PyTorch build behavior is manual. |

## Python Policy

The root package targets Python 3.13. The 3.13 SDKs intentionally require NumPy 2.1+ so CPython
3.13 syncs use wheels instead of attempting a NumPy 2.0 source build. Plugins should migrate to
Python 3.13 selectively after the core package validates. Do not move `plugins/ncvis` or
`plugin-sdks/drnb-plugin-sdk-310` away from Python 3.10 during routine cleanup.

Each workspace's `pyproject.toml` defines Python compatibility. Both uv and pyenv read
`.python-version` when selecting an interpreter. Prefer minor versions such as `3.12` or
`3.13` for a range. Keep `plugins/ncvis` and `plugin-sdks/drnb-plugin-sdk-310` at
`3.10.14` because both require that exact patch. The plugin scaffolder selects the SDK
from `--python-version` and expands `3.10` to `3.10.14`. An explicit `--sdk` supplies
the default interpreter when no version is specified.

Keep the root `.python-version` as the default developer interpreter. Add local overrides
only where needed. When the repository's default
Python minor changes, update any local agent instructions, README setup guidance, this policy, SDK names, and
scaffolder defaults in the same milestone so agents and maintainers do not silently steer the repo
back to an older minor.

## Installation Policy

The core install path is:

```bash
uv sync --locked
```

The full install path is:

```bash
./scripts/install.sh
```

`scripts/install.sh` syncs each selected workspace. Its contract is:

- SDK and root package installs are strict and should fail loudly.
- Syncs use `uv sync --locked` by default.
- `--refresh-locks` runs `uv lock` in each selected workspace before syncing from the refreshed
  lockfile.
- The installer and both plugin launchers ignore the host's `VIRTUAL_ENV` and
  `UV_PROJECT_ENVIRONMENT` so each workspace uses its own `.venv`.
- Embedder and NN plugin installs are best effort and are summarized at the end of the run.
- `--reinstall <name>` reinstalls a plugin and its SDK in the plugin environment. Use the
  directory name under `plugins/` or `nn-plugins/`. Repeat the flag to select more plugins.
  Unknown names stop the script before any workspace changes.
- `--reinstall-all` reinstalls every plugin and its SDK.
- `--reinstall-sdk` reinstalls the SDKs in the SDK workspaces, core and selected plugins.
  SDK workspaces and core always sync, even when selecting a single plugin.
- `--fresh` removes each selected workspace's `.venv` before syncing, with one exception.
  Outside macOS, the installer preserves `nn-plugins/faiss/.venv` and adds `--inexact`
  to that plugin's sync to keep manual builds such as GPU Faiss on WSL.

### Comparing UMAP versions

Run `uv sync --locked --project plugins/umap0.5.12` to install the frozen
estimator. Keep its lock when upgrading core UMAP. The two methods share
drnb's input selection, including the metric, neighbor graph and any supplied
initial coordinates. Both default to spectral initialization and classic SGD.
For recursive initialization and Adam, set `compatibility_layout=False` on
core `umap`. The custom gradient methods require classic SGD.

```python
from drnb.experiment import Experiment

exp = Experiment(name="umap-versions", datasets=["s1k"])
for method in ("umap", "umap0.5.12"):
    exp.add_method(method, params={"random_state": 42})
exp.add_method(
    "umap", name="modern", params={"random_state": 42, "compatibility_layout": False}
)
exp.run()
print(exp.versions())
```

To supply the same start, use one `precomputed_init` array for all methods
or prepend the same seeded PCA step to each method. The plugin returns
coordinates only. Use core `umap` for density radii or graph output.

### Editing plugin SDKs

The host and plugins import their SDKs from this checkout. Each project declares the SDK for
its Python version as an editable path in `[tool.uv.sources]`. The plugin scaffolder
(`scripts/create_plugin.py`) sets `editable = true` for new plugins too.

To switch existing environments to editable installs, run `uv sync --locked` once in the root
and in each plugin directory you use. This includes plugins that launch Python directly.
For a direct sync of [Faiss](../nn-plugins/faiss/README.md#installation) outside macOS,
use `uv sync --locked --inexact` in `nn-plugins/faiss` to keep the manual installation.

After that, a fresh Python process picks up edits to its SDK's Python files without a sync,
version bump or reinstall. Restart running notebook kernels to pick up edits. Each SDK version
has its own source tree, so a change to the 3.13 SDK only affects projects using that tree.
For dependency changes, refresh the affected locks and sync those environments. Use
`--reinstall-sdk` to repair an installation if needed.

## Lockfile Policy

Checked-in `uv.lock` files are the source of truth for normal installs. Use these commands for
routine validation:

```bash
uv lock --check
uv sync --locked
```

Run the same commands inside each SDK or plugin workspace when that workspace is part of the
change.

Use mutating lockfile commands only as maintenance operations:

```bash
uv lock
uv lock --upgrade
./scripts/install.sh --refresh-locks
```

Dependabot applies the [routine update policy](#dependabot-policy). Manual uv
commands resolve against the available releases without an age cutoff.

Keep lock refreshes scoped to one workspace or one dependency bucket. Do not combine Python
migration, NumPy migration, Torch migration, and plugin package upgrades in a single blind lockfile
change.

## Dependency Upgrade Buckets

Process dependency changes in this order:

1. Developer tooling and low-risk maintenance packages, such as `pytest` and `ruff`.
2. Core non-GPU runtime packages, such as `glasbey`, `pynndescent`, `umap-learn`, `plotly`, and
   `rich`.
3. Numeric and data stack packages, such as NumPy, numba, llvmlite, SciPy, pandas, pyarrow, and
   scikit-learn.
4. Algorithm plugin packages, such as `pacmap`, `pymde`, and `topometry`.
5. Torch packages, handled separately because CPU, CUDA, MPS, and old-GPU support can diverge.
6. Deferred or rejected upgrades, especially changes that rewrite `ncvis` or the Python 3.10 SDK.

After each bucket, run the narrowest checks that prove the affected behavior, then broaden to the
root checks when the bucket touches shared runtime behavior.

## Dependabot Policy

[Dependabot](../.github/dependabot.yml) checks uv projects and GitHub Actions
daily. Routine updates have a seven-day cooldown. Security alerts and security
updates are enabled in the repository settings and bypass this cooldown.
Review each PR before merging.

- Check whether the PR changes Python policy, SDK isolation, or legacy plugin constraints.
- Split broad lockfile updates into the dependency buckets above.
- Keep `ncvis` on Python 3.10 and NumPy <2 until a focused build/run spike proves the migration.
- Treat Torch upgrades as a separate decision with explicit CPU, CUDA, MPS, and old-GPU notes.

CNE, PyMDE and TorchKNN use the CUDA 12.6 wheels on Linux x86-64, including WSL.
Torch 2.14 is the [last series with prebuilt Pascal support](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432).
Keep TorchVision on the same CUDA index where needed. Test the GTX 1080 with
an actual GPU computation in each runner. CNE's [PyKeOps compiler](../plugins/cne/README.md#select-a-cuda-toolkit-for-cne-on-linux-or-wsl)
is selected separately. The Apple Silicon wheels require macOS 14 or later.

Routine Python updates stay within the declared requirements and change only
lockfiles. Dependabot groups compatible updates of the same package across
projects. When adding a plugin, check that its workspace appears in the lock check
for its SDK and in [Dependabot's directories](../.github/dependabot.yml). List new
embedder and neighbor plugins explicitly. Document exceptions in the configuration.
The frozen `umap0.5.12` and `pynndescent0.7.0` comparisons stay out of routine updates.

Check open security alerts even if no PR appears. A transitive fix may require a
parent update. Use `uv tree --locked --invert --package NAME` to find the parent.
Run `uv tree --locked --outdated --depth 1` in a workspace to cross-check direct
dependencies.

In the affected workspace, compare a proposed update with the installed version.
These commands preview a pandas update and print the version in the root environment.

```bash
uv lock --dry-run --upgrade-package pandas
uv run --locked python -c "import pandas; print(pandas.__version__)"
```

Compare the PR title with the version in the changed lock and the CI install log.
A lock format change alone can pass every test on the old package. If the proposed
version is missing, try the exact version with
`uv lock --dry-run --upgrade-package 'package==version'` and review any other
dependencies it would move. Review workflow pins separately.

### Tool updates

- Ruff, ty and pytest use the root dev group. Check plugin and SDK test tools in
  their own workspaces.
- Keep the same explicit uv version in each `astral-sh/setup-uv` step in both
  workflows. Check this input manually alongside the pinned action. Check both
  CI and the site build when changing it.
- ShellCheck comes from the Ubuntu runner. Check local actionlint and zizmor
  versions when auditing workflows. The standalone Pillow pin for site previews and
  publication lives in `scripts/optimize_site_images.py`.

## Linting and type checking

To check the core from the repository root, use a temporary data home for the tests.

```bash
uv lock --check
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked ty check --error-on-warning src scripts tests integration
DRNB_HOME="$(mktemp -d)" uv run --locked pytest
```

Ruff checks imports, Python upgrades, bugbear and NumPy rules alongside the default
error checks. For pandas, prefer explicit assignments over `inplace=True` and use
`.to_numpy()` or `.array` in place of `.values`. The root targets Python 3.13.
Older workspaces have their own Ruff targets, and the SDK copies keep their
existing typing imports. When changing a plugin's Python floor, check the
per-file targets in the root `pyproject.toml`.

The root `[tool.pytest]` settings also apply when running pytest inside an
SDK or plugin workspace. Strict mode catches unknown options and markers,
duplicate parameter IDs and unexpected passes of tests marked `xfail`.
Keep exception checks specific enough to distinguish the intended failure.
Ruff flags broad exception assertions, ambiguous warning checks and unused
`noqa` comments.

The root ty check covers the package, scripts and both test directories.
The t-SNE job also checks the runner in its own environment. The root
`uv run` supplies ty, so use `--python` to resolve the plugin's dependencies.
Run these checks from the repository root.

```bash
uv run --locked ty check --error-on-warning src scripts tests integration
uv sync --locked --project plugins/tsne
uv run --locked ty check --python plugins/tsne/.venv --error-on-warning plugins/tsne
```

### Checking new methods and scores

Mark host implementations of `embed_impl`, `evaluate` and optional hooks such as
`requires` with `@typing.override`. Otherwise a misspelled hook can leave the evaluator
using the default empty requirements. Run ty to check the method name and signature.

Use `drnb.types.PipelineResult` for a coordinate fit returned by a pipeline or
`Experiment.result()`. It is a dictionary with required `coords`. Check for `evaluations`
when scores are optional. A single method reports a version dictionary and a chain reports
a list in execution order. Keep raw embedder outputs flexible. A reader that only needs
coordinates can accept `EmbeddingInput` and use `get_coords()` on arrays, tuples and lazy
experiment views.

The root tests execute the Python help examples for embedding, saving and plotting using
Iris in a temporary data home. Run `uv run --locked pytest tests/test_help_examples.py`
to check an edit. Each example starts in an empty namespace. Include the imports and
show stable outputs such as shapes and score names.

## Checking notebooks

CI runs `ruff check .` and `ruff format --check .` across modules and notebooks.
Give Ruff one path to check just that notebook, including imports shared across
cells. Use `ruff format` to wrap expressions. Split long strings or expressions
manually when the result is still hard to read. For import sorting alone, use
`uv run --locked ruff check --select I --fix` followed by the notebook path.

```bash
uv run --locked ruff check notebooks/data-pipeline/iris.ipynb
uv run --locked ruff format --check notebooks/data-pipeline/iris.ipynb
```

For staged and unstaged edits to tracked notebooks, run
`uv run --locked python scripts/check_notebooks.py`. Pass `--format` to apply
formatting before linting. For a new notebook, give Ruff its path directly or
stage the file first.

To check only the notebooks changed on a branch, pass the common ancestor as
the revision. Ruff checks each selected notebook in full.

```bash
uv run --locked python scripts/check_notebooks.py "$(git merge-base HEAD master)"
```

These checks do not execute cells or refresh saved results. Review the diff before
committing, especially around magics, final expressions and historical output.
Review lint suggestions individually before changing imports or seeded code.

## CI Scope

The checked-in GitHub Actions workflow is `.github/workflows/ci.yml`. It covers what the repo can
currently guarantee on hosted Ubuntu runners:

- Root Python 3.13.14 checks: `uv sync --locked`, `uv lock --check`,
  `uv run --locked ruff check .`, `uv run --locked ruff format --check .`, the root type check above, and
  `uv run --locked pytest` with `DRNB_HOME` set to a temporary runner directory.
  The [introductory walkthrough](experiment-checkpointing.md#test-the-introductory-notebooks)
  runs separately in fresh Jupyter kernels.
- SDK checks for `plugin-sdks/drnb-plugin-sdk-310`,
  `plugin-sdks/drnb-plugin-sdk-312`, `plugin-sdks/drnb-plugin-sdk-313`,
  `nn-plugin-sdks/drnb-nn-plugin-sdk-312`, and
  `nn-plugin-sdks/drnb-nn-plugin-sdk-313`.
- Selected lightweight plugin checks for `plugins/anchormap`, `plugins/meridian`,
  `plugins/pacmap`, `plugins/trimap`, `plugins/tsne`, `plugins/umap0.5.12`,
  `plugins/umato`, `nn-plugins/annoy`, `nn-plugins/hnsw`, and `nn-plugins/pynndescent0.7.0`.
- Each SDK job runs `uv lock --check` on the SDK and every plugin that names it in
  `[tool.uv.sources]`. These checks use the SDK's Python version and install no plugin
  dependencies. The selected integration jobs run `uv sync --locked` and exercise each
  plugin through the host on small synthetic arrays. Annoy also checks distinct
  neighbor counts and PaCMAP runs its focused pytest suite.
- The root job runs Bash syntax checks and ShellCheck on the installer. Pytest exercises the
  installer with a stand-in for uv and copies of the plugin manifests.

The Python 3.13 host sends a three-point search to a NumPy handler in each neighbor
SDK environment and checks all returned indices and distances, including self.
To run this check with the Python 3.12 SDK from the repository root, use

```bash
sdk=nn-plugin-sdks/drnb-nn-plugin-sdk-312
uv sync --project "$sdk" --locked --extra dev --python 3.12.8
DRNB_TEST_NN_SDK_PYTHON="$PWD/$sdk/.venv/bin/python" \
  uv run --locked pytest tests/test_nnplugins_external.py::test_neighbor_sdk_round_trip
```

To run the plugin integrations locally from the repository root, use
`UV_LOCKED=1 uv run --locked pytest integration`. This can install the plugins listed above
in their own environments. The default root suite does not run these tests.

To include a separate PyMDE check, run
`UV_LOCKED=1 uv run --locked pytest integration/manual_pymde.py`. This can
install Torch in the plugin environment, so it runs only by explicit request.

The following plugins get lock checks only. Run their integrations manually.

- `nn-plugins/faiss`, because its Linux build is installed manually.
- Torch-backed paths, including `plugins/pymde`, `plugins/cne`, and `nn-plugins/torchknn`, because
  CPU, CUDA, MPS, and old-GPU support need a separate policy.
- `plugins/ncvis`, because it remains a legacy Python 3.10 / NumPy <2 native build.
- `plugins/topometry`, because its host-launched smoke is heavier and remains a manual check.

Validate workflow changes locally before merging:

```bash
actionlint .github/workflows/*.yml
uvx zizmor .github/workflows
```

Third-party GitHub Actions are pinned by immutable commit SHA with the source tag in a comment.
When updating those pins, use `git ls-remote --tags` to resolve the intended tag to a commit SHA,
then rerun the workflow validation commands above.
