"""Check maintenance coverage without installing the plugin environments."""

import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PLUGINS = {p.parent.relative_to(ROOT) for p in ROOT.glob("*plugins/*/pyproject.toml")}
SDKS = {p.parent.relative_to(ROOT) for p in ROOT.glob("*plugin-sdks/*/pyproject.toml")}
FROZEN_PLUGINS = {
    Path("plugins/umap0.5.12"): "umap_legacy",
    Path("nn-plugins/pynndescent0.7.0"): "pynndescent_legacy",
}


def test_registered_plugins_have_workspaces_and_locks():
    registered = set()
    for directory in ("plugins", "nn-plugins"):
        registry = ROOT / directory / "plugins.toml"
        plugins = tomllib.loads(registry.read_text())["plugins"]
        # Multiple methods can share a workspace, e.g. PaCMAP and LocalMAP.
        registered.update(Path(directory) / spec["folder"] for spec in plugins.values())
    assert registered == PLUGINS
    for workspace in PLUGINS | SDKS:
        assert (ROOT / workspace / "uv.lock").is_file(), workspace


def test_ci_covers_sdks_and_plugin_integrations():
    jobs = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())["jobs"]
    sdks = jobs["sdk-workspaces"]["strategy"]["matrix"]["include"]
    # Each SDK job checks the locks of the plugins using that editable SDK.
    assert {Path(job["workspace"]) for job in sdks} == SDKS
    for job in sdks:
        neighbor = Path(job["workspace"]).parent == Path("nn-plugin-sdks")
        assert job["kind"] == ("nearest-neighbor" if neighbor else "embedder")

    # These workspaces have manual build or hardware requirements, or a
    # heavier smoke test. See the CI scope in docs/maintenance.md.
    manual = {
        Path("nn-plugins/faiss"),
        Path("nn-plugins/torchknn"),
        Path("plugins/cne"),
        Path("plugins/ncvis"),
        Path("plugins/pymde"),
        Path("plugins/topometry"),
    }
    plugins = jobs["plugin-workspaces"]["strategy"]["matrix"]["include"]
    assert {Path(job["workspace"]) for job in plugins} == PLUGINS - manual
    for job in plugins:
        workspace = Path(job["workspace"])
        # CI uses the name to select the test and the workspace to install it.
        assert job["name"] == FROZEN_PLUGINS.get(workspace, workspace.name)
        test = ROOT / "integration" / f"test_{job['name']}.py"
        assert test.is_file(), (job["workspace"], test)


def test_dependabot_covers_active_workspaces():
    config = yaml.safe_load((ROOT / ".github/dependabot.yml").read_text())
    patterns = [
        pattern
        for update in config["updates"]
        if update["package-ecosystem"] == "uv"
        for pattern in update["directories"]
    ]
    workspaces = PLUGINS | SDKS | {Path(".")}
    uncovered = {
        path
        for path in workspaces
        if not any((Path("/") / path).full_match(pattern) for pattern in patterns)
    }
    # Updating historical environments would break the comparisons.
    assert uncovered == set(FROZEN_PLUGINS)
