"""Exercise the installer against copies of the workspace manifests, without syncing."""

import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "test repo"
    (root / "scripts").mkdir(parents=True)
    shutil.copy(ROOT / "scripts/install.sh", root / "scripts")
    for group in ("plugin-sdks", "nn-plugin-sdks", "plugins", "nn-plugins"):
        for manifest in (ROOT / group).glob("*/pyproject.toml"):
            dest = root / manifest.relative_to(ROOT)
            dest.parent.mkdir(parents=True)
            shutil.copy(manifest, dest)

    uv = tmp_path / "fake uv"
    uv.write_text(
        "#!/bin/sh\n"
        'echo "$*" >> calls\n'
        'if [ "$1" = run ] && [ -f bad-search ]; then exit 1; fi\n'
        'test -z "$VIRTUAL_ENV$UV_PROJECT_ENVIRONMENT" && test ! -f fail\n'
    )
    uv.chmod(0o755)
    monkeypatch.setenv("UV", str(uv))
    # Use the fully locked Faiss install unless a test selects another platform.
    monkeypatch.setenv("OSTYPE", "darwin")
    monkeypatch.setenv("VIRTUAL_ENV", str(tmp_path / "activated"))
    monkeypatch.delenv("UV_PROJECT_ENVIRONMENT", raising=False)
    return root


def install(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [repo / "scripts/install.sh", *args],
        cwd=repo.parent,
        capture_output=True,
        text=True,
    )


def test_host_and_plugins_use_editable_sdks():
    # The CI job for each SDK finds dependent plugins by their local source name.
    sdks = {p.parent.name: p.parent for p in ROOT.glob("*plugin-sdks/*/pyproject.toml")}
    for manifest in [ROOT / "pyproject.toml", *ROOT.glob("*plugins/*/pyproject.toml")]:
        sources = tomllib.loads(manifest.read_text())["tool"]["uv"]["sources"]
        names = [name for name in sources if "-plugin-sdk-" in name]
        assert names, f"No local SDK for {manifest}"
        for name in names:
            source = sources[name]
            assert source.get("editable") is True, (manifest, name)
            assert (manifest.parent / source["path"]).resolve() == sdks[name]


def test_default_sync_is_locked_and_plugin_failures_are_optional(repo):
    (repo / "plugins/pacmap/fail").touch()
    result = install(repo)
    assert result.returncode == 0, result.stderr
    assert "plugins/pacmap" in result.stdout.partition("Summary:")[2]
    for project in (repo, repo / "plugins/pacmap", repo / "nn-plugins/hnsw"):
        assert (project / "calls").read_text() == "sync --locked\n"


@pytest.mark.parametrize("platform", ["darwin", "linux-gnu"])
@pytest.mark.parametrize("fresh", [False, True])
def test_faiss_sync_preserves_manual_builds(repo, monkeypatch, platform, fresh):
    monkeypatch.setenv("OSTYPE", platform)
    faiss = repo / "nn-plugins/faiss"
    other = repo / "nn-plugins/hnsw"
    for plugin in (faiss, other):
        (plugin / ".venv").mkdir()
        (plugin / ".venv/installed").touch()

    result = install(repo, *(["--fresh"] if fresh else []))
    assert result.returncode == 0, result.stderr
    manual = platform == "linux-gnu"
    expected = "sync --locked --inexact" if manual else "sync --locked"
    assert (faiss / "calls").read_text().splitlines() == [expected]
    assert (faiss / ".venv/installed").exists() == (manual or not fresh)
    assert (other / "calls").read_text() == "sync --locked\n"
    assert (other / ".venv/installed").exists() == (not fresh)


def test_core_failure_stops_before_plugins(repo):
    (repo / "fail").touch()
    result = install(repo, "--refresh-locks")
    assert result.returncode != 0
    assert (repo / "calls").read_text() == "lock\n"
    assert not list(repo.glob("*plugins/*/calls"))


def test_unknown_name_stops_before_any_changes(repo):
    (repo / ".venv").mkdir()
    result = install(repo, "--fresh", "-r", "pacmap", "-r", "missing")
    assert result.returncode != 0
    assert "missing" in result.stderr
    assert (repo / ".venv").is_dir()
    assert not list(repo.rglob("calls"))


def test_targeted_reinstall_refreshes_only_selected_plugins(repo):
    result = install(repo, "--refresh-locks", "-r", "ncvis", "--reinstall", "faiss")
    assert result.returncode == 0, result.stderr
    assert (repo / "calls").read_text() == "lock\nsync --locked\n"
    assert not (repo / "plugins/pacmap/calls").exists()
    for path, package, sdk in (
        ("plugins/ncvis", "drnb-plugin-ncvis", "drnb-plugin-sdk-310"),
        ("nn-plugins/faiss", "drnb-nn-plugin-faiss", "drnb-nn-plugin-sdk-312"),
    ):
        assert (repo / path / "calls").read_text() == (
            f"lock\nsync --locked --reinstall-package {package} --reinstall-package {sdk}\n"
        )


def test_reinstall_all_uses_each_projects_package_and_sdk(repo):
    result = install(repo, "--reinstall-all")
    assert result.returncode == 0, result.stderr
    for manifest in repo.glob("*plugins/*/pyproject.toml"):
        project = tomllib.loads(manifest.read_text())
        name = project["project"]["name"]
        sdk = next(key for key in project["tool"]["uv"]["sources"] if "-sdk-" in key)
        sync, *checks = (manifest.parent / "calls").read_text().splitlines()
        assert sync == (
            f"sync --locked --reinstall-package {name} --reinstall-package {sdk}"
        )
        if manifest.parent.name in {"annoy", "cne", "trimap"}:
            assert checks == [
                f"run --no-sync python {repo}/nn-plugins/annoy/check_annoy.py"
            ]
        else:
            assert not checks


def test_broken_annoy_search_is_retried_once_then_reported(repo):
    plugin = repo / "plugins/trimap"
    (plugin / "bad-search").touch()
    result = install(repo, "-r", "trimap")
    assert result.returncode == 0, result.stderr
    assert "plugins/trimap" in result.stdout.partition("Summary:")[2]
    _, check, retry, recheck = (plugin / "calls").read_text().splitlines()
    assert retry == "sync --locked --no-cache --reinstall-package annoy"
    assert recheck == check


def test_reinstall_sdk_reaches_host_and_plugin_consumers(repo):
    result = install(repo, "--reinstall-sdk")
    assert result.returncode == 0, result.stderr
    assert (repo / "calls").read_text() == (
        "sync --locked --reinstall-package drnb-plugin-sdk-313 "
        "--reinstall-package drnb-nn-plugin-sdk-313\n"
    )
    assert (repo / "plugins/pacmap/calls").read_text() == (
        "sync --locked --reinstall-package drnb-plugin-sdk-313\n"
    )
    assert (repo / "nn-plugins/faiss/calls").read_text() == (
        "sync --locked --reinstall-package drnb-nn-plugin-sdk-312\n"
    )


def test_caller_cannot_redirect_sync_to_one_shared_environment(repo, monkeypatch):
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(repo.parent / "shared"))
    result = install(repo)
    assert result.returncode == 0, result.stderr
    assert (repo / "calls").read_text() == "sync --locked\n"
