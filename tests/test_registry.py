import pytest

from drnb.nnplugins.registry import NNRegistry
from drnb.plugins.registry import Registry


@pytest.mark.parametrize(
    ("registry_type", "env", "method", "other"),
    [
        (Registry, "DRNB_PLUGINS_ROOT", "cne", "tsne"),
        (Registry, "DRNB_PLUGINS_ROOT", "anchormap", "tsne"),
        (NNRegistry, "DRNB_NN_PLUGINS_ROOT", "faiss", "torchknn"),
    ],
)
def test_local_runner_keeps_checkout_folders_and_other_plugins(
    monkeypatch, tmp_path, registry_type, env, method, other
):
    monkeypatch.delenv(env, raising=False)
    checkout = registry_type()
    original = checkout.lookup(method)
    assert original is not None and checkout.lookup(other) is not None

    (tmp_path / "plugins.toml").write_text(
        f"[plugins.{method.upper()}]\nrunner = '\"local python\" run.py'\n"
    )
    monkeypatch.setenv(env, str(tmp_path))
    local = registry_type()
    override = local.lookup(method)
    assert override is not None
    assert override.plugin_dir == original.plugin_dir
    assert override.features_only == original.features_only
    assert override.runner == ["local python", "run.py"]
    assert local.lookup(other) == checkout.lookup(other)


def test_local_overrides_resolve_each_folder_at_its_source(monkeypatch, tmp_path):
    monkeypatch.delenv("DRNB_PLUGINS_ROOT", raising=False)
    checkout = Registry()
    ncvis = checkout.lookup("ncvis")
    pacmap = checkout.lookup("pacmap")
    assert ncvis is not None and ncvis.runner
    assert pacmap is not None

    (tmp_path / "custom").mkdir()
    (tmp_path / "plugins.toml").write_text(
        '[plugins.ncvis]\nfolder = "custom"\n[plugins.localmap]\nrunner = "local-map"\n'
    )
    monkeypatch.setenv("DRNB_PLUGINS_ROOT", str(tmp_path))
    local = Registry()
    moved = local.lookup("ncvis")
    alias = local.lookup("localmap")
    assert moved is not None and moved.plugin_dir == (tmp_path / "custom").resolve()
    assert moved.runner == ncvis.runner
    assert alias is not None and alias.plugin_dir == pacmap.plugin_dir
    assert alias.runner == ["local-map"]
    assert local.lookup("pacmap") == pacmap


def test_duplicate_names_in_one_file_are_still_an_error(monkeypatch, tmp_path):
    (tmp_path / "plugins.toml").write_text(
        '[plugins.cne]\nrunner = "first"\n[plugins.CNE]\nrunner = "second"\n'
    )
    monkeypatch.setenv("DRNB_PLUGINS_ROOT", str(tmp_path))
    with pytest.raises(ValueError, match="Duplicate.*CNE"):
        Registry()


def test_registry_requires_plugins_toml(monkeypatch, tmp_path) -> None:
    root = tmp_path / "plugins-root"
    root.mkdir()
    monkeypatch.setenv("DRNB_PLUGINS_ROOT", str(root))

    with pytest.raises(FileNotFoundError, match="plugins.toml"):
        Registry()


def test_registry_validates_plugin_dir(monkeypatch, tmp_path) -> None:
    root = tmp_path / "plugins-root"
    root.mkdir()
    cfg = root / "plugins.toml"
    cfg.write_text('[plugins]\nfoo = { folder = "foo" }\n', encoding="utf-8")
    monkeypatch.setenv("DRNB_PLUGINS_ROOT", str(root))

    with pytest.raises(FileNotFoundError, match="foo"):
        Registry()


def test_registry_loads_plugins_toml(monkeypatch, tmp_path) -> None:
    root = tmp_path / "plugins-root"
    plugin_dir = root / "bar"
    plugin_dir.mkdir(parents=True)
    cfg = root / "plugins.toml"
    cfg.write_text(
        '[plugins]\nbar = { folder = "bar", runner = "uv run drnb-plugin-run.py" }\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("DRNB_PLUGINS_ROOT", str(root))

    registry = Registry()
    spec = registry.lookup("bar")
    assert spec is not None
    assert spec.plugin_dir == plugin_dir.resolve()
    assert spec.runner == ["uv", "run", "drnb-plugin-run.py"]


def test_registry_validates_env_var_path_exists(monkeypatch, tmp_path) -> None:
    non_existent = tmp_path / "does-not-exist"
    monkeypatch.setenv("DRNB_PLUGINS_ROOT", str(non_existent))

    with pytest.raises(FileNotFoundError, match="does not exist"):
        Registry()


def test_registry_validates_env_var_path_is_directory(monkeypatch, tmp_path) -> None:
    not_a_dir = tmp_path / "not-a-dir"
    not_a_dir.write_text("not a directory", encoding="utf-8")
    monkeypatch.setenv("DRNB_PLUGINS_ROOT", str(not_a_dir))

    with pytest.raises(NotADirectoryError, match="is not a directory"):
        Registry()
