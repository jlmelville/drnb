from __future__ import annotations

import importlib.util
import tomllib
from pathlib import Path
from types import ModuleType

import pytest


def load_create_plugin_module() -> ModuleType:
    module_path = Path(__file__).resolve().parents[1] / "scripts" / "create_plugin.py"
    spec = importlib.util.spec_from_file_location("create_plugin", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_resolve_sdk_selects_python_313_sdk_from_version() -> None:
    create_plugin = load_create_plugin_module()

    sdk_name, requires_python, py_version = create_plugin.resolve_sdk(
        "3.13", None, was_python_explicit=True
    )

    assert sdk_name == "drnb-plugin-sdk-313"
    assert requires_python == ">=3.13,<3.14"
    assert py_version == "3.13"


def test_resolve_sdk_defaults_to_python_313_sdk() -> None:
    create_plugin = load_create_plugin_module()

    sdk_name, requires_python, py_version = create_plugin.resolve_sdk(
        create_plugin.DEFAULT_PYTHON_VERSION, None, was_python_explicit=False
    )

    assert sdk_name == "drnb-plugin-sdk-313"
    assert requires_python == ">=3.13,<3.14"
    assert py_version == "3.13"


def test_resolve_sdk_313_override_sets_python_default() -> None:
    create_plugin = load_create_plugin_module()

    sdk_name, requires_python, py_version = create_plugin.resolve_sdk(
        "3.12", "313", was_python_explicit=False
    )

    assert sdk_name == "drnb-plugin-sdk-313"
    assert requires_python == ">=3.13,<3.14"
    assert py_version == "3.13"


def test_resolve_sdk_312_override_sets_python_default() -> None:
    create_plugin = load_create_plugin_module()

    sdk_name, requires_python, py_version = create_plugin.resolve_sdk(
        create_plugin.DEFAULT_PYTHON_VERSION, "312", was_python_explicit=False
    )

    assert sdk_name == "drnb-plugin-sdk-312"
    assert requires_python == ">=3.12,<3.13"
    assert py_version == "3.12"


def test_resolve_sdk_310_uses_the_exact_interpreter_for_a_minor_request() -> None:
    create_plugin = load_create_plugin_module()

    sdk_name, requires_python, py_version = create_plugin.resolve_sdk(
        "3.10", None, was_python_explicit=True
    )

    assert sdk_name == "drnb-plugin-sdk-310"
    assert requires_python == "==3.10.14"
    assert py_version == "3.10.14"


@pytest.mark.parametrize(
    ("options", "sdk", "hint"),
    [
        (["--sdk", "310"], "310", "3.10.14"),
        (["--python-version", "3.12"], "312", "3.12"),
        (
            ["--python-version", "3.12.8", "--sdk", "drnb-plugin-sdk-312"],
            "312",
            "3.12.8",
        ),
    ],
)
def test_scaffold_matches_sdk_and_interpreter(
    tmp_path, monkeypatch, options, sdk, hint
):
    create_plugin = load_create_plugin_module()
    monkeypatch.setattr(create_plugin, "PLUGINS_DIR", tmp_path)
    assert create_plugin.main(["demo", *options]) == 0
    project = tmp_path / "demo"
    assert (project / ".python-version").read_text().strip() == hint
    metadata = tomllib.loads((project / "pyproject.toml").read_text())
    assert f"drnb-plugin-sdk-{sdk}" in metadata["tool"]["uv"]["sources"]
    sdk_file = create_plugin.SDK_ROOT / f"drnb-plugin-sdk-{sdk}" / "pyproject.toml"
    expected = tomllib.loads(sdk_file.read_text())["project"]["requires-python"]
    assert metadata["project"]["requires-python"] == expected


@pytest.mark.parametrize(
    "options",
    [
        ["--python-version", "3.11"],
        ["--python-version", "3.10.15"],
        ["--python-version", "3.12.1.2"],
        ["--python-version", "3.12", "--sdk", "313"],
    ],
)
def test_invalid_target_fails_before_writing(tmp_path, monkeypatch, options):
    create_plugin = load_create_plugin_module()
    monkeypatch.setattr(create_plugin, "PLUGINS_DIR", tmp_path)
    with pytest.raises(SystemExit) as error:
        create_plugin.main(["demo", *options])
    assert error.value.code == 2
    assert not list(tmp_path.iterdir())


def test_format_pyproject_uses_editable_sdk() -> None:
    create_plugin = load_create_plugin_module()

    pyproject = create_plugin.format_pyproject(
        folder="demo",
        description="demo plugin runner for drnb",
        requires_python=">=3.13,<3.14",
        sdk_name="drnb-plugin-sdk-313",
        deps=[],
    )

    config = tomllib.loads(pyproject)
    assert config["project"]["requires-python"] == ">=3.13,<3.14"
    assert "drnb-plugin-sdk-313>=0.1.0" in config["project"]["dependencies"]
    assert config["tool"]["uv"]["sources"]["drnb-plugin-sdk-313"] == {
        "path": "../../plugin-sdks/drnb-plugin-sdk-313",
        "editable": True,
    }
