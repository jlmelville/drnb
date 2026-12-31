import os
import shlex
import tomllib
from dataclasses import dataclass
from pathlib import Path


def _validate_directory(path: Path, context: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{context} does not exist: {path}")
    if not path.is_dir():
        raise NotADirectoryError(f"{context} is not a directory: {path}")


@dataclass
class PluginSpec:
    method: str
    plugin_dir: Path
    runner: list[str] | None = None
    features_only: bool = False


class BaseRegistry[Spec: PluginSpec]:
    """Load checkout defaults, then apply local settings by method name."""

    def __init__(self, directory: str, env_var: str, spec_type: type[Spec]) -> None:
        checkout = Path(__file__).resolve().parents[3] / directory
        local = os.environ.get(env_var)
        self.root = Path(os.path.expandvars(local)).expanduser() if local else checkout
        _validate_directory(
            self.root, f"Plugin root from {env_var}" if local else "Plugin root"
        )

        self._by_method: dict[str, Spec] = {}
        if self.root != checkout and (checkout / "plugins.toml").is_file():
            self._load(checkout, spec_type)
        self._load(self.root, spec_type)

        # A local folder can replace a checkout folder that isn't installed.
        for spec in self._by_method.values():
            _validate_directory(spec.plugin_dir, f"Plugin folder for '{spec.method}'")

    def _load(self, root: Path, spec_type: type[Spec]) -> None:
        cfg = root / "plugins.toml"
        if not cfg.exists():
            raise FileNotFoundError(
                f"Plugin registry missing {cfg}; create plugins.toml to register plugins"
            )

        with cfg.open("rb") as f:
            data = tomllib.load(f)

        plugins_table = data.get("plugins") or {}
        if not plugins_table:
            raise ValueError(f"No plugins configured in {cfg}")

        seen = set()
        for method, entry in plugins_table.items():
            key = method.lower()
            if key in seen:
                raise ValueError(
                    f"Duplicate plugin registration for '{method}' in {cfg}"
                )
            seen.add(key)

            previous = self._by_method.get(key)
            folder = entry.get("folder", previous.plugin_dir if previous else method)
            runner = previous.runner if previous else None
            if "runner" in entry:
                runner = shlex.split(entry["runner"]) or None
            self._by_method[key] = spec_type(
                method,
                (root / folder).resolve(),
                runner,
                features_only=entry.get(
                    "features_only", previous.features_only if previous else False
                ),
            )

    def lookup(self, method: str) -> Spec | None:
        return self._by_method.get(method.lower())


class Registry(BaseRegistry[PluginSpec]):
    def __init__(self) -> None:
        super().__init__("plugins", "DRNB_PLUGINS_ROOT", PluginSpec)


_registry: Registry | None = None


def get_registry() -> Registry:
    global _registry
    if _registry is None:
        _registry = Registry()
    return _registry
