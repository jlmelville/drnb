import os
from dataclasses import replace
from typing import Self

from drnb.plugins.registry import BaseRegistry, PluginSpec


class NNPluginSpec(PluginSpec):
    def for_automatic_search(self) -> Self | None:
        """Use an existing runner without provisioning an optional environment."""
        if self.runner:
            return self
        executable = "Scripts/python.exe" if os.name == "nt" else "bin/python"
        python = self.plugin_dir / ".venv" / executable
        if not python.is_file():
            return None
        return replace(self, runner=[str(python), "drnb-nn-plugin-run.py"])


class NNRegistry(BaseRegistry[NNPluginSpec]):
    def __init__(self) -> None:
        super().__init__("nn-plugins", "DRNB_NN_PLUGINS_ROOT", NNPluginSpec)


_registry: NNRegistry | None = None


def get_registry() -> NNRegistry:
    global _registry
    if _registry is None:
        _registry = NNRegistry()
    return _registry
