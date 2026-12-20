from __future__ import annotations

import json
import os
from collections.abc import Collection, Iterator, Mapping
from dataclasses import asdict, is_dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from drnb.experiment.common import (
    MANIFEST_JSON,
    RESULT_FORMAT_VERSION,
    RESULT_JSON,
    context_from_dict,
    context_to_dict,
    eval_from_dict,
    eval_to_dict,
    json_safe,
    safe_component,
)
from drnb.io import get_path


def experiment_dir(
    name: str,
    drnb_home: Path | str | None,
    *,
    create: bool = True,
    methods: Collection[str] | None = None,
    datasets: Collection[str] = (),
) -> Path:
    base = get_path(drnb_home, sub_dir="experiments", create_sub_dir=create)
    exp_dir = base / safe_component(name)
    if exp_dir.is_symlink():
        raise ValueError(f"Experiment directory cannot be a symlink: {exp_dir}")
    # Validate once per operation. Individual shard accesses can then skip
    # listing the same directories again.
    if methods is not None:
        _check_storage_names(exp_dir, methods, datasets)
    if create:
        exp_dir.mkdir(parents=True, exist_ok=True)
    return exp_dir


def _check_storage_names(
    exp_dir: Path, methods: Collection[str], datasets: Collection[str]
) -> None:
    """Check planned and existing names together before touching any shard."""
    # Use the experiments directory on this volume, not the OS default. A
    # case-sensitive store can legitimately contain both RP and rp.
    base = exp_dir.parent
    alternate = base.with_name(base.name.upper())
    if not alternate.exists() or not alternate.samefile(base):
        return

    def check(parent: Path, names: Collection[str]) -> None:
        stored = os.listdir(parent) if parent.is_dir() else []
        spellings = {item.casefold(): item for item in stored}
        for name in names:
            previous = spellings.setdefault(name.casefold(), name)
            if previous != name:
                raise ValueError(
                    f"{name!r} and {previous!r} would share storage in {parent}"
                )

    check(base, [exp_dir.name])
    if methods:
        results = exp_dir / "results"
        check(results, methods)
        for method in methods:
            check(results / safe_component(method), datasets)


def manifest_path(
    name: str, drnb_home: Path | str | None, *, create: bool = True
) -> Path:
    return experiment_dir(name, drnb_home, create=create) / MANIFEST_JSON


def experiment_storage_state(
    name: str, drnb_home: Path | str | None
) -> tuple[Path | None, Path | None]:
    """Return existing experiment dir and manifest if present without creating them."""
    try:
        exp_dir = experiment_dir(name, drnb_home, create=False)
    except (FileNotFoundError, ValueError):
        return None, None
    if not exp_dir.exists():
        return None, None
    manifest = exp_dir / MANIFEST_JSON
    return exp_dir, manifest if manifest.exists() else None


def shard_dir(
    exp_name: str,
    drnb_home: Path | str | None,
    method_name: str,
    dataset: str,
    run_record: dict | None,
    *,
    create: bool = True,
) -> Path:
    exp_dir = experiment_dir(exp_name, drnb_home, create=create)
    shard_rel = run_record.get("shard") if run_record else None
    expected = Path("results") / safe_component(method_name) / safe_component(dataset)
    if shard_rel and Path(shard_rel) != expected:
        raise ValueError(f"Unexpected shard path {shard_rel!r}, expected {expected}")
    path = exp_dir / expected
    if path.resolve() != exp_dir.resolve() / expected:
        raise ValueError(f"Shard path follows a symlink: {path}")
    return path


def _array_stat(path: Path) -> dict[str, int]:
    info = path.stat()
    return {"size": info.st_size, "mtime_ns": info.st_mtime_ns}


class LazyResult(Mapping[str, Any]):
    """Read a result one field at a time. Reporting needs only the JSON index."""

    def __init__(self, shard_dir: Path, *, drnb_home: Path | str | None = None):
        self.shard_dir = shard_dir
        self.drnb_home = Path(drnb_home) if drnb_home is not None else None
        self._values: dict[str, Any] = {}
        self._complete = False

    @cached_property
    def _entries(self) -> dict[str, dict]:
        meta_path = self.shard_dir / RESULT_JSON
        with meta_path.open(encoding="utf-8") as f:
            meta = json.load(f)
        version = meta.get("version")
        if version not in (None, RESULT_FORMAT_VERSION):
            raise ValueError(
                f"Unsupported result format version {version} in {meta_path}"
            )
        return meta.get("entries", {})

    def __getitem__(self, key: str) -> Any:
        if not self._complete and key not in self._values:
            self._values[key] = self._read_entry(self._entries[key])
        return self._values[key]

    @property
    def _index(self) -> dict:
        return self._values if self._complete else self._entries

    def __iter__(self) -> Iterator[str]:
        return iter(self._index)

    def __len__(self) -> int:
        return len(self._index)

    def __contains__(self, key: object) -> bool:
        return key in self._index

    def has_coords(self) -> bool:
        """Check availability without decompressing the array."""
        if self._complete or "coords" in self._values:
            return "coords" in self._values
        coords = self._entries.get("coords")
        if coords is None:
            return False
        return (
            coords.get("type") != "npz" or (self.shard_dir / coords["file"]).is_file()
        )

    def for_resume(self) -> LazyResult | dict | None:
        """Check stored arrays without retaining them just to skip a task."""
        try:
            entries = self._entries
        except FileNotFoundError:
            return None
        for entry in entries.values():
            if entry.get("type") != "npz":
                continue
            try:
                current = _array_stat(self.shard_dir / entry["file"])
            except FileNotFoundError:
                # A refit still has to match the input rows in the surviving index.
                return {"context": self.get("context")}
            if entry.get("stat") != current:
                # Check a changed or legacy archive with the normal reader. Keep
                # the hint in memory so a second resume needs only a stat.
                self._read_entry(entry)
                entry["stat"] = current
        return self

    def _read_entry(self, entry: dict) -> Any:
        match entry.get("type"):
            case "npz":
                with np.load(self.shard_dir / entry["file"]) as data:
                    return data[data.files[0]]
            case "context":
                ctx = context_from_dict(entry.get("value"))
                if ctx is None:
                    return None
                ctx.input_digest = entry.get("input_digest")
                # An implicit home belongs to the opened experiment. A moved
                # source can fall back to that home only with an input check.
                if self.drnb_home is not None and (
                    ctx.drnb_home is None
                    or ctx.drnb_home == Path(".")
                    or (
                        ctx.input_digest is not None
                        and ctx.drnb_home != self.drnb_home
                        and not ctx.drnb_home.exists()
                    )
                ):
                    ctx.drnb_home = self.drnb_home
                return ctx
            case "eval_result":
                return eval_from_dict(entry["value"])
            case "eval_results":
                return [eval_from_dict(v) for v in entry.get("value", [])]
            case _:
                return entry.get("value")

    def materialize(self) -> dict:
        """Return the complete, mutable result, keeping any already loaded fields."""
        if not self._complete:
            self._values = dict(self)
            self._complete = True
        return self._values


def has_coordinates(result: dict | LazyResult) -> bool:
    """Check a fresh or saved panel without reading coordinate values."""
    if isinstance(result, LazyResult):
        try:
            return result.has_coords()
        except FileNotFoundError:
            return False
    return "coords" in result


def write_result_shard(
    exp_name: str,
    drnb_home: Path | str | None,
    method_name: str,
    dataset: str,
    embed_result: dict,
    run_record: dict | None,
) -> Path:
    shard_dir_path = shard_dir(
        exp_name, drnb_home, method_name, dataset, run_record, create=True
    )
    shard_dir_path.mkdir(parents=True, exist_ok=True)

    entries: dict[str, dict] = {}
    for key, value in embed_result.items():
        if key == "context":
            entries[key] = {"type": "context", "value": context_to_dict(value)}
            # Keep optional metadata outside the constructor args for old readers.
            if getattr(value, "input_digest", None) is not None:
                entries[key]["input_digest"] = value.input_digest
            continue
        if isinstance(value, np.ndarray):
            filename = f"{key}.npz"
            path = shard_dir_path / filename
            np.savez_compressed(path, data=value)
            entries[key] = {"type": "npz", "file": filename, "stat": _array_stat(path)}
            continue
        if is_dataclass(value):
            value = asdict(value)
        if hasattr(value, "eval_type") and hasattr(value, "label"):
            entries[key] = {"type": "eval_result", "value": eval_to_dict(value)}
            continue
        if (
            isinstance(value, list)
            and value
            and all(hasattr(v, "eval_type") for v in value)
        ):
            entries[key] = {
                "type": "eval_results",
                "value": [eval_to_dict(v) for v in value],
            }
            continue
        entries[key] = {"type": "json", "value": json_safe(value)}

    meta = {"version": RESULT_FORMAT_VERSION, "entries": entries}
    with open(shard_dir_path / RESULT_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    exp_dir = experiment_dir(exp_name, drnb_home, create=True)
    return shard_dir_path.relative_to(exp_dir)


def load_result_shard(shard_dir_path: Path) -> dict:
    return LazyResult(shard_dir_path).materialize()
