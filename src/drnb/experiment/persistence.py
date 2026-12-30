from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import asdict, is_dataclass
from functools import cache, cached_property, partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np

from drnb.eval.base import EvalResults
from drnb.experiment.common import (
    EXPERIMENT_FORMAT_VERSION,
    MANIFEST_JSON,
    RESULT_FORMAT_VERSION,
    RESULT_JSON,
    context_from_dict,
    context_to_dict,
    eval_from_dict,
    eval_to_dict,
    json_safe,
    matches_prepared_input,
    safe_component,
)
from drnb.io import get_path
from drnb.log import log

# A replacement uses the other tree until the manifest points to it.
_SHARD_ROOTS = ("results", "results-2")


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
    if not methods:
        return
    for root in _SHARD_ROOTS:
        results = exp_dir / root
        check(results, methods)
        for method in methods:
            check(results / safe_component(method), datasets)


def manifest_path(
    name: str, drnb_home: Path | str | None, *, create: bool = True
) -> Path:
    return experiment_dir(name, drnb_home, create=create, methods=()) / MANIFEST_JSON


def list_experiments(*, drnb_home: Path | str | None = None) -> list[str]:
    """List saved experiment names in sorted order without opening any files."""
    try:
        base = get_path(drnb_home, sub_dir="experiments")
    except FileNotFoundError:
        return []
    return sorted(
        path.name
        for path in base.iterdir()
        if not path.is_symlink() and (path / MANIFEST_JSON).is_file()
    )


def read_manifest(name: str, drnb_home: Path | str | None) -> tuple[Path, dict]:
    """Read the experiment definition and run records without visiting results."""
    path = manifest_path(name, drnb_home, create=False).absolute()
    try:
        with path.open(encoding="utf-8") as f:
            manifest = json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"No manifest found for experiment '{name}'") from None
    version = manifest.get("format_version")
    if version != EXPERIMENT_FORMAT_VERSION:
        raise ValueError(f"Unsupported experiment format version {version}")
    manifest["evaluations"] = [
        tuple(ev) if isinstance(ev, list) else ev
        for ev in manifest.get("evaluations", [])
    ]
    return path.parent, manifest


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
    return _shard_path(exp_dir, method_name, dataset, run_record)


def _shard_path(
    exp_dir: Path,
    method_name: str,
    dataset: str,
    run_record: dict | None,
    *,
    alternate: bool = False,
) -> Path:
    shard_rel = run_record.get("shard") if run_record else None
    task = Path(safe_component(method_name)) / safe_component(dataset)
    first, second = (Path(root) / task for root in _SHARD_ROOTS)
    relative = Path(shard_rel) if shard_rel else first
    if relative not in (first, second):
        raise ValueError(f"Unexpected shard path {shard_rel!r} for {task}")
    if alternate:
        relative = second if relative == first else first
    path = exp_dir / relative
    if path.resolve() != exp_dir.resolve() / relative:
        raise ValueError(f"Shard path follows a symlink: {path}")
    return path


class SavedState:
    """Remember the last manifest seen by one notebook object and its lazy views.

    A published manifest is replaced atomically. An unchanged task keeps its
    record object when other tasks are updated through this experiment.
    """

    def __init__(self):
        self._path: Path | None = None
        self._stamp: tuple[int, ...] | None = None
        self._records: dict = {}

    def _file_stamp(self) -> tuple[int, ...] | None:
        if self._path is None:
            return None
        try:
            stat = self._path.stat()
        except FileNotFoundError:
            return None
        return stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size

    def remember(self, directory: Path, records: dict) -> None:
        self._path = directory / MANIFEST_JSON
        self._stamp = self._file_stamp()
        self._records = records

    def check(self) -> None:
        if self._path is not None and self._file_stamp() != self._stamp:
            raise ValueError(
                f"Saved experiment {self._path.parent.name!r} changed. "
                "Reopen it with read_experiment() before continuing."
            )

    def check_task(self, method: str, dataset: str, record: dict) -> None:
        self.check()
        if self._records.get(method, {}).get(dataset) is not record:
            raise ValueError(
                f"Stale selection for {method!r} on {dataset!r}. "
                "Select the results again after a refit."
            )


class Checkpoint:
    """Write each changed task once, keeping the published files until commit."""

    def __init__(self, directory: Path):
        self.directory = directory.absolute()
        self._replaced: list[Path] = []

    @cached_property
    def _published(self) -> dict:
        # A fresh experiment or an overwrite merge can have different run
        # records from the destination. Only its saved manifest owns the files.
        try:
            data = (self.directory / MANIFEST_JSON).read_bytes()
        except FileNotFoundError:
            return {}
        return json.loads(data).get("run_info", {})

    def _destination(self, method: str, dataset: str) -> Path:
        record = self._published.get(method, {}).get(dataset)
        path = _shard_path(self.directory, method, dataset, record)
        if record is not None:
            self._replaced.append(path)
            path = _shard_path(self.directory, method, dataset, record, alternate=True)
        if path.exists():
            # An interrupted attempt can leave an unpublished directory.
            shutil.rmtree(path)
        return path

    def write(self, method: str, dataset: str, result: Mapping[str, Any]) -> Path:
        path = self._destination(method, dataset)
        _write_result_shard(path, result)
        return path.relative_to(self.directory)

    def copy(self, method: str, dataset: str, source: Path) -> Path:
        path = self._destination(method, dataset)
        shutil.copytree(source, path)
        return path.relative_to(self.directory)

    def discard(self, method: str, dataset: str, record: dict | None) -> None:
        """Clear the published task and any remnant of an interrupted write."""
        for alternate in (False, True):
            self._replaced.append(
                _shard_path(
                    self.directory, method, dataset, record, alternate=alternate
                )
            )

    def publish(self, manifest: dict, *, updated: bool) -> None:
        path = self.directory / MANIFEST_JSON
        payload = json.dumps(manifest, indent=2).encode("utf-8")
        if (
            not updated
            and not self._replaced
            and path.is_file()
            and path.read_bytes() == payload
        ):
            return
        with NamedTemporaryFile(
            dir=self.directory, prefix=".manifest-", delete_on_close=False
        ) as tmp:
            tmp.write(payload)
            tmp.close()
            os.replace(tmp.name, path)

        # Once published, a cleanup failure cannot undo the commit.
        for path in self._replaced:
            try:
                shutil.rmtree(path)
            except FileNotFoundError:
                pass
            except OSError as exc:
                log.warning("Could not remove previous result %s: %s", path, exc)
        self._replaced.clear()


def _array_stat(path: Path) -> dict[str, int]:
    info = path.stat()
    return {"size": info.st_size, "mtime_ns": info.st_mtime_ns}


def lazy_method_results(
    directory: Path, method: str, records: dict, datasets: list[str], state: SavedState
) -> dict[str, LazyResult]:
    """Bind saved fits to their original directory without resolving their paths."""
    home = directory.parents[1]

    @cache
    def checked_directory() -> Path:
        # On case-insensitive volumes check stored spellings once per method.
        return experiment_dir(
            directory.name,
            home,
            create=False,
            methods=[method],
            datasets=set(datasets).union(records),
        )

    def resolve(dataset: str, record: dict) -> Path:
        return _shard_path(checked_directory(), method, dataset, record)

    return {
        dataset: LazyResult(
            partial(resolve, dataset, record),
            drnb_home=home,
            check=partial(state.check_task, method, dataset, record),
        )
        for dataset, record in records.items()
    }


class LazyResult(Mapping[str, Any]):
    """Read a result one field at a time. Reporting needs only the JSON index."""

    def __init__(
        self,
        shard_dir: Path | Callable[[], Path],
        *,
        drnb_home: Path | str | None = None,
        check: Callable[[], None] | None = None,
    ):
        self._check = check
        self._shard_dir = shard_dir
        self.drnb_home = Path(drnb_home) if drnb_home is not None else None
        self._source_home: Path | None = None
        self._values: dict[str, Any] = {}
        self._complete = False

    @cached_property
    def shard_dir(self) -> Path:
        """Resolve and check the path before the first read or copy."""
        if isinstance(self._shard_dir, Path):
            return self._shard_dir
        return self._shard_dir()

    @cached_property
    def _entries(self) -> dict[str, dict]:
        if self._check is not None:
            self._check()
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
        value = self._values[key]
        if key == "context" and self._source_home is not None and value is not None:
            # A moved experiment can use matching local rows. A disconnected
            # source still takes precedence as soon as it is available again.
            value.drnb_home = self._source_home
            if not self._source_home.exists() and matches_prepared_input(
                value, home=self.drnb_home
            ):
                value.drnb_home = self.drnb_home
        return value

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
        if self._check is not None:
            self._check()
        coords = self._entries.get("coords")
        if coords is None:
            return False
        return (
            coords.get("type") != "npz" or (self.shard_dir / coords["file"]).is_file()
        )

    def for_resume(self, *, verify_arrays: bool = True) -> LazyResult | dict | None:
        """Check file availability. Only a run verifies changed archives by reading them."""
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
            if verify_arrays and entry.get("stat") != current:
                # Check a changed or legacy archive with the normal reader. Keep
                # the hint in memory so a second resume needs only a stat.
                self._read_entry(entry)
                entry["stat"] = current
        return self

    def _read_entry(self, entry: dict) -> Any:
        match entry.get("type"):
            case "npz":
                # A second refit can reuse the path from the original index.
                if self._check is not None:
                    self._check()
                with np.load(self.shard_dir / entry["file"]) as data:
                    return data[data.files[0]]
            case "context":
                ctx = context_from_dict(entry.get("value"))
                if ctx is None:
                    return None
                ctx.input_digest = entry.get("input_digest")
                if self.drnb_home is not None:
                    if ctx.drnb_home is None or ctx.drnb_home == Path("."):
                        ctx.drnb_home = self.drnb_home
                    elif ctx.input_digest and ctx.drnb_home != self.drnb_home:
                        self._source_home = ctx.drnb_home
                return ctx
            case "eval_result":
                return eval_from_dict(entry["value"])
            case "eval_results":
                return EvalResults(eval_from_dict(v) for v in entry.get("value", []))
            case _:
                return entry.get("value")

    @property
    def materialized(self) -> bool:
        """A caller can edit the complete dictionary, so copying files is unsafe."""
        return self._complete

    def materialize(self) -> dict:
        """Return the complete, mutable result, keeping any already loaded fields."""
        if not self._complete:
            self._values = dict(self)
            self._complete = True
        return self._values


def has_coordinates(result: Mapping[str, Any]) -> bool:
    """Check a fresh or saved panel without reading coordinate values."""
    if isinstance(result, LazyResult):
        try:
            return result.has_coords()
        except FileNotFoundError:
            return False
    return "coords" in result


def _write_result_shard(shard_dir_path: Path, embed_result: Mapping[str, Any]) -> None:
    shard_dir_path.mkdir(parents=True)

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


def load_result_shard(shard_dir_path: Path) -> dict:
    return LazyResult(shard_dir_path).materialize()
