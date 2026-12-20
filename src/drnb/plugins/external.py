from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
from drnb_plugin_sdk import (
    PROTOCOL_VERSION,
    DrnbPluginProtocolError,
    PluginInputPaths,
    PluginNeighbors,
    PluginOptions,
    PluginOutputPaths,
    PluginRequest,
    env_flag,
    request_to_dict,
)

from drnb.embed.base import Embedder
from drnb.embed.context import EmbedContext
from drnb.embed.version import UNKNOWN_VALUE
from drnb.io import ensure_suffix
from drnb.log import log
from drnb.neighbors.store import find_candidate_neighbors_info
from drnb.plugins._env import plugin_environment
from drnb.plugins.protocol import (
    context_to_payload,
)
from drnb.plugins.registry import PluginSpec, get_registry
from drnb.types import EmbedResult


class PluginWorkspaceError(RuntimeError):
    """Error raised for plugin workspace failures."""


@dataclass
class PluginWorkspace:
    """Workspace for a plugin run.

    Args:
        path: The path to the workspace.
        remove_on_exit: Whether to remove the workspace on exit.
        method: The method name.

    In practice, `remove_on_exit` is set by the value of the `DRNB_PLUGIN_KEEP_TMP`
    environment variable.
    """

    path: Path
    remove_on_exit: bool
    method: str

    @property
    def prefix(self) -> str:
        return f"[external:{self.method}]"

    def fail(self, message: str) -> NoReturn:
        """Raise with context and retain the workspace even if remove_on_exit is
        True."""
        self.remove_on_exit = False
        log.error(
            "%s failure occurred; workspace retained at %s",
            self.prefix,
            self.path,
        )
        raise PluginWorkspaceError(f"{self.prefix} {message} (workspace: {self.path})")

    def __enter__(self) -> PluginWorkspace:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        # Preserve workspace on unexpected errors unless remove_on_exit explicitly
        # asked to remove.
        if exc_type is not None and self.remove_on_exit:
            self.remove_on_exit = False
            log.error(
                "%s unexpected error; workspace retained at %s",
                self.prefix,
                self.path,
            )

        if self.remove_on_exit:
            shutil.rmtree(self.path, ignore_errors=True)
        else:
            log.info("%s kept plugin workspace at %s", self.prefix, self.path)


@dataclass
class ExternalEmbedder(Embedder):
    """
    Out-of-process embedder for conflict-heavy methods. Returns the same
    result shape as in-process embedders: {"coords": ..., }.
    """

    # Make 'method' kw-only with a default to avoid dataclass ordering issues.
    method: str = field(default="", kw_only=True)
    use_precomputed_knn: bool | None = None
    drnb_init: str | Path | None = None
    precomputed_init: np.ndarray | None = None
    use_sandbox_copies: bool | None = None

    def embed_impl(
        self, x: np.ndarray, params: dict, ctx: EmbedContext | None = None
    ) -> EmbedResult:
        params = dict(params or {})
        use_knn = True if self.use_precomputed_knn is None else self.use_precomputed_knn
        use_sandbox = self._resolve_sandbox_preference()
        keep_tmp = env_flag("DRNB_PLUGIN_KEEP_TMP", False)
        spec = self._require_plugin_spec()
        workspace = PluginWorkspace(
            path=Path(tempfile.mkdtemp(prefix=f"drnb-{self.method}-")),
            remove_on_exit=not keep_tmp,
            method=self.method,
        )

        with workspace:
            request, req_path = self.build_plugin_workspace(
                workspace=workspace,
                x=x,
                params=params,
                ctx=ctx,
                use_knn=use_knn,
                use_sandbox=use_sandbox,
                keep_tmp=keep_tmp,
            )
            response = self.launch_plugin(spec, workspace, request, req_path)
            return self.decode_plugin_result(workspace, request, response)

    def _require_plugin_spec(self) -> PluginSpec:
        spec = get_registry().lookup(self.method)
        if spec is None or not spec.plugin_dir.exists():
            raise PluginWorkspaceError(f"[external:{self.method}] plugin not found")
        return spec

    def _resolve_sandbox_preference(self) -> bool:
        sandbox_env = env_flag("DRNB_PLUGIN_SANDBOX_INPUTS", False)
        return (
            sandbox_env if self.use_sandbox_copies is None else self.use_sandbox_copies
        )

    def build_plugin_workspace(
        self,
        *,
        workspace: PluginWorkspace,
        x: np.ndarray,
        params: dict[str, Any],
        ctx: EmbedContext | None,
        use_knn: bool,
        use_sandbox: bool,
        keep_tmp: bool,
    ) -> tuple[PluginRequest, Path]:
        tmpdir = workspace.path

        result_path = tmpdir / "result.npz"
        response_path = tmpdir / "response.json"

        init_source = None
        init_array = None
        if self.drnb_init is not None:
            init_source = _init_source_path(self.drnb_init)
            if init_source is None:
                workspace.fail(f"init path not found: {self.drnb_init}")
        else:
            init_array = self.precomputed_init
        source_neighbors = _find_source_neighbors(ctx, params) if use_knn else None

        input_paths = PluginInputPaths(
            x_path="",
            neighbors=PluginNeighbors(),
        )
        neighbors = PluginNeighbors()

        if use_sandbox:
            x_path = tmpdir / "x.npy"
            np.save(x_path, np.asarray(x, dtype=np.float32, order="C"))
            input_paths.x_path = str(x_path)
            if use_knn:
                neighbors = _prepare_neighbor_paths(
                    tmpdir,
                    use_knn=use_knn,
                    source_neighbors=source_neighbors,
                    params=params,
                    x=x,
                    ctx=ctx,
                    method=self.method,
                )
            init_path = None
            if init_source is not None:
                init_path = _prepare_init_path(tmpdir, init_source)
            elif init_array is not None:
                init_path = _write_init_array(tmpdir, init_array)
            input_paths.init_path = str(init_path) if init_path else None
        else:
            missing_inputs: list[str] = []
            source_x = _find_source_data_path(ctx)
            if source_x is None:
                missing_inputs.append("x")
            if missing_inputs:
                missing = ", ".join(missing_inputs)
                workspace.fail(f"missing source inputs for zero-copy: {missing}")
            input_paths.x_path = str(source_x)
            if use_knn:
                neighbors = source_neighbors or PluginNeighbors()
            if init_source is not None:
                input_paths.init_path = str(init_source)
            elif init_array is not None:
                init_path = _write_init_array(tmpdir, init_array)
                input_paths.init_path = str(init_path)

        resolved_use_knn = use_knn and bool(neighbors.idx_path)
        if use_knn and not resolved_use_knn:
            log.info(
                "%s requested precomputed knn but none available; disabling",
                workspace.prefix,
            )
            neighbors = PluginNeighbors()

        input_paths.neighbors = neighbors

        request = PluginRequest(
            protocol_version=PROTOCOL_VERSION,
            method=self.method,
            params=params,
            context=context_to_payload(ctx),
            input=input_paths,
            options=PluginOptions(
                keep_temps=keep_tmp,
                use_precomputed_knn=resolved_use_knn,
                use_sandbox_copies=use_sandbox,
            ),
            output=PluginOutputPaths(
                result_path=str(result_path), response_path=str(response_path)
            ),
        )
        req_path = tmpdir / "request.json"
        req_payload = request_to_dict(request)
        req_path.write_text(
            json.dumps(req_payload, ensure_ascii=False), encoding="utf-8"
        )
        return request, req_path

    def launch_plugin(
        self,
        spec: PluginSpec,
        workspace: PluginWorkspace,
        request: PluginRequest,
        req_path: Path,
    ) -> dict[str, Any]:
        response_path = request.output.response_path
        if response_path is None:
            raise ValueError("Plugin request has no response path")
        cmd = list(spec.runner or _default_runner(spec))
        cmd += ["--method", self.method, "--request", str(req_path)]

        log.info(f"{workspace.prefix} launching: {' '.join(cmd)}")

        env = plugin_environment()
        _run_plugin_process(
            cmd, cwd=spec.plugin_dir, env=env, workspace=workspace, method=self.method
        )

        return _load_response(response_path)

    def decode_plugin_result(
        self,
        workspace: PluginWorkspace,
        request: PluginRequest,
        response: dict[str, Any],
    ) -> dict[str, Any]:
        if not response.get("ok", False):
            workspace.fail(f"plugin error: {response.get('message', 'unknown')}")

        npz_path = response["result_npz"]

        with np.load(npz_path, allow_pickle=False) as z:
            coords = z["coords"].astype(np.float32, copy=False)
            snaps: dict[str, np.ndarray] = {}
            for k in z.files:
                if k.startswith("snap_"):
                    try:
                        it = int(k.split("_")[1])
                        snaps[f"it_{it}"] = z[k].astype(np.float32, copy=False)
                    except Exception:
                        pass

        version_info = _normalize_version_info(response.get("version"), self.method)

        result: dict[str, Any] = {"coords": coords}
        if snaps:
            result["snapshots"] = snaps
        if version_info is not None:
            result["version_info"] = version_info
        return result


def _run_plugin_process(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    workspace: PluginWorkspace,
    method: str,
) -> None:
    proc = subprocess.Popen(  # noqa: S603
        cmd,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    assert proc.stdout and proc.stderr
    stdout_logger = log.getChild(f"external.{method}.stdout")
    stderr_logger = log.getChild(f"external.{method}.stderr")
    stdout_thread = threading.Thread(
        target=_stream_pipe,
        args=(proc.stdout, stdout_logger, logging.INFO),
        daemon=True,
    )
    stderr_thread = threading.Thread(
        target=_stream_pipe,
        args=(proc.stderr, stderr_logger, logging.WARNING),
        daemon=True,
    )
    stdout_thread.start()
    stderr_thread.start()
    code = proc.wait()
    stdout_thread.join()
    stderr_thread.join()

    if code != 0:
        workspace.fail(f"plugin exit {code}")


def _default_runner(spec: PluginSpec) -> list[str]:
    uv_var = os.environ.get("UV", "uv")
    uv_path = shutil.which(uv_var)
    if uv_path:
        return [
            uv_path,
            "run",
            "--locked",
            "--color",
            "never",
            "--quiet",
            "drnb-plugin-run.py",
        ]
    raise PluginWorkspaceError(
        f"[external:{spec.method}] uv executable '{uv_var}' not found in PATH; set UV to override"
    )


def _stream_pipe(pipe, logger, level: int) -> None:
    for line in pipe:
        logger.log(level, line.rstrip())
    pipe.close()


def _load_response(response_path: Path | str) -> dict[str, Any]:
    path = Path(response_path)
    if not path.exists():
        raise DrnbPluginProtocolError(f"plugin response not written to {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise DrnbPluginProtocolError(
            f"invalid plugin response at {path}: {exc}"
        ) from exc


def _normalize_version_info(raw: Any, method: str) -> dict[str, Any] | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        package = str(raw.get("package") or method or UNKNOWN_VALUE)
        version = str(raw.get("version") or UNKNOWN_VALUE)
        return {"package": package, "version": version}
    return {"package": method or UNKNOWN_VALUE, "version": str(raw)}


_DATA_EXTS: tuple[str, ...] = (
    ".npy",
    ".npz",
    ".feather",
    ".parquet",
    ".pkl",
    ".pkl.gz",
    ".pkl.bz2",
    ".csv",
    ".csv.gz",
)


def _find_source_data_path(ctx: EmbedContext | None) -> Path | None:
    if ctx is None or ctx.drnb_home is None:
        return None
    data_dir = Path(ctx.drnb_home) / (ctx.data_sub_dir or "data")
    stems = [ctx.dataset_name + ensure_suffix(ctx.data_suffix, ctx.data_sub_dir)]
    if ctx.input_cache_name is not None:
        # Legacy input names are fallbacks only for the default feature file.
        stems.extend([f"{ctx.dataset_name}_data", ctx.dataset_name])
    for stem in stems:
        for ext in _DATA_EXTS:
            candidate = data_dir / f"{stem}{ext}"
            if candidate.exists():
                return candidate
    return None


def _init_source_path(drnb_init: str | Path | None) -> Path | None:
    if drnb_init is None:
        return None
    if isinstance(drnb_init, (str, Path)):
        path = Path(drnb_init)
        if path.exists():
            return path
    return None


def _find_source_neighbors(
    ctx: EmbedContext | None, params: dict[str, Any]
) -> PluginNeighbors | None:
    """Return cached paths, an empty pair for incompatible files, or None on a miss."""
    if ctx is None or ctx.drnb_home is None or ctx.input_cache_name is None:
        return None
    metric = params.get("metric") or params.get("distance") or "euclidean"
    names = []
    embed_nn = getattr(ctx, "embed_nn_name", None)
    if embed_nn:
        names.append(embed_nn)
    if ctx.dataset_name not in names:
        names.append(ctx.dataset_name)
    incompatible = False
    for name in names:
        # Note that we purposely set `n_neighbors=None` here so that the result with
        # the maximum number of neighbors is returned. This is because the plugin
        # embedder may ask for a larger number of neighbors based on any `n_neighbors`
        # parameter and we have no way to know that here.
        info = find_candidate_neighbors_info(
            name=name,
            drnb_home=ctx.drnb_home,
            sub_dir=ctx.nn_sub_dir or "nn",
            n_neighbors=None,
            metric=metric,
            return_distance=True,
            prefer_npy=True,
            verbose=False,
        )
        if info is not None and info.idx_path is not None:
            if info.idx_path.suffix != ".npy":
                incompatible = True
                continue
            return PluginNeighbors(
                idx_path=str(info.idx_path),
                dist_path=str(info.dist_path) if info.dist_path else None,
            )
    if incompatible:
        log.warning(
            "No .npy neighbor pair for %s (%s). Running the plugin without "
            "precomputed neighbors.",
            ctx.dataset_name,
            metric,
        )
        return PluginNeighbors()
    return None


def _prepare_neighbor_paths(
    tmpdir: Path,
    *,
    use_knn: bool,
    source_neighbors: PluginNeighbors | None,
    params: dict[str, Any],
    x: np.ndarray,
    ctx: EmbedContext | None,
    method: str,
) -> PluginNeighbors:
    if not use_knn:
        return PluginNeighbors()
    if source_neighbors is not None:
        return _copy_neighbor_files(tmpdir, source_neighbors)
    try:
        from drnb.embed.context import get_neighbors_with_ctx

        metric = params.get("metric") or params.get("distance") or "euclidean"
        n_neighbors = int(params.get("n_neighbors", 15))
        pre = get_neighbors_with_ctx(x, metric, n_neighbors, ctx=ctx)
        if pre is None or getattr(pre, "idx", None) is None:
            return PluginNeighbors()
        return _write_neighbor_arrays(tmpdir, pre.idx, getattr(pre, "dist", None))
    except FileNotFoundError as exc:
        log.info(
            "[external:%s] KNN inputs missing; plugin will compute neighbors: %s",
            method,
            exc,
        )
        return PluginNeighbors()


def _prepare_init_path(tmpdir: Path, init_source: Path | None) -> Path | None:
    """Copy the provided init file into the workspace."""
    if init_source is None:
        return None
    target = tmpdir / Path(init_source).name
    shutil.copy(init_source, target)
    return target


def _write_init_array(tmpdir: Path, init_array: np.ndarray) -> Path:
    """Write precomputed initialization coordinates into the workspace."""
    target = tmpdir / "init.npy"
    np.save(target, np.asarray(init_array, dtype=np.float32, order="C"))
    return target


def _copy_neighbor_files(tmpdir: Path, neighbors: PluginNeighbors) -> PluginNeighbors:
    idx_path = dist_path = None
    if neighbors.idx_path:
        src = Path(neighbors.idx_path)
        if src.exists():
            idx_path = tmpdir / src.name
            shutil.copy(src, idx_path)
    if neighbors.dist_path:
        src = Path(neighbors.dist_path)
        if src.exists():
            dist_path = tmpdir / src.name
            shutil.copy(src, dist_path)
    return PluginNeighbors(
        idx_path=str(idx_path) if idx_path else None,
        dist_path=str(dist_path) if dist_path else None,
    )


def _write_neighbor_arrays(
    tmpdir: Path, idx: np.ndarray, dist: np.ndarray | None
) -> PluginNeighbors:
    idx_path = tmpdir / "knn_idx.npy"
    np.save(idx_path, np.asarray(idx, dtype=np.int32, order="C"))
    dist_path = None
    if dist is not None:
        dist_path = tmpdir / "knn_dist.npy"
        np.save(dist_path, np.asarray(dist, dtype=np.float32, order="C"))
    return PluginNeighbors(
        idx_path=str(idx_path),
        dist_path=str(dist_path) if dist_path else None,
    )
