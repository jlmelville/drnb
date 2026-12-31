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
from typing import Any, NoReturn, override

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
from drnb.io.dataset import matches_dataset
from drnb.log import log
from drnb.neighbors.nbrinfo import put_self_first
from drnb.neighbors.store import find_candidate_neighbors_info
from drnb.plugins._env import plugin_environment
from drnb.plugins._inputs import matching_npy, write_features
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

    @property
    def accepts_init(self) -> bool:
        """Whether this runner can use the preceding fit in a chain."""
        return not self._require_plugin_spec().features_only

    @override
    def embed_impl(
        self, x: np.ndarray, params: dict, ctx: EmbedContext | None = None
    ) -> EmbedResult:
        params = dict(params or {})
        spec = self._require_plugin_spec()
        if spec.features_only and (
            self.use_precomputed_knn
            or self.drnb_init is not None
            or self.precomputed_init is not None
        ):
            raise ValueError(
                f"{self.method} builds its own neighbors and initialization. "
                "Omit use_precomputed_knn, drnb_init and precomputed_init."
            )
        use_knn = self.use_precomputed_knn
        if use_knn is None:
            use_knn = not spec.features_only
        use_sandbox = self._resolve_sandbox_preference()
        keep_tmp = env_flag("DRNB_PLUGIN_KEEP_TMP", False)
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

        # The NCVis runner reconstructs the schedule after the JSON round trip.
        if self.method == "ncvis" and isinstance(params.get("n_noise"), np.ndarray):
            noise = params["n_noise"]
            if noise.ndim != 1:
                raise ValueError("n_noise must be a one-dimensional schedule")
            params = {**params, "n_noise": noise.tolist()}

        result_path = tmpdir / "result.npz"
        response_path = tmpdir / "response.json"

        init_path = None
        neighbors = PluginNeighbors()
        if self.method == "umap0.5.12":
            # Match the host's exact graph choice and initialization, including
            # supplied arrays. Only the estimator runs in the frozen environment.
            from drnb.embed.umap import Umap

            wrapper = Umap(
                use_precomputed_knn=use_knn,
                drnb_init=str(self.drnb_init)
                if isinstance(self.drnb_init, Path)
                else self.drnb_init,
                precomputed_init=self.precomputed_init,
            )
            params = wrapper.update_params(x, params.copy(), ctx)
            knn = params.pop("precomputed_knn", None)
            if knn is not None and knn[0] is not None:
                neighbors = _write_neighbor_arrays(tmpdir, knn[0], knn[1])
            if isinstance(params.get("init"), np.ndarray):
                init_path = tmpdir / "init.npy"
                np.save(init_path, params.pop("init"), allow_pickle=False)
            use_knn = False  # Already resolved by the wrapper.
        elif self.drnb_init is not None:
            init_path = Path(self.drnb_init).absolute()
            if not init_path.is_file():
                workspace.fail(f"init path not found: {self.drnb_init}")
            if use_sandbox:
                init_path = shutil.copyfile(init_path, tmpdir / "init.npy")
        elif self.precomputed_init is not None:
            init_path = tmpdir / "init.npy"
            np.save(
                init_path,
                np.asarray(self.precomputed_init, dtype=np.float32, order="C"),
            )

        # Explicitly selecting PyKeOps or Annoy takes priority over the cache.
        if self.method == "cne" and params.get("use_keops") is not None:
            use_knn = False
        source = None
        if ctx is not None and (not use_sandbox or use_knn):
            source = matching_npy(
                x, ctx.dataset_name, ctx.drnb_home, ctx.data_sub_dir, ctx.data_suffix
            )
        x_path = source if source and not use_sandbox else write_features(tmpdir, x)

        if use_knn:
            neighbors = _prepare_neighbor_paths(
                tmpdir,
                params=params,
                x=x,
                ctx=ctx,
                method=self.method,
                use_sandbox=use_sandbox,
                matched_npy=source is not None,
            )
            if not neighbors.idx_path:
                log.info(
                    "%s requested precomputed knn but none available; disabling",
                    workspace.prefix,
                )

        request = PluginRequest(
            protocol_version=PROTOCOL_VERSION,
            method=self.method,
            params=params,
            context=context_to_payload(ctx),
            input=PluginInputPaths(
                x_path=str(x_path),
                init_path=str(init_path) if init_path else None,
                neighbors=neighbors,
            ),
            options=PluginOptions(
                keep_temps=keep_tmp,
                use_precomputed_knn=bool(neighbors.idx_path),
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
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
    except OSError as exc:
        workspace.fail(f"Cannot launch {cmd[0]}: {exc}")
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
    except Exception as exc:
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


def _find_source_neighbors(
    ctx: EmbedContext | None,
    metric: str,
    *,
    exact_input_indices: bool = False,
) -> PluginNeighbors | None:
    """Return cached paths, an empty pair for incompatible files, or None on a miss."""
    if ctx is None or ctx.drnb_home is None or ctx.input_cache_name is None:
        return None
    names = []
    embed_nn = getattr(ctx, "embed_nn_name", None)
    if embed_nn and not exact_input_indices:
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
            exact=True if exact_input_indices else None,
            return_distance=not exact_input_indices,
            prefer_npy=True,
            verbose=False,
        )
        if info is not None and info.idx_path is not None:
            if info.idx_path.suffix != ".npy":
                incompatible = True
                continue
            return PluginNeighbors(
                idx_path=str(info.idx_path),
                dist_path=str(info.dist_path)
                if not exact_input_indices and info.dist_path
                else None,
            )
    if incompatible:
        log.warning(
            "No compatible .npy neighbors for %s (%s). Running the plugin without "
            "precomputed neighbors.",
            ctx.dataset_name,
            metric,
        )
        return PluginNeighbors()
    return None


def _prepare_neighbor_paths(
    tmpdir: Path,
    *,
    params: dict[str, Any],
    x: np.ndarray,
    ctx: EmbedContext | None,
    method: str,
    use_sandbox: bool,
    matched_npy: bool,
) -> PluginNeighbors:
    # Prepared tables can have valid graphs too. Never pass a named graph to
    # a plugin for an unverified selection, even when copying into a sandbox.
    if (
        not matched_npy
        and ctx is not None
        and ctx.drnb_home is not None
        and ctx.input_cache_name is not None
        and not matches_dataset(x, ctx.dataset_name, ctx.drnb_home, ctx.data_sub_dir)
    ):
        ctx = None
    # CNE's metric controls the loss. Its input graph is always Euclidean.
    if method == "cne":
        source = _find_source_neighbors(ctx, "euclidean", exact_input_indices=True)
        if source is None:
            return PluginNeighbors()
    else:
        metric = params.get("metric") or params.get("distance") or "euclidean"
        source = _find_source_neighbors(ctx, metric)
        if method == "trimap" and source and source.idx_path and source.dist_path:
            # TriMap guesses the whole graph's self convention from row zero.
            # Repair legacy ties in copy-on-write views, never in the cache.
            idx = np.load(source.idx_path, mmap_mode="c", allow_pickle=False)
            if idx.shape[1] and not np.array_equal(idx[:, 0], np.arange(len(idx))):
                dist = np.load(source.dist_path, mmap_mode="c", allow_pickle=False)
                put_self_first(idx, dist, metric)
                return _write_neighbor_arrays(tmpdir, idx, dist)
    if not use_sandbox:
        return source or PluginNeighbors()
    if source is not None:
        return _copy_neighbor_files(tmpdir, source)
    try:
        from drnb.embed.context import get_neighbors_with_ctx

        n_neighbors = int(params.get("n_neighbors", 15))
        pre = get_neighbors_with_ctx(x, metric, n_neighbors, ctx=ctx)
        if pre is None or getattr(pre, "idx", None) is None:
            return PluginNeighbors()
        return _write_neighbor_arrays(
            tmpdir,
            np.asarray(pre.idx, dtype=np.int32, order="C"),
            np.asarray(pre.dist, dtype=np.float32, order="C")
            if pre.dist is not None
            else None,
        )
    except FileNotFoundError as exc:
        log.info(
            "[external:%s] KNN inputs missing; plugin will compute neighbors: %s",
            method,
            exc,
        )
        return PluginNeighbors()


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
    np.save(idx_path, idx, allow_pickle=False)
    dist_path = None
    if dist is not None:
        dist_path = tmpdir / "knn_dist.npy"
        np.save(dist_path, dist, allow_pickle=False)
    return PluginNeighbors(
        idx_path=str(idx_path),
        dist_path=str(dist_path) if dist_path else None,
    )
