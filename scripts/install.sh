#!/usr/bin/env bash

# Installs the SDKs, core drnb package, and (optionally) every plugin workspace
# (both embedder plugins and NN plugins). Plugin installs are best-effort so a
# single failure will not abort the script.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UV_BIN="${UV:-uv}"
FRESH=0
REFRESH_LOCKS=0
REINSTALL_SDK=0
REINSTALL_ALL=0
REINSTALL_PLUGINS=()
PLUGIN_INSTALL_ATTEMPTS=0
FAILED_PLUGIN_INSTALLS=()

usage() {
  cat <<'EOF'
Usage: ./scripts/install.sh [--fresh] [--refresh-locks] [--reinstall-sdk|-s] [--reinstall-all|-a] [--reinstall|-r <name>...]

Options:
  --fresh, -f           Delete each project's .venv before running sync,
                        except for manually managed Faiss outside macOS.
  --refresh-locks       Refresh each selected workspace lockfile with `uv lock`
                        before syncing. This is a mutating maintenance path.
                        The default is `uv sync --locked`.
  --reinstall-sdk, -s   Reinstall SDKs in their own workspaces, the core and
                        each selected plugin, without a version bump.
  --reinstall-all, -a   Reinstall every plugin and its SDK in that plugin's workspace.
  --reinstall <name>, -r <name>
                        Reinstall the named embedder or NN plugin and its SDK.
                        Repeat to select multiple plugins. SDK workspaces and
                        core are always synced. Unknown names stop the install.
EOF
}

# Match directory names exactly before --fresh or --refresh-locks can change anything.
check_plugin_name() {
  local dir
  for dir in "$ROOT_DIR"/{plugins,nn-plugins}/*; do
    if [[ "${dir##*/}" == "$1" && -f "$dir/pyproject.toml" ]]; then
      return 0
    fi
  done
  echo "[drnb-install] Requested plugin '$1' not found under plugins/ or nn-plugins/" >&2
  return 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --fresh|-f)
      FRESH=1
      shift
      ;;
    --refresh-locks)
      REFRESH_LOCKS=1
      shift
      ;;
    --reinstall-sdk|-s)
      REINSTALL_SDK=1
      shift
      ;;
    --reinstall-all|-a)
      REINSTALL_ALL=1
      shift
      ;;
    --reinstall|-r)
      if [[ -n "${2-}" && "$2" != -* ]]; then
        check_plugin_name "$2"
        REINSTALL_PLUGINS+=("$2")
        shift 2
      else
        echo "--reinstall|-r requires a plugin name" >&2
        usage
        exit 1
      fi
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if ! command -v "$UV_BIN" >/dev/null 2>&1; then
  echo "[drnb-install] uv binary not found (looked for '$UV_BIN'); set UV=/path/to/uv or install uv." >&2
  exit 1
fi

display_dir() {
  local dir="$1"
  if [[ "$dir" == "$ROOT_DIR" ]]; then
    echo "."
  else
    echo "${dir#"$ROOT_DIR"/}"
  fi
}

run_uv() {
  # Otherwise uv can sync every project into the same caller-owned environment.
  env -u VIRTUAL_ENV -u UV_PROJECT_ENVIRONMENT "$UV_BIN" "$@"
}

sync_dir() (
  local dir="$1"
  shift
  local pkg check=""
  local sync_args=(--locked)
  cd "$dir" || exit 1
  if [[ "$dir" == "$ROOT_DIR/nn-plugins/faiss" && $OSTYPE != darwin* ]]; then
    # A local GPU build can be the only copy of Faiss in this environment.
    sync_args+=(--inexact)
    if [[ $FRESH -eq 1 && -d "$dir/.venv" ]]; then
      echo "[drnb-install] Keeping $dir/.venv to preserve manually installed Faiss"
    fi
  elif [[ $FRESH -eq 1 && -d "$dir/.venv" ]]; then
    echo "[drnb-install] Removing existing virtualenv at $dir/.venv"
    rm -rf "$dir/.venv" || return
  fi
  if [[ $REFRESH_LOCKS -eq 1 ]]; then
    echo "[drnb-install] Refreshing lockfile in $(display_dir "$dir")"
    run_uv lock || exit 1
  fi
  for pkg in "$@"; do
    sync_args+=(--reinstall-package "$pkg")
  done
  case "${dir#"$ROOT_DIR"/}" in
    nn-plugins/annoy|plugins/trimap|plugins/cne)
      check="$ROOT_DIR/nn-plugins/annoy/check_annoy.py"
      # Annoy 1.17.3 uses infinity during search, which Clang's fast-math
      # optimizations can discard. Newer libc++ also needs <functional>.
      if [[ $OSTYPE == darwin* ]]; then
        export ANNOY_COMPILER_ARGS='-O3,-std=c++14,-DANNOYLIB_MULTITHREADED_BUILD,-include,functional'
      fi
      ;;
  esac

  run_uv sync "${sync_args[@]}" || exit 1
  if [[ -n "$check" ]] && ! run_uv run --no-sync python "$check"; then
    # A cached native extension can survive a normal reinstall.
    echo "[drnb-install] Annoy check failed. Rebuilding Annoy without the cache." >&2
    run_uv sync --locked --no-cache --reinstall-package annoy || exit 1
    run_uv run --no-sync python "$check"
  fi
)

sync_required() {
  echo "[drnb-install] Installing $(display_dir "$1")"
  if [[ $REINSTALL_SDK -eq 1 ]]; then
    sync_dir "$@"
  else
    sync_dir "$1"
  fi
}

plugin_selected() {
  if [[ $REINSTALL_ALL -eq 1 || ${#REINSTALL_PLUGINS[@]} -eq 0 ]]; then
    return 0
  fi
  local name
  for name in "${REINSTALL_PLUGINS[@]}"; do
    if [[ "$name" == "$1" ]]; then
      return 0
    fi
  done
  return 1
}

sync_plugin() {
  local dir="$1"
  local sdk
  if [[ $REINSTALL_ALL -eq 0 && ${#REINSTALL_PLUGINS[@]} -eq 0 && $REINSTALL_SDK -eq 0 ]]; then
    sync_dir "$dir"
    return
  fi

  # Each plugin declares a versioned local SDK in [tool.uv.sources].
  if ! sdk=$(grep -Eo -m 1 '^drnb-(nn-)?plugin-sdk-[0-9]+' "$dir/pyproject.toml"); then
    echo "[drnb-install] Cannot identify the SDK in $dir/pyproject.toml" >&2
    return 1
  fi
  if [[ $REINSTALL_ALL -eq 1 || ${#REINSTALL_PLUGINS[@]} -gt 0 ]]; then
    # Both plugin families use the SDK prefix followed by the folder name.
    local package="${sdk%-sdk-*}-${dir##*/}"
    sync_dir "$dir" "$package" "$sdk"
  else
    sync_dir "$dir" "$sdk"
  fi
}

print_summary() {
  echo "[drnb-install] Summary:"
  if [[ $REFRESH_LOCKS -eq 1 ]]; then
    echo "[drnb-install]   sync mode: refresh lockfiles, then sync locked"
  else
    echo "[drnb-install]   sync mode: locked"
  fi

  if [[ $PLUGIN_INSTALL_ATTEMPTS -eq 0 ]]; then
    echo "[drnb-install]   plugin installs: none attempted"
  elif [[ ${#FAILED_PLUGIN_INSTALLS[@]} -eq 0 ]]; then
    echo "[drnb-install]   plugin installs: all attempted plugin installs succeeded"
  else
    echo "[drnb-install]   failed best-effort plugin installs:"
    for name in "${FAILED_PLUGIN_INSTALLS[@]}"; do
      echo "[drnb-install]     - $name"
    done
  fi
}

SDK_ROOT="$ROOT_DIR/plugin-sdks"
SDK_MAIN="drnb-plugin-sdk-313"
NN_SDK_ROOT="$ROOT_DIR/nn-plugin-sdks"
NN_SDK_MAIN="drnb-nn-plugin-sdk-313"

sync_required "$SDK_ROOT/$SDK_MAIN" "$SDK_MAIN"
for sdk_dir in "$SDK_ROOT"/drnb-plugin-sdk-{312,310} "$NN_SDK_ROOT"/drnb-nn-plugin-sdk-{313,312}; do
  [[ -d "$sdk_dir" ]] || continue
  sync_required "$sdk_dir" "${sdk_dir##*/}"
done
sync_required "$ROOT_DIR" "$SDK_MAIN" "$NN_SDK_MAIN"

for plugin_dir in "$ROOT_DIR"/{plugins,nn-plugins}/*; do
  [[ -f "$plugin_dir/pyproject.toml" ]] || continue
  plugin_selected "${plugin_dir##*/}" || continue

  plugin_path=$(display_dir "$plugin_dir")
  echo "[drnb-install] -> $plugin_path"
  PLUGIN_INSTALL_ATTEMPTS=$((PLUGIN_INSTALL_ATTEMPTS + 1))
  if ! sync_plugin "$plugin_dir"; then
    FAILED_PLUGIN_INSTALLS+=("$plugin_path")
    echo "[drnb-install] !! Failed to install $plugin_path (continuing)" >&2
  fi
done

print_summary
echo "[drnb-install] Done"
