# NCVis

The plugin uses uv's `extra-build-dependencies` option to build NCVis.

## Building on Apple Silicon

NCVis 1.5.13 asks the macOS linker for `libiomp5`. If the build fails with
`library 'iomp5' not found`, the following worked with Homebrew LLVM and
`libomp` installed under `/opt/homebrew`. Run it from the repository root.
The extra library name exists only during the build.

```sh
(
    set -e
    cd plugins/ncvis
    build_dir=$(mktemp -d)
    trap 'rm -f "$build_dir/libiomp5.dylib" && rmdir "$build_dir"' EXIT
    omp=/opt/homebrew/opt/libomp
    ln -s "$omp/lib/libomp.dylib" "$build_dir/libiomp5.dylib"
    CC=/opt/homebrew/opt/llvm/bin/clang \
    CXX=/opt/homebrew/opt/llvm/bin/clang++ \
    CPPFLAGS="-I$omp/include" LDFLAGS="-L$build_dir -L$omp/lib -lomp" \
        uv sync --locked --no-cache
)
```
