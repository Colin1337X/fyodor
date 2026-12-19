#!/bin/bash
# Place next to the Linux virtual environment named tf. Keep the caches and
# CUDA JIT products on the same drive as this runtime, including under WSL.
set -eu
root=$(cd -- "$(dirname -- "$0")" && pwd)
export HOME="$root/home" TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache" CUDA_CACHE_PATH="$root/cudacache"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH"
export LD_LIBRARY_PATH=/usr/lib/wsl/lib
for dir in "$root"/tf/lib/python*/site-packages/nvidia/*; do
    if [ -d "$dir/lib" ]; then export LD_LIBRARY_PATH="$dir/lib:$LD_LIBRARY_PATH"; fi
    if [ -d "$dir/bin" ]; then export PATH="$dir/bin:$PATH"; fi
done
exec "$root/tf/bin/python" "$@"
