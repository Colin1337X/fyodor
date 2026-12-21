#!/usr/bin/env bash
# Exercise Linux selection without requiring a GPU or downloading a compiler.
set -euo pipefail
. "$(dirname "$0")/../linux.sh"
[[ $(uname -s) == Linux ]] || exit 0
fail() { printf '%s\n' "$*" >&2; exit 1; }
scratch=$(mktemp -d "${TMPDIR:-/tmp}/fyodor gpu.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
source="$scratch"
arch=x86_64
gpu=cpu
build_gpu=cpu
cuda_args=(-DNYA_ENABLE_CUDA=OFF)
# Explicit CPU skips even a missing probe.
fy_linux_gpu
[[ $build_gpu == cpu && ${cuda_args[*]} == -DNYA_ENABLE_CUDA=OFF ]]

source=$(cd "$(dirname "$0")/../../.." && pwd)
unset CUDACXX CUDA_HOME CUDAToolkit_ROOT
export CUDA_PATH="$scratch/CUDA toolkit"
export PATH="$CUDA_PATH/bin:$PATH"
mkdir -p "$CUDA_PATH"/{bin,include,targets/x86_64-linux/lib}
touch "$CUDA_PATH"/include/{cuda.h,nvrtc.h,cuda_runtime.h,cublas_v2.h}
library="$CUDA_PATH/targets/x86_64-linux/lib/libnvrtc.so.13"
touch "$library"
cat > "$CUDA_PATH/bin/nvidia-smi" <<'SH'
#!/bin/sh
test "$1" = --query-gpu=compute_cap || exit 1
echo 12.0
SH
cat > "$CUDA_PATH/bin/nvcc" <<'SH'
#!/bin/sh
case "$1" in
  --version) echo 'release 13.0' ;;
  --list-gpu-code) echo sm_120 ;;
  *) exit 1 ;;
esac
SH
chmod +x "$CUDA_PATH"/bin/{nvcc,nvidia-smi}

# A device mask makes native VRAM accounting ambiguous, even for one card.
export CUDA_VISIBLE_DEVICES=0
gpu=auto
fy_linux_gpu
[[ $build_gpu == cpu && ${cuda_args[*]} == -DNYA_ENABLE_CUDA=OFF ]]
gpu=cuda
if (fy_linux_gpu) 2>/dev/null; then fail "Required CUDA must reject a device mask."; fi

unset CUDA_VISIBLE_DEVICES
for gpu in auto cuda; do
  build_gpu=cpu
  cuda_args=(-DNYA_ENABLE_CUDA=OFF)
  fy_linux_gpu
  [[ $build_gpu == cuda && ${cuda_args[0]} == -DNYA_ENABLE_CUDA=ON ]]
  [[ ${cuda_args[1]} == "-DNYA_CUDA_INCLUDE_DIR:PATH=$CUDA_PATH/include" ]]
  [[ ${cuda_args[2]} == "-DNYA_NVRTC_INCLUDE_DIR:PATH=$CUDA_PATH/include" ]]
  [[ ${cuda_args[3]} == "-DNYA_CUDA_NVRTC_LIBRARY:FILEPATH=$library" ]]
done
printf 'GPU selection checks passed.\n'
