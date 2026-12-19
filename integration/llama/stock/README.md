# Stock llama.cpp CUDA control with multimodal support

The control uses the clean upstream checkout at `0c4e8c850d34eaa7e6db4760ed764a3ade667f28`. This build compiles `llama.dll` and `mtmd.dll` directly from that checkout. It selects upstream's `LLAMA_USE_SYSTEM_GGML` option and a [local CMake package](ggml-config.cmake) for the existing CUDA-enabled GGML libraries. No patched llama.cpp objects enter the control. The optional `llama-common.dll` was also compiled. The parity C++ driver does not depend on it.

The stock and fork trees must have the same unmodified GGML subtree. The tree ID here was `b925d2a615b3c770165b84a5e56c9fa6d12f1984`. Both use byte-identical `ggml.dll`, `ggml-base.dll`, `ggml-cpu.dll`, `ggml-cuda.dll` and three NVIDIA runtime DLLs. The fork variant can use the exact same stock `mtmd.dll`. FFmpeg video support is disabled. GGML runs CUDA kernels built for SM 120a and has an AVX2 CPU backend.

## Reproduce the control

Use PowerShell 7, Python 3.11+, Visual Studio 2022 Community with MSVC 14.44.35207 and Windows SDK 10.0.18362.0. Prepare the [source pair](../README.md) and [matching CUDA backend](../CUDA-WINDOWS.md) first. `integration.json` at the root provides the control and fork paths. The build expects Ninja under `cuda-fork-build/tools` and the shared import libraries and DLLs under `cuda-fork-build/build`. Local CMake is at `.tools/cmake/cmake/data/bin/cmake.exe`.

```powershell
$root = 'E:/fyodor-run'
pwsh -NoProfile -File integration/llama/stock/build.ps1 -Root $root -WithCommon
python -B integration/llama/build_parity.py --root $root stock
```

The first command requires a fresh output directory. The default output is `$root/cuda-stock-build`, which already exists on this PC. Use `-Output E:/fyodor-run/cuda-stock-rebuild` for an independent verification. The parity builder uses the default path. Use `-WithCommon` to build the optional common utility DLL as well.

The repository script consolidates the staged configure, build, dependency copy and static verification steps. Original scripts and logs are in [the local stock directory](E:/fyodor-run/cuda-stock-build). The control source was `C:/Users/Colin/.codex/worktrees/fyodor-control/llama.cpp`. The source identity and Git cleanliness are checked before compiling and after linking. Both stock and fork llama.cpp targets used `/O2 /Ob2 /DNDEBUG -std:c++17 -MD /utf-8 /bigobj` with shared libraries in Release mode.

## ABI and binary identity

The [PE verifier](verify.py) checks all local imports against exported names, verifies the shared dependency hashes, and rejects Fyodor symbols in the stock DLL. It needs `dumpbin.exe` on the compiler path. Run it through the build script or from a Visual Studio developer PowerShell.

```powershell
python -B integration/llama/stock/verify.py --root E:/fyodor-run --output E:/fyodor-run/cuda-stock-build
```

The [recorded verification](verified.json) accounted for 832 local imports across the nine runtime DLLs and 218 more from the optional common DLL. The stock llama library exported 278 symbols. The fork exported all 278 plus the four Fyodor-specific symbols. Stock `mtmd.dll` imports 59 symbols from llama and 212 from GGML. This check does not load models or measure inference.

| File | SHA-256 on this machine |
|---|---|
| `llama.dll` | `ed4f0ea45ee7c7b08c226c553b2f0c58df9e91822492dc315be7b54f278c2ab2` |
| `mtmd.dll` | `c012a5d1f7c3f8ed881e30258e7622db7b8208808f2bdd3923cf12954df99028` |

Record fresh hashes when rebuilding. PE timestamps and build paths can change the exact output bytes.
