# Matched llama.cpp integration

[Revision manifest](manifest.json) · [Local fork patch](fyodor.patch) · [Execution log](../../docs/DECODE_EXECUTION.md)

## Bundled Taffy engine

Select **Taffy** for greedy text generation with a CPU-loaded model and FP16 KV. It uses the patched llama.cpp engine and Fyodor’s C attention adapter. The installed backend finds the library in its adjacent `taffy` directory. Taffy is the public name for the former `llama-fyodor` engine. The C entry point `llama_fyodor_companion_v1` stays unchanged so compatible older builds can still load.

To build just that directory, run this from the Fyodor source root with Node.js 22+, Git, CMake 3.25+, a C17 and C++17 toolchain, and Make or Ninja. Windows uses x64 MinGW-w64 with `gcc.exe`, `g++.exe` and `mingw32-make.exe` on PATH.

```sh
node integration/llama/build_taffy.mjs --output build/taffy --jobs 2 --portable
```

The script verifies the [upstream archive](https://codeload.github.com/ggml-org/llama.cpp/tar.gz/0c4e8c850d34eaa7e6db4760ed764a3ade667f28) and the reviewed patch before compiling in a private temporary directory. For offline builds set `FYODOR_TAFFY_ARCHIVE` to a local copy of the archive. Its SHA-256 is `264c8b3ddd9af1faf55fd02141b9df6c9b9fd2a7548faf319a76a83733a8676d`. When updating upstream, review the new archive and update both the manifest and the independent archive pin in `build_taffy.mjs`.

Use `--portable` for redistribution. On x64 it explicitly disables GGML’s default AVX, AVX2 and related compiler settings. Omit the flag for CPU tuning on the current device. The library links GGML and Fyodor decode statically. Keep the generated `LICENSE.txt` with `taffy.dll` on Windows, `libtaffy.so` on Linux or `libtaffy.dylib` on macOS. The bundle is CPU-only. A CUDA split requires a separate compatible build.

## Research and benchmark builds

The [four-model parity test](../../docs/FOUR_MODEL_PARITY.md) builds the same MTP driver against [upstream CUDA libraries](stock/README.md) and the [optimized CPU backend](zen/README.md). The audit checks raw tokens and commit groups before it compares rates.

For CUDA attention with host feed-forward weights or a GPU layer suffix, see the [64K benchmark and desktop instructions](../../docs/SPLIT_64K.md). The split uses FP16 flash attention and a separate CUDA companion build.

Fyodor builds its own `nya` runtime without llama.cpp. The opt-in experiment compiles the shared [C library](../../backend/decode) into a separately built llama.cpp. The source pair in this run used `E:/fyodor-run/llama-fyodor` and `C:/Users/Colin/.codex/worktrees/fyodor-control/llama.cpp`. The first is a full-history, blob-filtered clone with a local branch and working changes. The fork revision is the exact upstream commit plus the normalized SHA-256 of the reviewed patch. The second is a clean detached control. No commit, remote fork creation or push is required.

## Build and verify

Run from the Fyodor root with Git, Node.js 22+, GCC and G++, and CMake 3.25+. The local Windows build uses w64devkit GCC 16.2. First use needs network access to GitHub for source. Reuse the same root on subsequent runs. If the default control location is occupied by another revision, supply a new `--control` path under the local worktrees directory.

```powershell
$root = 'E:/fyodor-run'
node scripts/bootstrap_decode.mjs --root $root --jobs 3
node scripts/bootstrap_decode.mjs --root $root --check
node integration/llama/test_pair.mjs --root $root
node scripts/qualify_decode.mjs fixture --root $root --model .tools/tinyllama-q4_k_m.gguf --threads 2
```

The first command prepares the source pair and writes `integration.json` with C source hashes, compiler and flags. `--check` verifies existing trees without applying the patch. The pair tests run upstream quantization, RoPE and GGUF tests against the two release libraries. The fixture invokes both libraries through the same C driver and checks the active kernel. Supply a local TinyLlama Q4_K_M file. It is never fetched by the scripts.

To add the native CUDA diagnostic, use the same bootstrap command with `--cuda`. Set `NYA_CUDA_INCLUDE_DIR`, `NYA_NVRTC_INCLUDE_DIR` and `NYA_CUDA_NVRTC_LIBRARY` to the runtime SDK include paths and NVRTC DLL if discovery needs help. Both llama.cpp builds use CPU AVX2, FP16 KV and six threads unless `--threads` overrides the trial count of workers. Both use shared libraries, Release flags and matching compiler options. The control uses upstream code throughout. The fork build defines `LLAMA_FYODOR_DECODE` as the absolute path to `backend/decode`. Only the timed C driver is external to the two trees. The libraries do not require a server.

## Override the bundled engine for development

```powershell
$env:NYA_COMPUTE = 'cpu'
$env:FYODOR_TAFFY_LIBRARY = 'E:\fyodor-run\fork\bin\libllama.dll'
$env:FYODOR_LLAMA_PAGE_SIZE = '32'
$env:FYODOR_BACKEND_BIN = 'E:/fyodor-run/c23/fyodor-backend.exe'
$env:FYODOR_TRAIN_BIN = 'E:/fyodor-run/c23/fyodor-train.exe'
Set-Location frontend
npm run desktop:dev
```

Only select a trusted, absolute library path. Keep its matching GGML libraries adjacent. Use the desktop engine selector and greedy text generation. Page sizes 16, 32 and 64 opt into the new CPU attention path. Zero selects standard attention. On startup `companion.c` checks struct size, ABI, the shared decode ABI and capabilities. A missing or incompatible library leaves native operations available. Explicit companion requests fail visibly when unavailable. The backend owns tokenization, output validation, stop handling and cancellation. The companion opens the file-backed weights and owns one context per request. The native and companion views both map the original file. There is no full private tensor copy or process per token. Context creation and model loading can still take time.

## Path through the fork

1. `src/models/gemma4.cpp` builds the model. `llama-kv-cache.cpp` and `llama-kv-cache-iswa.cpp` manage the physical KV cells, local/global windows, absolute positions and masks.
2. `llama-graph.cpp::build_attn_mha` selects the custom path for eligible CPU single-token attention with FP16 K, V and mask. Multi-token prefill retains the upstream graph. The cache adapter emits a compact list of nonempty physical blocks and the corresponding mask values on each replay. It does not copy the KV history.
3. Two `ggml_custom_4d` nodes use the existing `GGML_OP_CUSTOM` contract. The GGML CPU dispatcher runs the index builder and then a head-parallel callback in `src/fyodor-attention.inc`. The callback passes strides, scale and page IDs to `fy_decode_attention`. Mapped block addresses are read directly with online softmax. The fork retains upstream physical storage. It does not yet use the native pool for allocation, copy-on-write or branching.
4. The upstream CUDA dispatcher in `ggml/src/ggml-cuda/ggml-cuda.cu` has no new custom kernel. Offloaded attention and unsupported layouts use upstream operations. Paged trial verification checks dispatch counters and rejects complete fallback. The companion checks counter progress per decode step. The counter is process-wide and is intended for a single active sequence.
5. The optional ABI entry point in `src/fyodor-companion.inc` delivers logits to the native callback. The matched trial driver instead uses the same deterministic argmax on all controls.

C++ remains in llama.cpp model builders, GGML CPU scheduling and kernels, graph construction, tokenizer, cache ownership, sampling, the two adapters and upstream accelerated backends. The matched build omits the optional common library, tools, examples and servers. All llama.cpp and GGML code remains subject to its upstream [MIT license](https://github.com/ggml-org/llama.cpp/blob/0c4e8c850d34eaa7e6db4760ed764a3ade667f28/LICENSE). Keep that license and applicable third-party notices with redistributed libraries.

## Refresh upstream

Keep the working pair for comparison. Fetch the proposed upstream SHA in a separate full-history clone, review upstream licensing and the model, cache, mask and dispatch changes, and create a new local branch at that SHA. Run `git apply --check` against the absolute path to `fyodor.patch`. Port the edits manually where the contracts changed. In the new disposable clone, use `git add -N` for newly introduced files and `git diff --binary HEAD` to export the full patch as UTF-8 with LF endings. Review all hunks, update the base and patch hash in `manifest.json`, and increment ABI versions if the layouts or semantics changed. Use a fresh build root and a separate clean control, then rerun pair tests, the fixture with paths off and on, streaming recovery and the hardware protocol. Keep previous measurements tied to their original revisions.
