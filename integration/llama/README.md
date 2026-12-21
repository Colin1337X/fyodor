# Matched llama.cpp integration

[Revision manifest](manifest.json) · [Local fork patch](fyodor.patch) · [Execution log](../../docs/DECODE_EXECUTION.md)

## Bundled Taffy engine

Select **Taffy** for text generation with the patched llama.cpp engine and Fyodor’s C attention adapter. The installed backend finds the library in its adjacent `taffy` directory. Taffy is the public name for the former `llama-fyodor` engine. The C entry point `llama_fyodor_companion_v1` stays unchanged so compatible older builds can still load.

For example, to use two CPU threads, a prompt batch of 128 and an 8-bit cache, run

```sh
fyodor chat --engine taffy --device cpu --model model.gguf --prompt "Hello" --threads 2 --batch 128 --kv-type q8_0
```

Taffy supports `f16` (default), `f32`, `q8_0` and `q4_0` for both keys and values. The quantized formats require flash attention and head widths divisible by 32. Their reported cache footprint includes any per-layer rotation matrices. The pinned upstream engine stores `f32` caches in full precision and casts them to FP16 for flash attention. Fyodor’s optional paged attention adapter requires CPU execution and `f16`.

For `POST /api/v1/generate`, set `engine` to `taffy` and supply the desired controls alongside the loaded model ID and prompt.

| CLI | JSON field | Values |
| --- | --- | --- |
| `--kv-type` | `kv_type` | `f16`, `f32`, `q8_0`, `q4_0` |
| `--threads` | `taffy_threads` | 1–512 workers for prefill and decode |
| `--batch` | `taffy_batch` | 1–8192 prompt tokens per batch, default 512 |
| `--gpu-ffn-layers` | `gpu_ffn_layers` | 0 to the model depth on supported dense models |

The host handles sampling, including temperature, top-k, top-p, seed and penalties. Draft or MTP verification, projected media tokens and TurboQuant use the native nya path. Omit Taffy-specific thread and batch settings for those requests. Check the returned execution metrics and fallback reason to see which engine ran.

The [Windows](../../scripts/installer/README.md) and [Linux](../../scripts/source-install/README.md) source installers check the GPU before compiling. A working NVIDIA driver, one GPU with an unambiguous NVML memory reading, and a compatible CUDA 12 or 13 toolkit enable the additional CUDA split module. The CPU engine remains installed. macOS uses the CPU engine.

To build just the Taffy directory, run these commands from the source root with Node.js 22.12+, Git, CMake 3.25+, a C17 and C++17 toolchain, and Make or Ninja. Windows uses x64 MinGW-w64 with `gcc.exe`, `g++.exe` and `mingw32-make.exe` on PATH. A Windows CUDA build also needs Ninja and an x64 MSVC developer shell with the Windows SDK. Windows Setup initializes the developer environment for you.

```sh
node integration/llama/build_taffy.mjs --probe --gpu auto
node integration/llama/build_taffy.mjs --output build/taffy --jobs 2 --gpu auto
```

The script verifies the [upstream archive](https://codeload.github.com/ggml-org/llama.cpp/tar.gz/0c4e8c850d34eaa7e6db4760ed764a3ade667f28) and the reviewed patch before compiling in a private temporary directory. For offline builds set `FYODOR_TAFFY_ARCHIVE` to a local copy of the archive. Its SHA-256 is `264c8b3ddd9af1faf55fd02141b9df6c9b9fd2a7548faf319a76a83733a8676d`. When updating upstream, review the new archive and update both the manifest and the independent archive pin in `build_taffy.mjs`.

Use `--portable` for redistribution. On x64 it explicitly disables GGML’s default AVX, AVX2 and related compiler settings. Omit the flag for CPU tuning on the current device. The library links GGML and Fyodor decode statically. Keep the generated `LICENSE.txt` with `taffy.dll` on Windows, `libtaffy.so` on Linux or `libtaffy.dylib` on macOS. The CUDA module is specific to the detected compute capability. For a generic CPU distribution use `--portable --gpu cpu`.

### CUDA setup

The probe reads the GPU compute capability from `nvidia-smi`, checks `nvcc --list-gpu-code` for an exact target and verifies development headers and tools. It reports the reason if automatic selection falls back to CPU. Set `CUDA_PATH` to the toolkit root for a nonstandard installation. The VRAM check requires a single NVIDIA GPU with `CUDA_VISIBLE_DEVICES` unset. Install NVRTC and cuBLAS along with nvcc. On Windows, use `FYODOR_TAFFY_CUDA_RUNTIME_DIR` for a separate directory of trusted matching cuBLAS, cuBLASLt and CUDA runtime DLLs. `NYA_NVRTC_INCLUDE_DIR` can point to a separate directory containing `nvrtc.h`.

Use `--gpu cuda` to require a compatible GPU and toolkit, or `--gpu cpu` to skip detection. The probe only reports the selection. A required CUDA build fails if unsupported. After compilation starts, a failed CUDA build stops the install so that you can inspect the diagnostics or explicitly retry with CPU. Use a fresh output directory when changing the selected GPU or toolkit.

Keep `taffy-cuda.dll` with all three matching NVIDIA DLLs on Windows. On Linux, keep `libtaffy-cuda.so` beside `libtaffy.so` and leave the CUDA runtime installed. Both builds require a CUDA-enabled native Fyodor backend for live memory checks. The installed backend discovers the modules in its adjacent `taffy` directory. A custom `FYODOR_TAFFY_LIBRARY` or legacy `FYODOR_LLAMA_LIBRARY` override takes priority.

### Run a split

In Models, choose Taffy and enable CUDA split for the next launch. Restart Fyodor and load the GGUF using CPU for the native provider. With a compatible dense model, attention and the KV cache run on the GPU and feed-forward weights start on the CPU. For a server, set `FYODOR_SPLIT=host-ffn` before launch, or use a positive number of final transformer layers. Explicit settings override the desktop preference. A saved preference can fall back to CPU. An explicit CUDA request reports an error if unavailable.

With `host-ffn`, use `--gpu-ffn-layers N` to place the gate, up and down projections of the final N blocks on the GPU. A numeric split already places those projections with their blocks. To keep attention and KV on CPU while offloading just those projections, leave `FYODOR_SPLIT` unset and pass `--gpu-ffn-layers N` without a `--device` argument.

```sh
fyodor doctor
fyodor chat --engine taffy --device cuda --model model.gguf --prompt "Hello"
fyodor chat --engine taffy --device host-ffn --gpu-ffn-layers 2 --kv-type q8_0 --model model.gguf --prompt "Hello"
node backend/tests/taffy_bundle.mjs /path/to/backend /path/to/dense.gguf --require-cuda
```

`GET /api/v1/capabilities` reports `taffy_split` for availability and `taffy_split_active` for the current process. For a completed generation, check `metrics.execution`, `metrics.device_weights_bytes` and `metrics.device_kv_bytes`. Only a supported model with enough free RAM and VRAM can run a split.

### Test the companion ABI

The [request extension](../../backend/decode/fyodor_companion.h) requires the `FY_COMPANION_OPTIONS` capability. Pass the extended request size only when the module advertises it. An original v1 request retains its environment-driven placement and FP16 cache.

Run the direct test with a TinyLlama 1.1B GGUF (22 layers, 32,000 tokens) and unset `FYODOR_SPLIT`, `FYODOR_LLAMA_PAGE_SIZE` and `FYODOR_UBATCH`. This Windows example uses MinGW-w64.

```powershell
gcc -std=c17 -O2 -Ibackend/decode integration/llama/tests/taffy_options.c -o taffy-options.exe
.\taffy-options.exe (Resolve-Path build/taffy/taffy.dll).Path .tools/tinyllama-q4_k_m.gguf
.\taffy-options.exe (Resolve-Path build/taffy/taffy-cuda.dll).Path .tools/tinyllama-q4_k_m.gguf --cuda
```

The CPU test checks legacy requests, batched prefill, all four cache sizes, logits and invalid options. The CUDA test also checks one offloaded FFN with host KV and then the same FFN with GPU attention and device KV.

## Research and benchmark builds

The [four-model parity test](../../docs/FOUR_MODEL_PARITY.md) builds the same MTP driver against [upstream CUDA libraries](stock/README.md) and the [optimized CPU backend](zen/README.md). The audit checks raw tokens and commit groups before it compares rates.

For CUDA attention with host feed-forward weights or a GPU layer suffix, see the [64K benchmark and desktop instructions](../../docs/SPLIT_64K.md). The recorded benchmark used FP16 flash attention and the CUDA module. Reproducing historical results requires the patch revision recorded with those measurements.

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

Only select a trusted, absolute library path. Keep its matching GGML libraries adjacent when using a dynamically linked development build. Page sizes 16, 32 and 64 opt into CPU paged attention with FP16 KV. Zero selects standard attention. On startup `companion.c` checks struct size, ABI, the shared decode ABI and capabilities. A missing or incompatible library leaves native operations available. The backend owns tokenization, sampling, output validation, stop handling and cancellation. The companion owns one context per request. CPU execution maps the original file. CUDA placement loads weights into separate host and device buffers. Model loading and context creation can take time.

## Path through the fork

1. `src/models/gemma4.cpp` builds the model. `llama-kv-cache.cpp` and `llama-kv-cache-iswa.cpp` manage the physical KV cells, local/global windows, absolute positions and masks.
2. `llama-graph.cpp::build_attn_mha` selects the custom path for eligible CPU single-token attention with FP16 K, V and mask. Multi-token prefill retains the upstream graph. The cache adapter emits a compact list of nonempty physical blocks and the corresponding mask values on each replay. It does not copy the KV history.
3. Two `ggml_custom_4d` nodes use the existing `GGML_OP_CUSTOM` contract. The GGML CPU dispatcher runs the index builder and then a head-parallel callback in `src/fyodor-attention.inc`. The callback passes strides, scale and page IDs to `fy_decode_attention`. Mapped block addresses are read directly with online softmax. The fork retains upstream physical storage. It does not yet use the native pool for allocation, copy-on-write or branching.
4. The upstream CUDA dispatcher in `ggml/src/ggml-cuda/ggml-cuda.cu` has no new custom kernel. Offloaded attention and unsupported layouts use upstream operations. Paged trial verification checks dispatch counters and rejects complete fallback. The companion checks counter progress per decode step. The counter is process-wide and is intended for a single active sequence.
5. The optional ABI entry point in `src/fyodor-companion.inc` delivers logits to the native callback. The matched trial driver instead uses the same deterministic argmax on all controls.

C++ remains in llama.cpp model builders, GGML CPU scheduling and kernels, graph construction, tokenizer, cache ownership, sampling, the two adapters and upstream accelerated backends. The matched build omits the optional common library, tools, examples and servers. All llama.cpp and GGML code remains subject to its upstream [MIT license](https://github.com/ggml-org/llama.cpp/blob/0c4e8c850d34eaa7e6db4760ed764a3ade667f28/LICENSE). Keep that license and applicable third-party notices with redistributed libraries.

## Refresh upstream

Keep the working pair for comparison. Fetch the proposed upstream SHA in a separate full-history clone, review upstream licensing and the model, cache, mask and dispatch changes, and create a new local branch at that SHA. Run `git apply --check` against the absolute path to `fyodor.patch`. Port the edits manually where the contracts changed. In the new disposable clone, use `git add -N` for newly introduced files and `git diff --binary HEAD` to export the full patch as UTF-8 with LF endings. Review all hunks, update the base and patch hash in `manifest.json`, and increment ABI versions if the layouts or semantics changed. Use a fresh build root and a separate clean control, then rerun pair tests, the fixture with paths off and on, streaming recovery and the hardware protocol. Keep previous measurements tied to their original revisions.
