# Fyodor backend / nya 0.3

See [Native Fyodor training](training/README.md) and [QLoRA](training/QLORA.md) for the built-in trainer, [command-line workflows](RESOURCE_CLIENT.md) for the unified launcher and [the TUI](TUI.md) for the interactive workspace and training monitor.

September 11 optimization checkpoint: [F32 matrix dispatch and validation](benchmarks/STAGE3.md).
September 12 continuation: [persistent decode graphs and validation](benchmarks/STAGE4.md).
Previous pass: [F32 fusion, cache diagnostics and a rejected F16 experiment](benchmarks/STAGE5.md).
Optional C++ extension: [removable CUTLASS prefill adapter](../CUDA/cutlass/README.md).
Previous measurements: [CUTLASS validation and matched F32 llama.cpp comparison](benchmarks/STAGE6.md).
Previous measurements: [query-tiled prefill attention and validation](benchmarks/STAGE7.md).
Previous pass: [fused weight decode/transpose and validation](benchmarks/STAGE8.md).
Current pass: [partitioned CUDA decode attention and validation](benchmarks/STAGE9.md).
The performance goal remains open; current measurements do not establish a win
over llama.cpp under equivalent workloads.

Fyodor's backend is an independent C model engine with an authenticated HTTP server. The desktop frontend talks directly to this process; Tauri only needs to launch it, read its readiness line, and manage its lifetime. The engine library can also be used without opening a socket.

The default build uses C17, libc, and native operating-system APIs. C23 is selectable. Vulkan is an independent **C** provider. CUDA implementation lives entirely in the repository's **`/CUDA` directory**, with a C host adapter and CUDA device kernels compiled through NVRTC at runtime. CPU/Vulkan builds need no CUDA SDK, `nvcc`, C++ compiler, or CUDA directory. Even `NYA_ENABLE_CUDA=ON` falls back to a CPU/Vulkan build when `/CUDA` or its required headers are absent.

Inference and training run natively. The optional `agent` and `neutrino` commands use Node.js 22 or newer. To omit both launchers and their scripts, configure with `cmake -S . -B build-native -DNYA_ENABLE_COMPANIONS=OFF`. CMake runs CLI routing, store recovery and learning-rate tests directly. When Node is available, CTest also checks themes, resource access, terminal workflows, evaluation and stopping, plus CUDA batch training and QLoRA resume on CUDA builds. See [workbench packaging](../docs/WORKBENCH.md#local-build) for the corresponding package option.

CUDA prefill can additionally use **optional, dynamically loaded cuBLAS F32
GEMM** for batches of at least 32 tokens. This is a matrix primitive inside
Fyodor's own resident transformer execution, not another model engine. Compressed
weights expand into one bounded, reused matrix scratch buffer on device; model
weights, KV and activations remain resident. Small batches, missing libraries
and insufficient optional scratch retain Fyodor's native quantized kernels.
For cuBLAS, compressed weights decode directly into column-major scratch using
a padded shared-memory transpose tile. This selects non-transposed GEMM without
an additional pass, allocation, or host transfer. F32 weights bypass expansion;
CUTLASS retains its original operand layout. `NYA_CUDA_BLAS_TRANSPOSE=0` restores
the earlier row-major expansion for comparison or device-specific tuning.
Training/autograd is independent and unchanged. No cuBLAS SDK headers/import
library, C++ host compiler, or mandatory vendor math dependency is introduced.

Native CUDA prefill attention groups eight queries around a shared 32-key K/V
tile for 64- and 128-wide heads and batches of at least eight. A padded,
transposed K tile avoids shared-memory bank conflicts; F32 online softmax
combines tiles without materializing prompt-wide score rows. Causal/window
masks apply separately to every query, including partial batches and shared KV.
Decode, other head widths and `NYA_CUDA_REFERENCE=1` retain their existing
attention paths. If every layer qualifies, score scratch holds at most seven
fallback queries instead of the full prefill batch. The benchmark JSON field
`tiled_attention_calls` reports actual dispatches; no layer transfers or extra
synchronizations are introduced. This kernel is part of removable `/CUDA` and
works with native, cuBLAS or CUTLASS matrix dispatch.

`NYA_CUDA_BLAS=0` disables cuBLAS. With the optional CUTLASS adapter also disabled,
this forces native CUDA matrices. `NYA_CUDA_BLAS_LIBRARY` selects
an explicit shared library; otherwise Windows searches next to the executable
and under `CUDA_PATH`, and Unix uses its shared-library loader. Windows requires
the matching cuBLASLt DLL beside cuBLAS. `NYA_CUDA_BLAS_SCRATCH_MIB=1..64` limits
matrix expansion (default 64 MiB maximum); the planner normally allocates only
the largest transformer projection needed. A separate 4 MiB workspace is owned
and accounted by Fyodor. Allocation occurs at admission, never per layer.
The library may have additional internal/driver overhead; process/device
telemetry is needed for total physical memory usage.

Benchmark JSON now records `kv_type`, `prefill_implementation`,
`external_matmul_bytes` (already included in scratch), and per-workload
`external_matmul_calls`. `kernel_launches` counts Fyodor's explicit launches;
opaque library calls are reported separately because one call can launch
multiple vendor kernels. F32 KV remains the only implemented cache precision.
Optional [ROCm](../rocm/README.md) and [MLX](../mlx/README.md) C adapters now
provide matrix-vector and batched matrix multiplication. These are initial
**host-graph assisted** providers, reported as `gpu-assisted`, with persistent
F32 weight caches. They do not yet provide CUDA-style resident transformers.
Their C ABI, numerical layout, failure and fallback tests use explicit test
libraries on the current NVIDIA Windows machine. AMD/Apple hardware tests skip
when unavailable; no ROCm/MLX hardware throughput or parity claim is made.

### Optional ROCm and MLX providers

`NYA_ENABLE_ROCM=ON` and `NYA_ENABLE_MLX=ON` compile the C loaders when `/rocm`
and `/mlx` exist (default ON). No vendor headers, import libraries, C++ compiler
or GPU runtime is needed to build or run CPU/CUDA/Vulkan. Deleting either
directory disables only that provider. A missing runtime or failed 2x2 matrix
probe declines selection before the native API changes the active provider.
Runtime errors log to stderr, deactivate the failed adapter and let the caller
recompute the failed matrix with the portable CPU path.

| Provider | Runtime library | Selection | Implementation |
|---|---|---|---|
| ROCm | HIP + rocBLAS | `NYA_COMPUTE=rocm` / `-b rocm` | F32 SGEMM, explicit stream, persistent X/Y buffers |
| MLX | MLX C (`mlxc`) with a GPU backend | `NYA_COMPUTE=mlx` / `-b mlx` | F32 arrays, explicit GPU matmul and CPU result copy |

Both accept F32, F16, BF16, Q4_0, Q8_0, Q4_K and Q6_K. Quantized weights are
expanded using Fyodor's C decoder on a cache miss; this uses more accelerator
memory than compressed CUDA weights. An LRU cache is bounded by available
memory minus a reserve (10%, at least 256 MiB), optionally capped with
`NYA_ROCM_CACHE_MIB` or `NYA_MLX_CACHE_MIB`. The budget admits scratch before
weights. A matrix larger than the budget deactivates the adapter and selects
CPU fallback; there is no layer-offload planner for these providers yet.

Dense LLaMA/Gemma prefill uses the existing host graph in tiles (default 32,
`NYA_CPU_BATCH=1..512` also controls this shared host path). Each projection
dispatches a real matrix-matrix operation. Norm, RoPE, attention, residuals,
activations, logits control and KV remain on the host; every projection returns
a synchronized host result. Decode uses the same adapter with batch one.
Shared KV and speculative state remain owned by Fyodor; training/autograd
continues independently on CPU. Future residency must replace these transfers
at graph level before either provider can claim CUDA-like performance.

Benchmark and native API examples (use an available GPU runtime):

```sh
fyodor-bench -m model.gguf -b rocm -p 512 -n 128 -r 5 --warmup 2 --json
fyodor-bench -m model.gguf -b mlx -p 512 -n 128 -r 5 --warmup 2 --json
curl -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"model_id":1,"compute":"rocm"}' http://127.0.0.1:PORT/api/v1/model/compute
```

`GET /api/v1/runtime` includes `compiled.rocm` and `compiled.mlx`; these describe
compiled loaders, not detected hardware. The frontend exposes both choices and
shows initialization errors from the API. Benchmark `prefill_implementation`
identifies `rocblas-f32` / `mlx-f32`. `device_memory_after` reports retained
resources after measured work; warmup may populate these caches. Transfer
counters are logical API uploads/downloads, not physical PCIe transactions
(especially on unified memory). Vendor allocator/workspace overhead and MLX
temporary array memory are not fully captured; use device telemetry for totals.

### C++ policy and directory independence

[CPP.MD](CPP.MD) governs optional C++. The core, providers' public interfaces,
dispatch and fallback remain C17/C23. These ROCm/MLX adapters introduce no C++
source. The root `optcpp` directory contains removable experimental kernels.
CUDA-specific vendor integration lives in `/CUDA`.

```sh
cmake --build build --target verify-without-rocm
cmake --build build --target verify-without-mlx
cmake --build build --target verify-without-optcpp
cmake --build build --target verify-without-cuda
cmake --build build --target verify-without-vulkan
cmake --build build --target verify-cpu-only
cmake --build build --target verify-without-cutlass
```

These targets build fresh source copies with warnings treated as errors and run
the applicable CTest suite. Individual removal targets retain the other
providers. The CPU-only target leaves all accelerator directories and root
`optcpp` out of the copy. The ROCm, MLX, optcpp and non-C targets also record
CPU pp8/tg8 before/after JSON. The default tiny generated model is a smoke
benchmark. Set `-DNYA_VERIFY_MODEL=/absolute/model.gguf` to compare a real model.

In C, `nya_compute_backend_known` recognizes provider names, and
`nya_compute_backend_compiled` reports which factories are in the binary.
`nya_compute_backend_features` reports compiled inference operations without
opening a device. Call `nya_compute_create_for_status` to open a context and
distinguish an unknown name, omitted provider, or runtime initialization
failure. An open context can still decline a given operation based on the
model, shape, storage type, device or runtime options.

`CUDA/cutlass` is a separately removable exception to the C-only host core: its
C++/CUDA code builds an optional shared library behind a C ABI. Ordinary builds
remain valid without that directory, CUTLASS headers, `nvcc`, or its library.
An available bridge accelerates eligible prefill when cuBLAS is unavailable.
`NYA_CUDA_CUTLASS=1` forces the 3xTF32 prefill path for comparison;
`NYA_CUDA_CUTLASS_LIBRARY` chooses a prebuilt library. The initial kernel passed
TinyLlama logits and quantized parity but was slower than cuBLAS on this hardware,
so automatic selection keeps cuBLAS first. The tuned kernel improved native
prefill by about 60% in the recorded contended TinyLlama workload. Read the linked adapter README for the
pinned source, standalone build, precision policy and fallback behavior.

## What works

| Capability | Default C build | Vulkan build |
|---|---|---|
| GGUF v2/v3 container inspection | Yes | Yes |
| SafeTensors container inspection | Yes | Yes |
| ONNX protobuf envelope inspection | Yes | Yes |
| Dense LLaMA and Gemma 4 GGUF text generation | F32, F16, BF16, Q4_0, Q5_0, Q8_0, Q4_K, Q6_K kernels | Same CPU kernels, optional F32 matrix-vector dispatch to Vulkan |
| Gemma 4 PLE, shared KV, dense/shared + routed MoE blocks | Native C; exact tensor shapes required | Same architecture support |
| Ordinary draft and Gemma 4 MTP speculative decoding | Target verification and rejection sampling | Optional batched verification on supported resident targets |
| Gemma 4 Unified image/audio projection | Native `gemma4uv` / `gemma4ua` GGUF projectors | Optional F32 matrix-vector acceleration |
| Projected multimodal prompt embeddings | C generation API; local image-block attention | Same; HTTP generation integration pending |
| Autograd, LoRA/full-weight SFT/CPT/DPO, random-weight pretraining | C library and `fyodor-train` with dense LLaMA/Gemma 4 training | [Native Fyodor](training/README.md) on CPU or CUDA, [QLoRA](training/QLORA.md) on CUDA |
| Generic ONNX graph execution | Optional external adapter, disabled by default | Same independent option |
| Native REST plus OpenAI/Anthropic text compatibility | Native streaming and cancellation, complete-response compatibility adapters | Same |

Inspection and execution are separate capabilities. A valid model file can be loaded for inspection even when its architecture or quantization cannot execute. Check `generation_supported`, `draft_supported`, `inference_supported`, `generation_error`, and `execution_error` in model responses. `inference_supported` describes named-tensor execution through a native projector or the optional ONNX adapter. An MTP assistant is draft-only; load its target separately.

The LLaMA path requires the `llama` architecture/tokenizer pair, dense blocks, full even-sized head RoPE dimensions, and unscaled RoPE. The Gemma path recognizes `gemma4` and `gemma4-assistant` with the `gemma4` tokenizer. It implements per-layer head sizes, local/global attention, split-half RoPE and frequency factors, head normalization, GELU, post-branch norms, PLE, shared KV, and routed experts. Gemma tokenization uses explicit pair-ranked BPE, atomic special pieces, newline boundaries, suppressed IDs, and model stop tokens. Native generation accepts caller-formatted prompts. The compatibility adapters use a bounded text template described below; they do not execute arbitrary GGUF Jinja templates.

**Scope still in progress:** original Gemma 4 vision/audio encoder towers, DiffusionGemma's encoder/denoising decoder and scheduler, clustered MTP output acceleration, and MoE/MTP/multimodal training graphs. These are not enabled just because a container carries a familiar architecture label. DiffusionGemma is a separate execution graph, not an alias for autoregressive Gemma. Qwen, LLaMA 3's different tokenizer, and arbitrary GGML quantizations remain outside the validated native graph set.

## Build

Requirements: CMake 3.25+, a C17 compiler, and the platform development headers/libraries. GCC/Clang and MSVC use separate warning flags. C17 is the portable baseline; selecting C23 requires a compiler that supports that mode. A 64-bit build is strongly recommended for model files.

Run from the repository root:

```sh
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu --config Release --parallel
ctest --test-dir build-cpu -C Release --output-on-failure
```

The backend can also be configured directly:

```sh
cmake -S backend -B build-backend -DCMAKE_BUILD_TYPE=Release
cmake --build build-backend --config Release --parallel
ctest --test-dir build-backend -C Release --output-on-failure
```

Single-configuration generators place `fyodor-backend` (or `fyodor-backend.exe`) in the build directory. Visual Studio places it under `Release/`. Both builds produce a reusable `nya-engine` static library and a separate `nya-server` static library. No network download happens in the default build.

| CMake option | Default | Purpose |
|---|---|---|
| `NYA_C_STANDARD` | `17` | Select `17` or `23`; extensions remain disabled |
| `NYA_ENABLE_VULKAN` | `OFF` | Compile the C Vulkan provider |
| `NYA_ENABLE_CUDA` | `OFF` | Compile the optional C driver/NVRTC adapter when `/CUDA` and CUDA/NVRTC headers are available |
| `NYA_ENABLE_ONNXRUNTIME` | `OFF` | Compile the optional ONNX Runtime C API adapter |
| `NYA_FETCH_ONNXRUNTIME` | `OFF` | Explicitly permit the pinned SDK download |
| `NYA_ONNXRUNTIME_ROOT` | empty | Existing extracted SDK or NuGet package |
| `NYA_WARNINGS_AS_ERRORS` | `OFF` | Use `-Werror` or `/WX` |
| `NYA_ENABLE_IPO` | `OFF` | Enable link-time optimization after a toolchain check |
| `NYA_ENABLE_SANITIZERS` | `OFF` | AddressSanitizer + UBSan; configure probes compiler/runtime support, including LLVM-MinGW on Windows |
| `BUILD_TESTING` | `ON` | Build C regression programs and register CTest tests |

Release uses the compiler's optimization defaults. The project deliberately does not enable fast-math or host-specific instruction sets: finite-value checks and portable binaries matter. IPO is available explicitly after correctness validation.

### Vulkan, independently from CUDA

Install a Vulkan SDK with headers version 1.3 or newer and a Vulkan loader/driver. The compute pipeline itself targets Vulkan 1.0 and needs no optional arithmetic features. CMake uses `Vulkan::Vulkan`; it does not probe or enable the CUDA language.

```sh
cmake -S . -B build-vulkan -DNYA_ENABLE_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-vulkan --config Release --parallel
ctest --test-dir build-vulkan -C Release --output-on-failure
```

Set `VULKAN_SDK` or provide `Vulkan_INCLUDE_DIR` and `Vulkan_LIBRARY` to guide
CMake discovery. When the source directory or Vulkan 1.3 development files are
absent, the build retains the other providers. Vulkan-enabled executables
require the Vulkan loader at process startup. Once started, a missing usable
device falls back to CPU.

Vulkan execution is opt-in at runtime. Set the environment variable **before loading models**:

```powershell
$env:NYA_COMPUTE = 'vulkan'
.\build-vulkan\fyodor-backend.exe --port 0
```

```sh
NYA_COMPUTE=vulkan ./build-vulkan/fyodor-backend --port 0
```

An unset variable, `NYA_COMPUTE=cpu`, or an unrecognized value selects CPU. A CPU-only executable also stays on CPU if the variable requests Vulkan. This permits the same launcher configuration across both builds.

The Vulkan provider accelerates row-major F32 matrix-vector products. One workgroup computes each row using 64 lanes and shared-memory reduction. Each immutable weight matrix is uploaded once through a staging buffer into device-local storage; input/output mappings and command resources are reused. A model caches at most 256 matrices and 512 MiB of weight payload. Individual buffer/dispatch limits are checked against the selected device. Oversized operations, other tensor types, unsupported memory layouts, and allocation/driver failures use the existing CPU kernel. Device errors disable further GPU commands for that context.

This is a bounded initial compute provider, not full GPU inference: attention, normalization, activation functions, embeddings, and quantized kernels remain on CPU. Per-operation synchronization and transfers can make small models slower. No universal speedup is claimed. Floating-point reduction order differs from CPU, so sampled output need not be bit-identical across devices.

`vulkan/matvec_spv.h` contains the SPIR-V and the complete shader source in a comment, together with its regeneration command. Ordinary builds compile C and need no shader compiler. GPU API types remain confined to `vulkan/vulkan.c`; the core only sees the opaque handle in `include/compute.h`.

### CUDA in a removable directory

`/CUDA/cuda.c` loads the CUDA driver and NVRTC dynamically through their C APIs. `/CUDA/matvec.cu` contains the GPU kernels. CMake embeds the kernel source; NVRTC compiles PTX for an architecture supported by both the compiler and the selected GPU. No `nvcc` or host C++ compiler is required.

```sh
cmake -S . -B build-cuda -DNYA_ENABLE_CUDA=ON
cmake --build build-cuda --parallel
ctest --test-dir build-cuda --output-on-failure
```

Headers are found through `CUDA_PATH`/`CUDA_HOME` or explicit `NYA_CUDA_INCLUDE_DIR` (contains `cuda.h`) and `NYA_NVRTC_INCLUDE_DIR` (contains `nvrtc.h`). Runtime selection is `NYA_COMPUTE=cuda`. Set `NYA_CUDA_NVRTC` to an absolute NVRTC library path, or configure `NYA_CUDA_NVRTC_LIBRARY`; Windows also searches the indicated `CUDA_PATH`, while Linux can use its system library loader. Keep the matching NVRTC builtins library beside NVRTC. NVIDIA libraries are external dependencies and are not bundled in source. `NYA_CUDA_DEBUG=1` prints compilation/fallback diagnostics to stderr.

The experimental resident `NYA_CUDA_INTERLEAVED_REUSE=1` option converts four
activation vectors to aligned float4 input for Q4_K/Q6_K verification projections.
It requires `NYA_ENABLE_INTERLEAVED_REUSE=ON` and the optional source under
`optcpp/matvec`; both switches default off. Scratch storage is budgeted before
admission and other batch sizes retain existing dispatch. See the [correctness,
memory and performance evidence](benchmarks/interleaved-reuse-20261114/README.md).
Microbenchmark gains are not accepted whole-model decode scores.

`NYA_CUDA_INTERLEAVED_TWO=1` independently enables aligned float2 inputs for
two-token Q6_K projections when built with `NYA_ENABLE_INTERLEAVED_TWO=ON`.
Both switches default off. Q4_K retains its existing dispatch because the
batch-two experiment did not show a consistent benefit. The two paths share
budgeted scratch when enabled together; missing optional source or functions
retain the existing kernels. See the [batch-two validation](benchmarks/interleaved-two-20261114/README.md).

The experimental `NYA_CUDA_ASSISTED_FFN=1` option keeps MTP assistant gate/up
intermediates on device through the gated feed-forward chain. It defaults off,
uses existing native CUDA kernels behind a plain C descriptor, and retains full
caller recomputation when unavailable. See the [validation and diagnostic
contract](benchmarks/assisted-ffn-20261114/README.md). This does not make the whole
assistant resident.

CUDA supports F32, F16, BF16, Q4_0, Q8_0, Q4_K and Q6_K projections. Dense LLaMA and dense Gemma 4 (including shared KV) now use persistent device execution plans: compressed weights, activations, Q/K/V, attention/FFN scratch, KV and logits remain on the GPU. Prefill uses custom F32 64×64 tiled GEMM (32×32 for small shapes) in chunks of up to 512 tokens (`NYA_CUDA_BATCH=1..512`, reduced when the memory budget requires it); decode uses format-specialized warp reductions and reusable CUDA executable graphs. Only final logits return to the CPU. `NYA_CUDA_REFERENCE=1` selects the generic matvec kernel and disables fused multiply-add; normal mode permits FMA without enabling unsafe fast-math. `NYA_CUDA_GRAPHS=0` disables graph submission for diagnosis.

Single-token non-Gemma decode fuses matching Q4_K gate/up projections and SiLU into one kernel, sharing activation reads while retaining each dot's accumulation order. Packed scale/minimum metadata is loaded as aligned 32-bit words and extracted with constant shifts; weight and activation precision are unchanged. The standalone Q4_K decode dot kernels use the same metadata loads. Q4_K/Q6_K decode scales use direct two-byte-aligned FP16 loads; the generic byte-based helper and reference-math conversion are retained. The fused gate/up block loop uses eight-way compiler unrolling while retaining each accumulation sequence. Other formats, batched execution and reference mode retain separate kernels. `NYA_CUDA_GATE_UP=0` disables this optimization for comparison; the selection is fixed when the execution plan is created. No extra buffers or host transfers are introduced.

Decode retains at most two graphs per resident session and replays them without
recapturing on each token. For 64/128-wide heads after 256 cached tokens,
four blocks divide each head's context and a second kernel combines their F32
softmax numerators and denominators. Windows of at most 256 tokens retain the
ordinary kernel. `NYA_CUDA_SPLIT_ATTENTION=0` retains ordinary attention at every
length. The extra persistent buffer is `4 * heads * (head_width + 2)` floats
for the largest eligible layer (33 KiB for TinyLlama), included in scratch
accounting and admission. Prefill and other head widths retain their existing
kernels. A stream-ordered device packet supplies token ID and position;
key RoPE also writes the indexed K/V cache. Reset and batched prefill preserve
both executable graphs while replacing the valid prefix. Each request owns two
temporary K/V vectors plus eight bytes of metadata. Benchmark JSON reports
`graph_captures` and `graph_replays`; warmed decode should have zero captures
unless it crosses into a topology that has not yet been captured.
For single-token states of at most 256 elements, residual addition and the
following FFN RMSNorm share one F32 kernel; larger states and prefill retain
the separate kernels following paired measurements. An explicit
library cache-snapshot API supports bounded diagnostics; normal inference makes
no additional cache transfers. KV remains F32: the F16 prototype failed the
existing real-model parity bounds and was removed, with its evidence archived.

The old 8 GiB ceiling is removed. A plan checks all weights plus complete KV/scratch against available VRAM, retaining a reserve of at least 256 MiB or 10% of free memory. `NYA_CUDA_MEMORY_MIB` sets an additional upper bound. A graph is admitted as a whole. If it cannot fit, the request uses CPU reference execution; automatic layer offload is not implemented. The 2048 cached-tensor entry limit remains. Failed execution invalidates the device prefix and replays accepted token IDs into the CPU cache before continuing. `NYA_CUDA_FAIL_AFTER=N` injects a failure for recovery tests.

Resident lowering currently excludes PLE, routed experts, MTP's borrowed target KV, and multimodal attention overlays. These features retain their existing implementations. Vulkan still accelerates only F32 matvec. GPU training uses a separate native CUDA graph.

CUDA and Vulkan can be compiled together and selected independently. CUDA uses its own stream and balances primary-context retain/release and push/pop calls; it does not reset another user's device context. All CUDA headers, dynamic loading, device allocation, source embedding and kernels are confined to `/CUDA`. The backend retains only the optional generic dispatch boundary.

### Prove the CUDA directory is unnecessary

```sh
cmake --build build-cpu --target verify-without-cuda
cmake --build build-vulkan --target verify-without-cuda
```

Each target creates a fresh source copy inside its build directory, **excludes `/CUDA` and the old `backend/cuda` path physically**, configures that copy with **`NYA_ENABLE_CUDA=ON`**, builds it with warnings as errors, and runs its CTest suite. It inherits the parent build's Vulkan selection and C standard, disables the external ONNX adapter, and leaves the original source tree untouched. The reported `without-cuda-*` directory contains the inspectable verification result. This also works when CUDA is already absent from the original checkout.

### Optional existing ONNX adapter

The default backend is self-contained C. The retained ONNX adapter calls a C ABI, but ONNX Runtime is an external implementation that contains C++; enable it only if that dependency is acceptable. It is not required for native GGUF generation, inspection, or Vulkan.

```sh
cmake -S . -B build-ort -DNYA_ENABLE_ONNXRUNTIME=ON -DNYA_ONNXRUNTIME_ROOT=/path/to/onnxruntime
cmake --build build-ort --config Release --parallel
ctest --test-dir build-ort -C Release --output-on-failure
```

Alternatively, explicitly add `-DNYA_FETCH_ONNXRUNTIME=ON`. The existing pin is Microsoft.ML.OnnxRuntime `1.26.0` with SHA-256 `50cc3772668f04b8373ad65a36793f94699bc4e818f6e691fc68f1578c38ce42`. The SDK needs `build/native/include/onnxruntime_c_api.h` or `include/onnxruntime_c_api.h`, plus its matching architecture library under `runtimes/<platform>-<architecture>/native` or `lib`. CMake selects the target architecture rather than searching incompatible binaries in order.

Keep the copied `onnxruntime.dll`, `libonnxruntime.so`, or `libonnxruntime.dylib` beside the executable. The adapter loads it from the executable directory. The current HTTP interface supports one named dense input and one named dense output, positive dimensions, and numeric tensor types; it is not a general multi-input graph API.

## Run and configure

```sh
./build-cpu/fyodor-backend --port 0
```

On Windows use `.\build-cpu\fyodor-backend.exe`, or the `Release` subdirectory for Visual Studio. The process applies compiled defaults, optional `config.yaml` from its working directory, then command-line overrides. `--config PATH` makes that file required. `--help` works even if the configuration is malformed.

```text
fyodor-backend [--config PATH] [--bind IPV4] [--port PORT] [--allow-remote]
```

The strict YAML subset supports one `server:` map, two-space indentation, simple scalar values, comments, and matching outer quotes. It is not a complete YAML implementation: no nesting beyond that map, lists, anchors, escapes, tabs, unknown keys, duplicate keys, NUL bytes, or partial application of a failed file. Files are bounded to 64 KiB and lines to 4 KiB.

```yaml
server:
  bind: 127.0.0.1
  port: 0
  allow_remote: false
  auth_token_env: ""
  request_timeout_ms: 5000
  max_request_bytes: 1048576
  max_output_bytes: 67108864
  max_generation_tokens: 256
  backlog: 64
  worker_threads: 4
  queue_capacity: 128
  allowed_origins: "http://localhost:5173"
```

The final origin above is supplied by the repository's config file; compiled defaults have no additional configured origins. Built-in origins are `tauri://localhost`, `http://tauri.localhost`, `https://tauri.localhost`, and HTTP development origins at `localhost` with an optional numeric port. Non-browser requests without `Origin` still require authentication.

| Setting | Range / meaning |
|---|---|
| `bind` | Four decimal IPv4 octets; no DNS names, shortened forms, or leading-zero octets |
| `port` | `0..65535`; zero selects an available port |
| `allow_remote` | Required for any bind other than `127.0.0.1` |
| `auth_token_env` | Optional environment variable holding exactly 64 hex digits |
| `request_timeout_ms` | `100..300000`; absolute budget for receiving the whole request; each response send buffer also has a deadline |
| `max_request_bytes` | `4096..16777216`; headers plus body |
| `max_output_bytes` | `4096..1073741824`; returned tensor/text serialization bound, not a limit on all model or provider memory |
| `max_generation_tokens` | `1..4096`; maximum new tokens per request |
| `backlog` | `1..512` pending connections in the kernel |
| `worker_threads` | `1..64` fixed request workers |
| `queue_capacity` | Worker count through `4096`; bounded accepted-connection queue |
| `allowed_origins` | At most 16 additional exact origins, each under 256 bytes, in a comma-separated scalar |

Remote serving requires an explicit opt-in, for example `--bind 0.0.0.0 --allow-remote --port 6969`. The protocol is plaintext HTTP; use a trusted network or a TLS proxy for remote traffic. Binding remotely grants authenticated clients access to model paths readable by the backend process. Authentication does not provide filesystem sandboxing.

## Desktop launch contract

Human logs go to stderr. After binding and starting its workers, the process flushes one discovery line to stdout:

```text
FYODOR_READY 127.0.0.1 51837 <64-hex-digit-token>
```

The token is generated from 32 bytes of OS randomness unless supplied by `auth_token_env`. The launcher should spawn the executable directly, read and validate the discovery fields with a startup timeout, keep the token in memory, and give the frontend the connection details. With `0.0.0.0`, the discovery host is `127.0.0.1` for the local launcher; remote clients use the machine's reachable address.

Every API call except CORS preflight requires the local process token. Native/OpenAI calls use `Authorization: Bearer <token>`; Anthropic routes also accept `x-api-key: <token>`. Origin checks are independent of authentication. The frontend can use browser `fetch` directly; no application request needs to pass through Rust. On normal exit, send `POST /shutdown` and wait for the child. A supervisor may enforce a separate process-exit deadline because active model computation is synchronous.

## HTTP API, version 1

Requests use HTTP/1.0 or HTTP/1.1 with a fixed `Content-Length` for bodies. Each connection carries one request and closes after its response. The native generation route can return a close-delimited SSE stream. Chunked request bodies, WebSockets and persistent sessions remain unsupported. Binary tensor payloads use raw bytes.

JSON bodies must be complete UTF-8 objects with unique top-level keys. Unicode escapes and surrogate pairs decode correctly; malformed encodings, embedded NUL, trailing data, and duplicate escaped-equivalent keys fail before model state is changed. Unknown values can nest to 32 levels; top-level objects are bounded to 64 fields with decoded names up to 127 bytes. Headers have a separate 32 KiB limit. Duplicate recognized headers and ambiguous framing are rejected.

| Method and path | Body | Result |
|---|---|---|
| `GET /health` | None | Readiness, engine version, uptime, bind, port, worker count, remote flag |
| `GET /models` | None | Registry entries, validated container metadata, execution capabilities and failure reasons |
| `POST /model/load` | JSON `{"path":"/models/model.gguf"}` | Loaded model metadata; loading the identical path again returns its existing entry |
| `POST /model/unload` | JSON `{"model_id":1}` | Removes the entry and frees provider state |
| `POST /models/plan` | JSON with `path`, optional `context_length`, `compute`, `kv_type`, `gpu_ffn_layers` | RAM and VRAM estimates for a single target |
| `GET /embedding` | None | Loaded CPU encoder or null |
| `POST /embedding/load` | JSON `{"path":"/models/nomic-embed-text-v2-moe-q8_0.gguf"}` | Validates the new encoder before replacing the old one |
| `POST /embedding/unload` | JSON `{}` | Releases the separate encoder |
| `POST /embeddings` | JSON `{"model":"embedding","input":["search_query: snow leopard"]}` | Normalized float vectors for 1–32 strings |
| `POST /generate` | JSON described below | Complete generated text or an opt-in SSE stream |
| `POST /generate/cancel` | JSON `{"generation_id":"run-1"}` | Requests cancellation of the matching stream |
| `POST /model/run` | Raw tensor bytes plus headers below | Raw output tensor from a native projector or supported ONNX session |
| `POST /shutdown` | Empty body | Acknowledges shutdown and stops accepting work |
| `OPTIONS` | None | Allowed-origin preflight, no bearer token needed |

Model IDs are process-local, monotonically increasing, and limited to 32 simultaneously loaded models. Paths are UTF-8, under 1024 bytes including termination, and relative to the backend working directory unless absolute. Clients must not edit or truncate files while their model mappings are active.

### Text generation

```http
POST /generate HTTP/1.1
Authorization: Bearer <token>
Content-Type: application/json
Content-Length: <body-byte-count>

{"model_id":1,"prompt":"Hello","max_tokens":64,"temperature":0.8,"top_p":0.95,"top_k":40,"seed":42}
```

Required fields are `model_id` and `prompt`. Defaults are `max_tokens = min(128, configured limit)`, `temperature = 0.8`, `top_p = 0.95`, and `top_k = 40`. Omitted seeds come from OS randomness and are returned. `temperature = 0` selects greedy sampling; otherwise temperature must be in `(0,5]`. Top-p is in `(0,1]`; top-k is `0..1000000`, with zero disabling the filter. Top-k selection uses a bounded heap, then top-p operates on the retained mass. Reproducibility applies to the same weights, implementation, device, and request.

```json
{"version":1,"ok":true,"model_id":1,"text":"...","prompt_tokens":2,"generated_tokens":64,"seed":42,"stop_reason":"length","draft_tokens":0,"accepted_draft_tokens":0,"target_steps":65}
```

`stop_reason` is `length`, `eos`, `context`, or `stop`. Generated tokens include accepted EOS and tokens forming a stop string. The text omits both. The prompt must leave space in the model context. Requests own a fresh KV cache. Output bounds reserve worst-case JSON escaping overhead. Invalid or incomplete final UTF-8 produces a generation error. Native responses also include the [execution metrics described below](#native-streaming-and-cancellation).

Use `kv_type` to select `f32`, `f16`, `q8_0`, `q4_0`, `turboquant3` or `turboquant4` for a call. Compressed caches on nya require an unpaged CPU target. Set `gpu_ffn_layers` to offload the last N dense feed-forward blocks during decoding to CUDA. Zero disables additional FFN offload and preserves any Taffy attention split. Omitted fields inherit the runtime settings. See [deployment examples and limitations](../docs/INFERENCE.md).

To use a draft, load it and add `"draft_model_id":2,"speculative_tokens":4` to the request. The window is 1–32; omitting it selects four. Ordinary drafts require matching tokenizer IDs and normalization. MTP assistants additionally require a target with compatible hidden width and local/global KV layouts. Both mappings remain pinned for the call.

With nya, sampling verifies proposals against the target after applying temperature/top-k/top-p. Rejected suffixes are rolled back, and replacements use the positive residual distribution. EOS is honored only after target acceptance. Independent draft randomness is separate from target randomness, so sampled strings can differ from a non-speculative run while preserving the target distribution. Set presence and frequency penalties to zero for nya speculation. See [optional batching](#experimental-standalone-speculative-batching) for supported paths.

[Taffy](#taffy-inference-engine) proposes greedy continuations and verifies them using the target sampler, including presence and frequency penalties. Both engines report `draft_tokens` for proposals, `accepted_draft_tokens` for accepted proposals and `target_steps` for evaluated target positions, including prefill.

### Native streaming and cancellation

Read `GET /api/v1/capabilities` for `native_streaming`, `native_stop_sequences` and `native_cancel`. The bearer token is required for generation, cancellation and capability discovery. The two commands below run in separate terminals with the same credentials.

```sh
curl -N "$BASE/api/v1/generate" -H "Authorization: Bearer $FYODOR_TOKEN" -H "Content-Type: application/json" --data '{"model_id":1,"prompt":"Hello","temperature":0,"stream":true,"generation_id":"run-1","stop":["\nUser:"]}'
curl "$BASE/api/v1/generate/cancel" -H "Authorization: Bearer $FYODOR_TOKEN" -H "Content-Type: application/json" --data '{"generation_id":"run-1"}'
```

Use a fresh, unpredictable `generation_id` per stream, for example a UUID. It is optional and accepts 1–64 ASCII letters, digits, underscores or hyphens. Duplicate active IDs return 409. A successful cancellation response reports whether the request was active. The server checks for disconnects, cancellation, shutdown and unload of either model at execution boundaries. Active provider calls may finish before the request releases its state. An explicit cancel request needs a free HTTP worker. Closing the stream also signals cancellation.

Read UTF-8 SSE `data:` records delimited by a blank line. Append each `choices[0].delta.content` to the visible partial response. A stop can be a single nonempty string or up to four strings of 1–128 UTF-8 bytes each, including with complete responses. The engine withholds partial stops and unfinished UTF-8 characters across token boundaries. It sends only target-approved text through synchronous writes with a one-second maximum deadline per emission. A slow reader cannot grow an application queue.

The final success record contains `choices[0].finish_reason`, `usage.prompt_tokens`, `usage.completion_tokens`, the seed, stop reason, draft counters and `metrics`, then `data: [DONE]`. After streaming begins, an error record replaces the success record. Retain the visible text on cancellation or a truncated stream. Require both success and the terminator before treating output as complete.

The metrics identify the execution path, provider, KV precision, page size, dispatches and allocated target buffers. Host KV can include reserved replay space. These byte counts exclude process and driver overhead and do not represent memory peaks. `prompt_ms` measures prefill. `ttft_ms` includes tokenization, setup and the first target token commit. Client-visible time can differ. `decode_ms` starts after that commit and includes subsequent synchronous delivery. `decode_tokens` excludes the first token and EOS. `tokens_per_second` is null for stop-string runs or missing intervals. The draft, batched verification and explicit rewind timers describe parts of the run. These are interactive diagnostics and cannot qualify the 64K release test.

### Taffy inference engine

The desktop installers include Taffy, Fyodor's patched llama.cpp engine. Fyodor looks in the `taffy` directory beside the running executable for `taffy.dll` on Windows, `libtaffy.so` on Linux or `libtaffy.dylib` on macOS. CUDA-enabled installations can also include `taffy-cuda.dll` or `libtaffy-cuda.so` in that directory alongside its dependencies. The native `nya` engine remains the API default.

Use `fyodor doctor` or `GET /api/v1/capabilities` to check availability. The `taffy` and `taffy_error` fields describe the selected module. A true `taffy_split` means the CUDA module passed its startup checks and Fyodor can read live VRAM on a single unmapped NVIDIA device. A true `taffy_split_active` means the process also selected a split. The planner still checks the model layout and available memory for each request.

Run `fyodor chat --model MODEL.gguf --engine taffy` for local chat. To use the HTTP API, send `"compute":"taffy"` to `POST /api/v1/models/plan` and use `"engine":"taffy"` when generating with a CPU-loaded model. Requests using the earlier `llama-fyodor` name still work. Check `taffy_controls` for sampler support and `taffy_options` for the extended library interface. Plans and metrics report the actual engine and explain any fallback. The matching `llama_fyodor`, `llama_fyodor_split` and `llama_fyodor_error` capability fields remain available to older clients.

Taffy uses the CPU by default. In the desktop app, open **Models** and check **Use CUDA with Taffy on next launch**. Restart Fyodor when ready. The choice is saved as a single boolean in `taffy-split.json` in the app data directory. If CUDA becomes unavailable, Fyodor uses the CPU and you can uncheck the preference. An explicit `FYODOR_SPLIT` always takes priority, including `0` for CPU.

For a supported dense GGUF, use `--device cuda` for terminal chat. This keeps feed-forward projections on the host and moves attention to the GPU unless a split is already configured. For server or desktop use, set `FYODOR_SPLIT=host-ffn` before launch for that placement, or set it to a positive number of final transformer layers to offload. An explicitly requested split fails visibly if CUDA is unavailable. Use `--device cpu` to override the environment for a single chat. The split requires the default CPU page setting and a CUDA-enabled Fyodor build.

Bundled Taffy uses Fyodor’s sampler, token IDs, stop handling and output decoding. The CLI defaults to four threads, greedy sampling and FP16 KV. Adjust `taffy_threads`, `taffy_batch`, `kv_type`, `gpu_ffn_layers` and sampling settings per request. See [the inference guide](../docs/INFERENCE.md#configuring-taffy) for examples.

Check the feature flags in `GET /api/v1/capabilities` before selecting a direct Taffy path. The host accounts for the loaded module and launch settings. The request must also meet the model and placement requirements.

| Flag | Direct execution requirements |
| --- | --- |
| `taffy_draft` | Use a tokenizer-compatible text model as `draft_model_id`. Its independent CPU cache follows the target format, except that a TurboQuant target uses an FP16 draft cache. |
| `taffy_mtp` | Use the matching `gemma4-assistant` model as `draft_model_id`. It reads the target’s hidden state and shares the final sliding and global KV layers. It follows the attention device. |
| `taffy_turboquant` | Use `kv_type` of `turboquant3` or `turboquant4`. Key and value heads must have the same width, from 32 to 512. |
| `taffy_turboquant_cuda` | Also required for TurboQuant with a CUDA split or positive `gpu_ffn_layers`. Both `host-ffn` and numeric splits keep the entire packed target cache on CUDA. FFN-only offload keeps it on CPU. |

Load both target and draft with CPU as their base provider. You can combine either draft mode with TurboQuant. A numeric split already places FFN layers, so leave `gpu_ffn_layers` at `0` with that split. For speculation, include `draft_model_id` and optionally `speculative_tokens` in the plan and generation requests. The direct plan reports `draft_mode`, `draft_weights_bytes` and `draft_kv_bytes`. Shared MTP layers do not need a separate draft cache. Check `metrics.engine`, `metrics.draft_mode`, `metrics.kv_type` and `metrics.verification_batches` after generation. A short reply may finish before verification starts.

Leave `FYODOR_LLAMA_PAGE_SIZE` unset or set it to `0` for direct speculation and TurboQuant. Values of `16`, `32` or `64` require the single-model FP16 CPU page-table path. A missing dispatch fails that request.

A compatible older module can lack some features. Unsupported features, non-CPU base providers or projected media tokens can route a request to nya. The plan and generation metrics then include `requested_engine` set to `taffy`, `engine` set to `nya` and a `fallback_reason`. Omit `taffy_threads` and `taffy_batch` for delegated runs. A request that violates nya’s own limits fails.

Taffy requires a supported GGUF. API generation stops at the model context limit. Terminal chat checks that the entire requested reply can fit before generating. Taffy opens a read-only mapping per request, disables optional weight repacking and frees that mapping and context when generation finishes. Reopening adds setup cost. The module stays loaded until the server joins its workers.

For a custom build, compile the patched fork as a shared library with `-DLLAMA_FYODOR_DECODE=/absolute/path/to/fyodor/backend/decode`. Keep any ggml dependencies beside it. Before launching Fyodor, set `FYODOR_TAFFY_LIBRARY` to the absolute path of the trusted library. It takes precedence over the legacy `FYODOR_LLAMA_LIBRARY` variable. A bad override disables Taffy and leaves native generation available. HTTP clients cannot select a library path.

Run `node backend/tests/taffy_bundle.mjs BACKEND_DIRECTORY [TINYLLAMA_GGUF] [--require-cuda]` from the repository root to verify discovery and overrides. Providing a local TinyLlama model also tests CPU generation. The CUDA flag requires successful CUDA capability detection and split selection. Run `node backend/tests/stream_http.mjs BACKEND TINYLLAMA_GGUF taffy` for disconnect, cancellation, unload and recovery checks. Omit the last argument for native inference, or use `incompatible` with a stock library override to verify rejection and native recovery.

### Binary tensor execution

`POST /model/run` uses `Content-Type: application/octet-stream` and these headers:

```text
X-Fyodor-Model-Id: 1
X-Fyodor-Input-Name: input
X-Fyodor-Input-Type: float32
X-Fyodor-Input-Shape: 1,3
X-Fyodor-Output-Name: output
```

The body is contiguous tensor storage with exactly the byte count implied by type and shape. Shapes have 1–16 positive dimensions. Values use the backend host's native numeric representation; supported/tested desktop hosts are little-endian. Responses contain raw bytes and `X-Fyodor-Output-Type` / `X-Fyodor-Output-Shape` headers. No base64 is used. Size limits apply before execution; ONNX Runtime may allocate internal graph memory before the final output-size check.

Errors normally use `{"version":1,"ok":false,"error":{"code":"...","message":"..."}}`. Relevant status codes include `400` invalid syntax, `401` authentication, `403` origin, `404` model/path, `405` method, `408` request deadline, `409` unsupported execution capability, `413` request size, `415` media type, `422` invalid model or execution failure, `431` headers, and `503` resource/queue saturation. A saturated queue can return an empty best-effort `503`; disconnects need not yield a JSON response.

### Gemma 4 Unified multimodal inputs

Load the `mmproj` GGUF separately. The native projector uses output name `embeddings` and F32 input/output. Returned shape is `[soft_tokens, language_width]`.

| Input name | Shape | Contract |
|---|---|---|
| `image_rgb` | `[height,width,3]` | RGB HWC floats in `[0,1]`; dimensions must be whole effective model patches (48 for the tested 12B projector) |
| `image_patches` | `[patches,2+patch_elements]` | Each row is integer-valued `x,y`, then CHW patch pixels in `[0,1]`; omit padding patches |
| `audio_features` | `[soft_tokens,audio_width]` | Preprocessed, packed audio features; width 640 for the tested 12B projector |

Image decoding/resizing and waveform-to-feature preprocessing are not yet supplied. Coordinates must fit the learned positional table. The vision graph applies three affine LayerNorms, patch projection, both positional axes, RMSNorm, and the language projection. Audio applies RMSNorm and its own projection. The GGUF patch tensor determines effective patch size; teacher-patch metadata alone is insufficient.

The C `nya_generation_request` accepts sorted `nya_generation_soft_tokens` spans that replace positions in the **tokenized** prompt. Each span states its width, element count, and whether it represents one image/frame. Embeddings are already in language space and are not multiplied by `sqrt(D)` again. One placeholder token is required per embedding row. Each image span allows future keys within that image in local layers; global layers remain causal. Audio remains causal. The caller owns prompt formatting and all borrowed span storage. The JSON `/generate` route does not yet accept these spans.

## OpenAI-compatible, Anthropic-compatible and native REST

All three interfaces execute **local loaded models**. They do not forward requests to OpenAI or Anthropic, and require no vendor key. The API key is the per-process token from `FYODOR_READY`; restart generates a new token unless `auth_token_env` supplies a fixed value. Load a model through the native endpoint first, then use its numeric ID as a **string** in compatibility requests (for example `"1"`). Compatibility model lists include generation models. OpenAI also lists the active encoder as `embedding`. The native text registry includes inspect-only models and MTP assistants.

For authorized remote clients, keep the local backend on loopback and use the [opt-in WSS and HTTPS gateway](../scripts/remote/README.md). The [Android client](../android/README.md) uses WSS to list generation models and stream chat.

| Interface | Base URL | Implemented endpoints |
|---|---|---|
| Native | `http://127.0.0.1:PORT/api/v1` | `GET /health`, `/models`, `/capabilities`, `/runtime`, `/embedding` and `POST /models/plan`, `/embedding/load`, `/embedding/unload`, `/embeddings`, `/model/load`, `/model/unload`, `/model/run`, `/generate`, `/generate/cancel`, `/tokenize`, `/shutdown` |
| OpenAI | `http://127.0.0.1:PORT/openai/v1` | `GET /models`; `POST /chat/completions`, `/completions`, `/embeddings` |
| Anthropic | `http://127.0.0.1:PORT/anthropic` | `GET /v1/models`; `POST /v1/messages`, `/v1/messages/count_tokens` |

Existing unprefixed native routes remain available. `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/messages`, `/v1/messages/count_tokens` are compatibility aliases. `/v1/models` uses OpenAI's schema; use `/anthropic/v1/models` for Anthropic's schema. Requests use JSON except native `/model/run`, whose binary tensor contract is described above. The server retains its auth, CORS, request/output limits, execution serialization and model lifetime protection across all interfaces.

### Supported compatibility subset

OpenAI Chat accepts `model`, `messages`, `max_tokens` **or** `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `presence_penalty`, `frequency_penalty`, `stream`, `stream_options.include_usage`, `stop` and `n:1`. Completions accepts a single string `prompt` and uses `max_tokens`. Both accept the Fyodor extensions `engine`, `kv_type`, `gpu_ffn_layers`, `draft_model_id`, `speculative_tokens`, `taffy_threads` and `taffy_batch`. Set `engine` to `taffy` to request Taffy. Both support server-sent events with a final `[DONE]` marker, an optional usage event and up to four stop strings of 1–128 UTF-8 bytes. See the [SillyTavern setup guide](../docs/sillytavern.md).

Anthropic Messages accepts `model`, `messages`, required `max_tokens`, optional `system`, `temperature`, `top_p`, `top_k`, and `stream:false`. Send `anthropic-version: 2023-06-01`. Anthropic authentication accepts the local token in either `x-api-key` or `Authorization`. When both are present, both must match.

Messages accept text strings or arrays of `{ "type": "text", "text": "..." }` blocks. Roles include `user` and `assistant`. OpenAI also accepts interleaved `system` or `developer` messages and optional speaker names. A final assistant message after a user turn prefills the reply. Anthropic puts system instructions in the top-level `system` field and requires a final user turn. At most 256 messages and 256 blocks per message are accepted. Duplicate interpreted fields, non-text blocks and unknown fields are rejected.

The local compatibility adapters reject tool calls, JSON-schema output constraints, active logprobs or logit bias, multiple choices, image/audio message input, OpenAI Responses and batch APIs and provider model retrieval/pagination. Anthropic also rejects streaming, stop strings and assistant prefills. Model listing returns the complete small local registry in one response. Compatibility errors use the respective provider's error envelope. Malformed HTTP framing rejected before routing retains the native transport error format.

The Gemma 4 text template uses `<|turn>ROLE\n...<turn|>\n`, maps assistant to `model`, and starts generation with `<|turn>model\n<|channel>thought\n<channel|>` (the checkpoint's empty-thought prefix). System/developer content uses a system turn. Text whitespace is preserved. The LLaMA fallback uses `role: text\n` and ends in `assistant: `. These adapters do not interpret a checkpoint's arbitrary Jinja template or apply model-specific tool/vision logic. For exact chat formatting or deeper sampling control, construct the prompt yourself and call native `/generate`.

Compatibility sampling shares the native defaults `temperature=0.8`, `top_p=0.95`, and a secure random seed when omitted. Top-k is disabled by default. An omitted OpenAI token limit uses the smaller of 128 and the configured server limit. Usage counts come from the local tokenizer, including rendered prompt markers and BOS/EOS rules. Completion counts include a sampled stop token. EOS maps to OpenAI `stop` / Anthropic `end_turn`. Token and context limits map to `length` / `max_tokens`. Context overflow before generation is an error. These local models do not have vendor model names or vendor token counts.

### Native examples and deeper control

Set `BASE` to `http://127.0.0.1:PORT` and `FYODOR_TOKEN` to the readiness token. Examples use shell environment-variable syntax; in PowerShell use `$env:FYODOR_TOKEN` and `curl.exe` or `Invoke-RestMethod`.

```sh
curl "$BASE/api/v1/model/load" -H "Authorization: Bearer $FYODOR_TOKEN" -H "Content-Type: application/json" --data '{"path":"D:/Models/model.gguf"}'
curl "$BASE/api/v1/models" -H "Authorization: Bearer $FYODOR_TOKEN"
curl "$BASE/api/v1/capabilities" -H "Authorization: Bearer $FYODOR_TOKEN"
curl "$BASE/api/v1/tokenize" -H "Authorization: Bearer $FYODOR_TOKEN" -H "Content-Type: application/json" --data '{"model_id":1,"text":"Hello"}'
curl "$BASE/api/v1/generate" -H "Authorization: Bearer $FYODOR_TOKEN" -H "Content-Type: application/json" --data '{"model_id":1,"prompt":"Hello","max_tokens":64,"temperature":0.7,"top_p":0.95,"top_k":40,"seed":42}'
```

`/tokenize` returns `{"version":1,"ok":true,"model_id":1,"count":N,"tokens":[...]}` using that model's native tokenizer. Native `/generate` additionally accepts `draft_model_id` and `speculative_tokens` for ordinary/MTP draft verification and returns proposal/acceptance/target-step counters. Load the draft through `/model/load` first. Native `/model/run` provides named binary tensor execution for supported projectors/ONNX. `/capabilities` describes the available API routes and compatibility limitations. Training remains in the C library/CLI; no HTTP training endpoint is advertised.

### OpenAI client examples

```sh
curl "$BASE/openai/v1/chat/completions" -H "Authorization: Bearer $FYODOR_TOKEN" -H "Content-Type: application/json" --data '{"model":"1","messages":[{"role":"user","content":"Hello"}],"max_completion_tokens":64,"stream":false}'
```

### Anthropic client examples

```sh
curl "$BASE/anthropic/v1/messages" -H "x-api-key: $FYODOR_TOKEN" -H "anthropic-version: 2023-06-01" -H "Content-Type: application/json" --data '{"model":"1","messages":[{"role":"user","content":"Hello"}],"max_tokens":64,"stream":false}'
```

### Call both interfaces from Node.js

Load a text model, then export `BASE` and `FYODOR_TOKEN` in the client shell. Save this example as `chat.mjs` and run `node chat.mjs` with Node.js 22 or newer. It uses built-in `fetch` and the first loaded text model. No SDK installation is needed.

```js
const { BASE, FYODOR_TOKEN } = process.env;
if (!BASE || !FYODOR_TOKEN) throw new Error('Set BASE and FYODOR_TOKEN');

async function request(path, body) {
  const headers = { Authorization: 'Bearer ' + FYODOR_TOKEN };
  if (path.startsWith('/anthropic/')) headers['anthropic-version'] = '2023-06-01';
  if (body) headers['Content-Type'] = 'application/json';
  const response = await fetch(BASE + path, {
    method: body ? 'POST' : 'GET', headers, body: JSON.stringify(body),
  });
  if (!response.ok) throw new Error(path + ' returned HTTP ' + response.status);
  return response.json();
}

const { data } = await request('/openai/v1/models');
if (!data.length) throw new Error('Load a text model first');
const model = data[0].id;
const messages = [{ role: 'user', content: 'Hello' }];
const chat = await request('/openai/v1/chat/completions', {
  model, messages, max_completion_tokens: 64, stream: false,
});
console.log(chat.choices[0].message.content);

const count = await request('/anthropic/v1/messages/count_tokens', { model, messages });
console.log(count.input_tokens);
const reply = await request('/anthropic/v1/messages', { model, messages, max_tokens: 64 });
console.log(reply.content[0].text);
```

The [supported compatibility subset](#supported-compatibility-subset) describes which fields Fyodor accepts from the [OpenAI Chat API](https://developers.openai.com/api/reference/resources/chat) and [Anthropic Messages API](https://platform.claude.com/docs/en/api/messages/count_tokens).

## Training

The desktop and `fyodor train` both launch [Native Fyodor](training/README.md).
Run `fyodor train --capabilities` to check CPU and CUDA availability. Use
[`--compute cuda --qlora`](training/QLORA.md) to train a standalone GGUF
adapter over a frozen quantized base. Keep the base and adapter together for
inference. Use the native `.ckpt` file for `--resume` and provide a fresh
`--checkpoint` path.

The [resident CUDA matrix foundation](benchmarks/TRAINING_DEVICE_20260927.md)
provides private persistent buffers and matrix forward/input-gradient/weight-gradient
kernels. These now underpin complete resident graph/session execution and public
CPU/CUDA training selection, described below.
Inference and training compile [separate CUDA modules](benchmarks/CUDA_MODULES_20260928.md),
so inference initialization does not compile training derivatives. The native
training context does not load optional inference matrix libraries.
The private device also supports [reusable scratch scopes](benchmarks/TRAINING_SCRATCH_20260928.md).
Ending a scope invalidates its temporary handles and recycles storage in stream
order without adding a host fence; allocations preceding the scope survive.
Scratch scopes support repeated resident graph execution.
Queued [finite checks](benchmarks/TRAINING_FINITE_20260928.md) can retain the
first numerical failure in a four-byte device status across temporary-buffer
reuse. They are private graph-building primitives, not a completed GPU trainer.
Resident [elementwise forward/backward operations](benchmarks/TRAINING_ELEMENTWISE_20260929.md)
now cover activations, scale, broadcast addition/multiplication and accumulating
gradients. A composed gated branch and real TinyLlama frozen FFN match CPU
autograd without intermediate host transfers and feeds the decoder graph below.
Resident [RMSNorm forward and backward](benchmarks/TRAINING_NORM_20260929.md)
adds optional trainable normalization scales and caller-owned saved inverse state.
The real-model normalized FFN probe checks full output, input-gradient and scale-gradient parity.
Resident [embedding forward/backward](benchmarks/TRAINING_EMBEDDING_20260929.md)
uses immutable token maps and ordered repeated-token gradients. A real trainable
embedding → normalized FFN component matches CPU autograd; matrix backward now
preserves CPU F32 product/addition order, including existing gradients.
Resident [RoPE forward/backward](benchmarks/TRAINING_ROPE_20261005.md) supports
adjacent-pair and split-half layouts, with resident frequencies and accumulated
input gradients. Large finite CPU training angles bypass inaccurate MinGW
static trigonometry using the already-linked Windows CRT imports.
Resident [causal/local attention forward/backward](benchmarks/TRAINING_ATTENTION_20261005.md)
recomputes probabilities in bounded query tiles. It saves linear-sized
normalization state and accumulates grouped-query gradients in CPU order.
The real TinyLlama attention branch includes Q/K/V and output projections plus
RoPE. Resident [masked cross-entropy, logprob and DPO](benchmarks/TRAINING_LOSS_20261006.md)
now keep loss values, saved normalization and gradients on the device. The real
TinyLlama vocabulary projection matches CPU autograd for CE and paired DPO
without intermediate readbacks.
Resident [transactional AdamW](benchmarks/TRAINING_OPTIMIZER_20261006.md) now
stages all parameter and moment updates before committing a valid step. It
supports global gradient clipping and a resident integer step counter. Real
TinyLlama vocabulary-head LoRA trajectories match CPU updates; this validation
also corrected training forward matrices to preserve CPU accumulation rules.
The private [resident session bridge](benchmarks/TRAINING_SESSION_20261006.md)
now leases parameters exclusively, rejects stale CPU access, and snapshots all
four parameter arrays for portable checkpointing or an atomic handoff back to
CPU. A fresh GPU session resumes the same accumulated training trajectory with
byte-identical final checkpoints. Freeing an undetached session discards its GPU
updates and retains the original CPU recovery snapshot.
The private [resident decoder graph](benchmarks/TRAINING_GRAPH_20261007.md) now
connects these kernels into complete CUDA forward/backward execution for dense
LLaMA and supported imported Gemma decoders, including masked CE and paired DPO.
Frozen packed weights upload once per session; graph construction prepares
metadata before execution. Random-model pretraining supports portable checkpoints,
exact fresh-session resume, evaluation and export through this private interface.
The [public CPU/CUDA trainer](benchmarks/TRAINING_CLI_CUDA_20261008.md) exposes
this path through `--compute cuda`, including accumulation, evaluation, safe stop,
checkpoint/resume and export. CPU remains the default. The desktop selects CUDA
only when its bundled trainer reports it usable; unsupported GPU requests fail
without CPU replay. `--device-memory-mib` separately bounds the resident arena.

`fyodor-train` and `include/pretraining.h` provide runnable dense LLaMA and Gemma 4 training paths. They support randomly initialized LLaMA decoders, full-weight training, and LoRA over mapped GGUF weights. Gemma training starts from an imported checkpoint. CPU training uses the eager C autograd API in `include/training.h`. CUDA uses the private recorded graph/session implementation. The trainer has no Python dependency. MoE/MTP training, multimodal encoder training, mixed precision, distributed training and large-scale streaming loaders remain unfinished.

With `--compute cpu`, the CLI uses persistent native C CPU workers for sufficiently large dense and
mapped matrix operations. `--threads 0` (default) chooses host cores, capped at
64; `--threads 1` is serial, and explicit counts 1–64 are supported. Windows
auto selection counts physical cores; POSIX uses online processors. Thread
count may change on resume without changing the training trajectory. Small
matrices, attention, normalization and AdamW still execute serially. On the
measured six-core host this increased TinyLlama rank-2/context-8 CPT throughput
from 4.54 to 11.69 tokens/sec, with identical losses, checkpoints and exports;
small-model throughput did not improve consistently. See the
[execution report](benchmarks/TRAINING_EXECUTION_20260925.md) for workloads,
variation, limitations and reproduction commands.

Library graphs created with `nya_train_graph_create` remain serial. Create an
opaque `nya_train_executor` and borrow it with
`nya_train_graph_create_with_executor` to opt into workers. One controlling
thread must serialize operations sharing an executor; independent executors
may run concurrently. Destroy borrowing graphs before freeing their executor.
Worker stacks and executor metadata are outside graph memory budgets. Progress
and CSV metrics report `cpu_threads` as configured capacity, not utilization.

Add `--eval-data validation.txt --eval-every 10` for held-out loss before training,
at global optimizer-step intervals and after the final requested update. Data
uses the same mode-specific format and masks. `--eval-records N` selects a fixed
prefix; 0 (default) evaluates all records/windows. CE averages supervised tokens;
DPO averages pairs against the original reference policy. Evaluation does not
change gradients, parameters, moments or checkpoint identity, and can be changed
on resume. Stop discards an incomplete validation pass and saves the last update.
Completed validation has separate log/CSV telemetry; training throughput excludes
its elapsed time. The C API's `nya_train_graph_create_for_evaluation` omits
gradients and backward-only metadata, rejects backward and reuses one attention
probability row. See the [evaluation report](benchmarks/TRAINING_EVALUATION_20260925.md)
for limits, interruption behavior, exact-state checks and real-model evidence.

Exported F32 models use double accumulation in scalar CPU projection/RMS
references. Native CUDA F32 prefill uses two shorter F32 accumulation chains;
quantized kernels retain their original reductions. The trained TinyLlama export
passes CPU and native CUDA parity without changing tolerances. This accuracy fix
costs roughly 4–10% native F32 prefill throughput on the measured shapes; see the
[training and export report](benchmarks/TRAINING_20260923.md) for raw evidence,
rejected variants and the separate quantized inference baseline.

| Workflow | Starting point | Implemented behavior |
|---|---|---|
| LoRA | Frozen supported GGUF, including quantized tensors | Train `Wx + (alpha/r) B(Ax)` on attention/MLP/output matrices; B starts at zero; export merges into a complete GGUF |
| SFT | Pretrained full weights or adapters | Mean next-token cross-entropy over response labels; prompt-only labels are masked |
| CPT | Pretrained full weights or adapters | Continue next-token prediction on consecutive corpus windows |
| Pretraining | **Random weights** | Seeded Gaussian matrices, unit RMSNorm scales, AdamW updates, checkpoint/resume, complete inference GGUF export |
| DPO | Trainable policy and frozen initial reference | Summed response log-probabilities for chosen/rejected pairs; fixed reference values are cached before updates |

The LLaMA model graph includes token embeddings, RMSNorm, grouped-query causal attention, full-head RoPE, SwiGLU, residuals, and an untied vocabulary head. LLaMA imports require the native dense `llama` graph with an explicit output tensor. Dense Gemma 4 imports additionally support per-layer head widths, local/global attention, head/post-branch normalization, GELU, shared KV, proportional split-half RoPE, PLE, scalar layer scales and final logit softcapping. Full-weight Gemma training preserves tied input/output parameters; LoRA freezes tied embedding/head tensors so merging cannot change only one side of the tie. Suppressed tokens are an inference policy; training losses use the full finite vocabulary logits. A newly initialized model uses 259 tokens: UNK=0, BOS=1, EOS=2, and byte `b` has ID `3+b`. Other vocabulary sizes can train through the C graph but cannot yet export without a custom tokenizer implementation. Imports preserve their validated tokenizer and suppressed IDs.

### Command-line workflow

The normal build produces `fyodor-train` alongside `fyodor-backend`. These examples use paths relative to the repository root; on Windows the executable has an `.exe` suffix. Put UTF-8 training text in `corpus.txt`, then train a small model from scratch:

```sh
build-cpu/fyodor-train --mode pretrain --data corpus.txt --output trained.gguf --checkpoint trained.ckpt --steps 1000 --lr 0.001 --dimension 64 --ff 128 --layers 2 --heads 4 --kv-heads 2 --context 128
```

Resume with the same configuration and data, writing **new output paths**:

```sh
build-cpu/fyodor-train --mode pretrain --data corpus.txt --output resumed.gguf --checkpoint resumed.ckpt --resume trained.ckpt --steps 1000 --dimension 64 --ff 128 --layers 2 --heads 4 --kv-heads 2 --context 128
```

`--steps` counts additional updates. Checkpoints restore AdamW settings, including the learning rate, so a resumed `--lr` does not override the saved setting. Resume chooses the next record/window from the saved update count and accumulation setting. CLI checkpoints prepend a `NYARUN` v1 identity header to the native optimizer checkpoint. It fingerprints the exact dataset bytes, objective, effective context, architecture settings, seed for random initialization, adapter rank, DPO beta, accumulation setting, and complete imported base file (including its tokenizer and frozen weights). Mismatches are rejected before applying optimizer state. Supply the same inputs when resuming; the fingerprint is not a copy of those inputs or a security/authentication mechanism. Existing single-sequence `NYARUN` v1 checkpoints remain compatible with the default `--accumulate 1`. Earlier headerless CLI checkpoints are rejected because their run identity cannot be verified; the low-level C checkpoint reader remains compatible with its original format. For DPO, the original base is reloaded to reconstruct the frozen reference before restoring the trainable policy. Exact resumed-versus-uninterrupted GGUF/checkpoint equality is covered by tests.

`--accumulate N` (1–1024, default 1) processes N consecutive corpus windows,
SFT records, or DPO pairs before one AdamW update. Each sequence keeps its own
attention context. The runner frees each graph after backward and accumulates
parameter gradients; graph memory holds one sequence, or one chosen/rejected
pair for DPO. Pretraining/CPT/SFT loss is the mean over all supervised tokens in
the group, including uneven windows and masked completions. DPO loss averages
pairs. Clipping, weight decay, moments and the step counter advance once per
group. Groups wrap at the dataset end in file order, so a group larger than the
dataset revisits examples. A failed microbatch clears partial gradients and
does not apply an optimizer update. The desktop exposes the same setting as
“sequences / pairs per update.” Accumulation changes the effective batch and
optimization trajectory; it does not promise the same convergence per update
as a single sequence. See the [accumulation report](benchmarks/TRAINING_20260924.md).

`--control-stdin 1` enables the desktop's native control protocol. Stdin must be
a pipe; writing the single byte `S`, or closing its write end, requests a stop.
The trainer checks between complete optimizer updates, then writes the optional
checkpoint and required output GGUF using the usual exclusive-path rules. It
exits successfully only if saving succeeds. Stop before the first update saves
the initialized/resumed state. Graph execution, accumulation, clipping and AdamW
are never interrupted midway. Startup/tokenization and export must finish;
latency can include an entire accumulation group plus checkpoint/export I/O.
Progress output becomes best-effort in pipe-control mode so a disconnected
controller cannot lose the checkpoint merely by closing its log pipe. Metrics
file write errors remain errors. Control does not change checkpoint identity.
The desktop's **Stop & save** and normal window close use this protocol; save
failure keeps the window open. Supply `--checkpoint` for exact optimizer resume;
a GGUF alone contains no AdamW moments. CLI Ctrl+C, forced process termination,
OS shutdown and power loss are not covered by this protocol. Periodic/atomic
checkpoint publication is still pending. See the [recovery report](benchmarks/TRAINING_RECOVERY_20260924.md).

Add `--metrics run.csv` to create a per-update CSV containing loss, actual processed input tokens, forward/backward/optimizer/whole-step milliseconds, tokens/sec and graph bytes. The appended `microbatches` and `loss_units` columns give sequences/pairs processed and the averaging denominator (supervised tokens, or DPO pairs). Forward/backward times sum all microbatches; graph bytes are their maximum, not their sum. Whole-step time includes zeroing, graph creation/destruction and optimizer work; it excludes dataset preparation, checkpoint/export and logging. Forward includes the loss. DPO tokens count both branches; masked prompt tokens still count as processed work. Timings are monotonic elapsed measurements, not GPU utilization or peak process memory. Progress is flushed through pipes for live desktop telemetry; the UI shows the latest logged tokens/sec and graph MiB. Older trainers leave missing measurements blank. `NYA_TRAIN_PROFILE=1` additionally prints per-graph linear-forward and per-operation backward timings plus graph allocation counts to stderr; diagnostic timing includes instrumentation overhead and is excluded from accepted throughput comparisons. See the [historical training performance report](benchmarks/TRAINING_20260923.md) for the original measurements.

For a controlled CPU comparison, run the [training comparison driver](benchmarks/train_compare.mjs) from the repository root with Node.js 22 or newer. Supply two native trainer executables and a new output directory.

```sh
node backend/benchmarks/train_compare.mjs --before OLD_TRAINER --after NEW_TRAINER --workload small --output comparison-cpu
```

The driver alternates which trainer runs first and checks that losses, exported models and checkpoints match. To compare CUDA results with saved reference measurements, follow the [small benchmark instructions](training/BENCHMARK.md#repeat-the-small-benchmark).

For full-weight continued pretraining use rank zero. Positive rank selects LoRA; the CLI defaults to rank 8 and `alpha=2*rank`:

```sh
build-cpu/fyodor-train --mode cpt --base trained.gguf --rank 0 --data corpus.txt --output continued.gguf --steps 100
build-cpu/fyodor-train --mode sft --base trained.gguf --rank 8 --data sft.tsv --output adapted.gguf --checkpoint adapter.ckpt --steps 100
build-cpu/fyodor-train --mode dpo --base trained.gguf --rank 8 --data preferences.tsv --output preferred.gguf --beta 0.1 --steps 100
```

SFT input has one `prompt<TAB>completion` record per line. DPO has `prompt<TAB>chosen<TAB>rejected`. Use literal tab separators; embedded tabs and multiline fields are not supported. Include desired spacing, chat markers and end-of-turn text in the fields. The tokenizer processes each concatenated prompt/response once. The common token prefix with the prompt is masked; a subword crossing that boundary is supervised. No template or EOS marker is invented for a record. Records exceeding context are rejected rather than truncated. Corpora use consecutive next-token windows and include the final short window. The simple loader accepts at most 64 MiB of text and 100,000 structured records; it visits records in file order and does not shuffle or split validation data.

`--memory-mib` defaults to 256 for **each** of persistent parameter state and graph intermediates. Parameter state uses F32 weights, gradients and two Adam moments. AdamW additionally stages three F32 arrays for a transactional update; checkpoint loading stages four. Dataset tokens, metadata and mapped base weights are separate. These are component budgets, not a hard process-memory ceiling. Full-weight import expands quantized values to F32. LoRA keeps base weights mapped and propagates gradients through them without creating base-weight gradients; LLaMA output GGUFs stream F32 weights. Gemma exports convert updated tensors to F32 and preserve frozen tensors in their original representation. They preserve tokenizer/architecture metadata and omit the stale optional `general.file_type` summary; the tensor directory describes actual types. Merged files can be much larger than quantized inputs. A single forward/backward/AdamW LoRA step was exercised on the supplied 12B Q4_K_M Gemma (656 trainable adapter tensors, about 110.4 MiB of graph intermediates). This is a smoke test, not evidence of large-model convergence or practical training throughput.

Training file paths use UTF-8 internally. On Windows the CLI receives UTF-16
arguments through `wmain` and converts them before option parsing. Dataset/base,
checkpoint/resume, metrics and exported model paths support non-ASCII names,
including supplementary-plane characters such as emoji. Exclusive creation and
failure cleanup use the same Unicode path conversion as reads; an existing file
is still never overwritten. POSIX filenames retain their byte-string behavior.
See [Unicode path validation](benchmarks/TRAINING_PATHS_20260924.md).

Output paths must not already exist. The runner creates files exclusively so neither a base model nor an earlier checkpoint can be overwritten. A detected write failure removes its newly created partial file; an interrupted process can leave an incomplete file that must be discarded. A successful checkpoint is retained if a later GGUF export fails. There is no HTTP training endpoint yet.

### C integration

Parameters outlive graphs. Create a decoder with `nya_train_decoder_create`, or import a loaded model with `nya_train_decoder_from_model` (rank zero for full weights). `nya_train_decoder_parameters` returns unique parameter pointers for AdamW and checkpoint calls. An imported model's mapping must remain loaded until its decoder and active graphs are freed.

```c
/* model, tokens and labels are supplied by the application. Labels identify
   the NEXT token for each row; an optional mask selects supervised rows. */
size_t parameter_count;
nya_train_parameter *const *parameters =
    nya_train_decoder_parameters(model, &parameter_count);
for (size_t i = 0; i < parameter_count; ++i)
    nya_train_zero_grad(parameters[i]);
nya_train_graph *graph = nya_train_graph_create(256U * 1024U * 1024U);
nya_train_tensor *logits = nya_train_decoder_forward(model, graph, tokens, count);
nya_train_tensor *loss = nya_train_cross_entropy(logits, labels, mask, count);
int ready = loss != NULL && nya_train_backward(loss) == 0;
if (!ready) {
    /* Report nya_train_error(graph); discard this failed update. */
}
nya_train_graph_free(graph);
/* optimizer was initialized once with nya_train_adamw_defaults. */
if (ready && nya_train_adamw_step(&optimizer, parameters, parameter_count,
                                error, sizeof(error)) != 0) {
    /* Report error; AdamW has left the complete parameter state unchanged. */
}
```

The low-level graph supports embedding lookup, linear layers, broadcasting, GELU/SiLU, RMSNorm, reshape, RoPE, grouped-query attention and scalar losses. Gradients accumulate until explicitly cleared, permitting microbatch accumulation. Scale each microbatch loss appropriately for the desired total-token mean. `nya_train_logprob` returns a sequence **sum**; `nya_train_cross_entropy` averages unmasked labels. DPO takes two policy sequence sums, two frozen-reference sums, and positive beta. The caller can combine operations to build other objectives.

AdamW applies bias correction, decoupled weight decay and optional global gradient clipping. It validates and stages the complete update before changing weights, moments or step. Failed backward may have partially accumulated gradients. Clear them before retrying. Checkpoint reading validates shapes, finite values, nonnegative variances, checksum and exact stream end before committing state. The checksum detects corruption, not malicious modification. Do not mutate parameter data while a graph borrows it, and serialize access to shared models/parameters. Training defaults to CPU independently of inference device selection.

## Code map and ownership

| Files | Responsibility |
|---|---|
| `core/main.c`, `include/nya.h` | Process lifecycle, CLI overrides, readiness contract, version |
| `core/config.c` | Bounded transactional configuration parsing and validation |
| `core/server.c`, `core/server_compat.inc` | HTTP framing, JSON, routing, authentication, worker/connection lifecycle |
| `core/thread.c`, `core/runtime.c` | Win32/POSIX threads, monotonic clock, OS randomness |
| `core/model.c` | Registry ownership and capability attachment |
| `core/format*.c` | Container detection, checked 64-bit reader, GGUF/SafeTensors/ONNX inspection |
| `core/file.c` | UTF-8 model paths on Windows/POSIX and opened-descriptor size checks |
| `core/llm_gguf.c` | Read-only file mapping, metadata/tensor binding, tokenizer and detokenizer |
| `core/llm_cpu.c`, `core/llm_cpu_prefill.inc` | Reference transformer, batched dense CPU prefill, sessions, KV/scratch and sampling |
| `core/llm_quant.c`, `core/cpu_kernels.c`, `core/cpu_simd*.inc`, `core/cpu_backend.c` | Scalar storage decoding, ISA dispatch, SIMD projections and reusable worker pool |
| `core/bench_main.c`, `benchmarks/*` | Token-ID benchmark, comparison helper and measured evidence |
| `core/multimodal.c` | Native Unified image/audio projector execution |
| `core/training.c`, `include/training.h` | Eager differentiation, losses, trainable parameters, AdamW and checkpoints |
| `core/pretraining.c`, `include/pretraining.h`, `core/train_main.c` | Random/imported decoder training, LoRA merge, GGUF export and CLI datasets |
| `core/generation.c`, `core/execution.c` | Public text/tensor execution boundaries |
| `core/compute.c`, `vulkan/*` | Optional acceleration dispatch and Vulkan implementation |
| `../CUDA/*` | Optional CUDA driver/NVRTC implementation and quantized GPU kernels |
| `include/*` | Public C types and functions |
| `tests/*` | Self-generated model fixtures, numerical and protocol regression programs |

The registry owns models; each model owns its mapped generation context and optional native projector or ONNX session. Request structs borrow their inputs for the synchronous call. Successful generation/execution responses own their allocated buffers until the corresponding `*_response_free` function is called. Free all model state before process-wide provider shutdown. A compute context must be freed before its immutable source weights disappear. Contexts with accelerator state require external serialization.

The server uses separate execution and registry locks. Model loading/unloading and provider operations are serialized so unload cannot invalidate active model pointers. Generation copies the registry record while retaining the execution lock, then releases the registry lock during computation. `/models` can therefore respond during inference; network sends never hold the registry lock. Model load still holds the registry lock during inspection/attachment. Long-running inference remains synchronous and can occupy workers waiting for the execution lock. This is not a continuous-batching scheduler.

Accepted sockets use bounded queues and absolute receive deadlines. Shutdown closes queued sockets, interrupts active socket I/O, wakes workers, joins them, and frees state. Windows waits poll cancellation in short slices because shutting down a socket does not reliably wake every `select` wait immediately. Active CPU, ONNX, or GPU computation must finish before teardown; there is no hard inference cancellation or GPU-hang recovery guarantee.

## Earlier changes and verification

The 0.3 refactor removes duplicate engine compilation from test targets, makes default builds offline, splits engine from transport, and supplies independent Vulkan compilation. Parsers validate complete payload extents, integer overflow, duplicate tensor names, overlaps, Unicode, JSON shape, and file-size consistency. Seeking skips large opaque payloads without reading them into a discard buffer. Tokenizer merges use indexed text spans and a heap instead of rescanning and moving every token pair. Prefill skips vocabulary projection until logits are actually needed; attention heads reuse one score buffer; RoPE frequencies and per-position trigonometry are reused; greedy decoding needs no candidate allocation.

On Windows x64, validation used GCC 16.2 with `-Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror`:

- CPU C17: configuration, 46 container fixtures plus API edges, native generation, HTTP/socket behavior, and CPU fallback tests.
- Vulkan C17: the same suite plus real device matrix-vector comparisons, cached matrix reuse, buffer resizing, and native generation with Vulkan requested.
- Standalone backend C23 with ONNX Runtime: identity graph execution and the common regressions.
- Both CPU and Vulkan builds from source copies physically missing repository `/CUDA` and legacy `backend/cuda`.
- Live process checks: readiness, auth, CORS, model lifecycle, malformed JSON/HTTP, binary input over 32 KiB, slow-drip timeout, and shutdown with stalled clients.

Generation fixtures cover F32/F16/Q4_0/Q8_0, malformed tokenizer arrays, invalid tensor bindings, sampling mass, context/output limits, Unicode merge ordering against a separate slow reference, long prompts, nonfinite values, and invalid output UTF-8. Vulkan tests compare against double-precision CPU reference sums within a stated tolerance. `validate-vulkan-compute` is marked skipped when no usable device is available, rather than passing without GPU work. The provider was exercised on actual hardware during this change.

Final September 7–8 checks cover Gemma dense/PLE/MoE/fused-expert graphs, MTP pairing and rollback, independent K-quant packing, speculative sampling distributions, Unified projectors and multimodal prefill against float64 references, and finite-difference training gradients. Dense Gemma full-weight and LoRA tests include shared KV, PLE, tied embeddings, loss reduction, metadata preservation and merged GGUF reload.

| September 7–8 configuration (before inference performance work) | Passed |
|---|---:|
| CPU C17 | 11/11 |
| LLVM-MinGW AddressSanitizer + UBSan | 11/11 |
| CUDA + Vulkan on RTX 5060 Ti | 16/16 |
| Standalone C23 + ONNX Runtime | 12/12 |
| Fresh source without `/CUDA`, CUDA requested, CPU | 11/11 |
| Fresh source without `/CUDA`, CUDA requested, Vulkan | 13/13 |
| Live HTTP/process checks | 36/36 |

OpenAI Python SDK 3.8.0 successfully exercised model listing, Chat Completions and Completions. Anthropic Python SDK 1.4.0 exercised model listing, Messages and token counting, including usage-count agreement. These calls used an actual local server and the trained tiny GGUF fixture. The C API regression also covers provider error envelopes, authentication, unsupported options, Unicode text blocks, prompt markers and tokenization errors.

The final sweep removed a tokenization error path's pointer use after releasing the model-lifetime lock, and avoided narrowing Winsock handles in the API test. Sanitizers reported no findings in the exercised paths. GCC `-fanalyzer` emitted no diagnostics for the training core, decoder factory or training CLI; its server diagnostics concerned POSIX file-descriptor assumptions against Winsock and were inspected against the explicit socket cleanup paths. An earlier, already configured CUDA source-copy build also rebuilt automatically and passed its then-current 10/10 suite after its copied CUDA directory was removed, without clearing the build directory.

The local 12B Q4_K_M target, its MTP assistant, and E4B Q6_K_P model load through the native provider. The 12B target generated eight tokens on CUDA; MTP accepted all six proposals and matched ordinary greedy output in that smoke test. MTP permits a normal/control classification difference for otherwise identical token IDs and spellings because it consumes target tokens directly; byte-token classes, vocabulary text, normalization, merge ranks and stops remain checked. The real 12B Unified projector's 7680 image output values differed from an independent float64 calculation by at most `4.01e-5`; 3840 audio values differed by at most `4.41e-6`. No DiffusionGemma checkpoint was found in the supplied model directory. The random-weight decoder fixture reduces loss from 5.593439 to 0.000670, exports to GGUF, and generates the expected eight-token continuation. Sequence training logits and cached inference logits agree within `3e-5` for LLaMA and `8e-5` for the Gemma fixtures before/after training and after LoRA merge. These tiny numerical fixtures test implementation behavior; they do not establish general language quality.

Tests do not prove absence of all undefined behavior, trained-model accuracy, broad tokenizer compatibility, or a performance figure on arbitrary hardware. MSVC and Linux/macOS execution were not run in this Windows environment. For a sanitizer build, configure with `-DCMAKE_BUILD_TYPE=Debug -DNYA_ENABLE_SANITIZERS=ON` using a compiler that supplies both runtimes (LLVM-MinGW was used here), then run CTest. GCC static analysis has finite path-complexity limits and reports some POSIX-descriptor assumptions against Winsock; it is supplementary to numerical, parser and sanitizer tests.

## Format and GPU references

- [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) and [GGML block layouts](https://github.com/ggml-org/ggml/blob/master/src/ggml-common.h)
- [SafeTensors format](https://github.com/huggingface/safetensors/blob/main/README.md)
- [ONNX IR](https://onnx.ai/onnx/repo-docs/IR.html) and [optional ONNX Runtime C API](https://onnxruntime.ai/docs/get-started/with-c.html)
- [Khronos compute shader guide](https://docs.vulkan.org/guide/latest/compute_shaders.html) and [synchronization examples](https://docs.vulkan.org/guide/latest/synchronization_examples.html)
- [NVIDIA NVRTC](https://docs.nvidia.com/cuda/nvrtc/index.html) and [CUDA driver API](https://docs.nvidia.com/cuda/cuda-driver-api/index.html)
- [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4), [Gemma 4 implementation](https://github.com/huggingface/transformers/tree/main/src/transformers/models/gemma4), and [Unified implementation](https://github.com/huggingface/transformers/tree/main/src/transformers/models/gemma4_unified)
- [LoRA](https://arxiv.org/abs/2106.09685) and [Direct Preference Optimization](https://arxiv.org/abs/2305.18290)


## Inference execution and benchmarking (September 2026)

`compute.c` now registers backend vtables instead of storing an integer/union and repeating provider branches. The C-only contract in `include/compute_backend.h` describes capabilities, context lifetime, typed projections, checked host-F32 attention views and persistent inference plans. `llm_cpu.c` retains the reference transformer and sampling; byte-safe storage decoding and scalar projections moved to `llm_quant.c`. CUDA plan lowering lives in `/CUDA/resident.inc`, with device operations in `/CUDA/resident.cu` and prefill matrix kernels in `/CUDA/gemm.cu`. This is Fyodor code, not a ggml/llama.cpp dependency.

CPU inference selects AVX-512 or AVX2 at runtime when supported, otherwise scalar C. `NYA_CPU_ISA=scalar|avx2|avx512` limits selection; unavailable ISAs safely fall back. `NYA_CPU_THREADS=N` selects 1–64 threads. Windows defaults to physical core count; POSIX defaults to online logical processors, capped at 64. Each CPU context owns sleeping reusable workers; large projections partition contiguous rows, and tiny projections stay on the caller. Training's scalar/autograd path remains independent. `NYA_INFERENCE_REFERENCE=1` selects scalar transformer execution for numerical checks. MSVC currently uses scalar kernels; advanced ISA code is compiled with GCC/Clang target attributes.

An inference session owns a bounded KV capacity and valid prefix. Reset invalidates the prefix without clearing storage: every position is written before it can be read. Gemma shared-KV layers reuse source-layer offsets. Scalar recovery buffers remain allocated alongside device plans, which increases host memory reservation. Ordinary draft sessions own separate caches; MTP retains host target KV/hidden-state access. Dense CPU prefill visits layers before tokens, using batches of 32 by default (`NYA_CPU_BATCH=1..512`). Each worker decodes two weight rows into reusable scratch; packed K-major activations feed SIMD lanes across tokens with four partial sums per row. Short batches keep the previous dot path. `NYA_CPU_GEMM=dot` forces that previous path. Causal attention also dispatches through the backend: SIMD head operations and independent query/head jobs use the same worker pool with private score scratch. `NYA_CPU_ATTENTION=reference` selects the existing scalar attention. Bidirectional multimodal spans and MTP borrowed prefixes retain their original window semantics. PLE, MoE, MTP and multimodal paths retain their established execution paths.

Build `fyodor-bench` with the normal CMake build:

```sh
fyodor-bench -m model.gguf -b cpu -p 512 -n 128 -r 3 --warmup 1
fyodor-bench -m model.gguf -b cuda -p 512 -n 128 -r 3 --warmup 1 --json
fyodor-bench -m model.gguf -b cuda -p 0 -n 128 --context 1024 --json
```

For a matched CUDA comparison with llama.cpp, build the [upstream C API harness](benchmarks/COMPARISON_CAPI.md) against the same revision as its shared libraries. From the repository root, run the [Node.js comparison driver](benchmarks/compare_capi.mjs) with a fresh output directory.

```sh
node backend/benchmarks/compare_capi.mjs --fyodor FYODOR_BENCH --llama-capi LLAMA_CAPI_BENCH --llama-commit REVISION --model model.gguf --output comparison-cuda
```

The driver runs each executable twice, reversing the order on the second pass. It records raw output, hashes and GPU telemetry, and checks F32 KV precision, resident Fyodor execution and full upstream GPU offload.

The benchmark times synthetic token-ID transformer execution. Model load, tokenizer, session allocation, warmup, sampling, text rendering and HTTP are excluded. Use at least one warmup to exclude lazy CPU row-scratch allocation and CUDA graph instantiation. pp evaluates a fresh prompt and produces logits only at the final position; tg evaluates every token with logits, starting from an empty cache unless `--context` supplies an untimed prefix. Each repetition resets the prefix and reuses allocations/weights. EOS does not shorten runs. Warmup is a count of complete workloads. Results report the arithmetic mean of per-run token rates, sample standard deviation, total measured elapsed time, mean workload latency and per-token latency. A provider/plan change during a run fails the benchmark rather than silently reporting fallback as acceleration.

JSON includes GGUF storage-type counts, model size/shape, selected backend, actual execution mode, device weight/KV/scratch bytes, and resident-plan kernel/transfer/fence counts summed across measured repetitions. Zero device counters on CPU or legacy Vulkan mean uninstrumented/nonresident execution, not a claim of zero physical transfers. Token IDs passed as kernel parameters are not counted as buffer uploads. Weight upload and RoPE setup occur outside timing. Driver context/module overhead, GPU utilization and process RSS are not currently sampled by this executable.

`NYA_CUDA_PROFILE=1` records CUDA-event timings by operation class and prints them to stderr when a plan is freed. Attention entries additionally report layer index, head width, query/KV head counts, sliding window, kernel count, and milliseconds for the selected batches. Split attention includes its combine kernel. These entries are not separated by batch size. Matrix entries additionally report storage type, rows, columns, batch size, execution path, call count, and total milliseconds. Diagnostic storage holds 63 distinct matrix shapes plus an explicit overflow bucket; allocation failure retains the aggregate profile. A `vendor-gemm` entry includes weight expansion and all internal chunks, not one vendor kernel. A `gate-up-q4` entry includes both projections and their activation (SiLU or Gemma GELU), counted once per layer; its operation count is therefore half the former pair of dot calls. By default counts and timings include warmup and untimed prefix preparation. With profiling enabled, `NYA_CUDA_PROFILE_FROM=N` records only batches whose starting absolute token position is at least N; earlier batches are excluded in full, including any batch crossing N. Set it to the `--context` prefix length and use `--warmup 0` to isolate decode. Resets reapply the same position filter; the final scope line reports completed profiled batches and tokens. Invalid or overflowing values disable profiling with a diagnostic and preserve normal execution. Profiling disables executable graphs and adds timing overhead, including possible host submission gaps; profile results must not be presented as normal throughput. No matrix contents or tensor names are logged. `NYA_CPU_PROFILE=1` prints coarse prefill wall-clock totals for projections and attention/RoPE. The [benchmark index](benchmarks/README.md) links the historical stages and the latest [training/export validation and matched inference baseline](benchmarks/TRAINING_20260923.md).

### Historical Stage 2 performance and verification

The native CUDA 32×32 and 64×64 prefill GEMMs use two F32 accumulation chains
for every supported weight storage format. This extends the existing F32-weight
algorithm to fix long positive-dot rounding in F16/BF16 and quantized storage;
decode GEMV and vendor GEMM are unchanged. See the
[long-dot correctness report](benchmarks/INFERENCE_LONG_DOT_20260926.md).

The measurements and test counts below describe the Stage 2 snapshot. Later
inference work includes [Stage 9](benchmarks/STAGE9.md) and the
[native long-dot correction](benchmarks/INFERENCE_LONG_DOT_20260926.md), with
their validation matrices and comparisons using matched F32 KV/token workloads.
The [benchmark index](benchmarks/README.md) also links current training reports.

TinyLlama 1.1B Q4_K_M, Ryzen 5 9600X / RTX 5060 Ti, three measured repetitions with one warmup. Rates are tokens/second. The original baseline was captured before replacing per-matvec GPU transfers; intermediate and final raw records are preserved.

| Engine | pp512 | tg128 |
|---|---:|---:|
| Original Fyodor CPU scalar | 2.04 | 1.99 |
| Stage 2 Fyodor CPU, AVX-512 / 6 threads | 165.10 | 50.13 |
| Original Fyodor CUDA | 26.70 | 29.59 |
| Stage 2 Fyodor CUDA resident | 1374.38 | 205.48 |
| Same-hardware llama-bench CPU | 539.26 | 68.29 |
| Same-hardware llama-bench CUDA | 10157.38 | 289.81 |

Final engine comparisons ran serially with matched batch limits (CPU 32, CUDA 512). They are not exact configuration parity: Fyodor uses F32 KV and llama-bench b10809 uses F16 KV. Token sequences/warmup policies differ. A separate consecutive rerun of the preserved previous executable and current executable measured CPU pp512 75.10→169.68 (2.26×) and CUDA pp512 693.17→1365.38 (1.97×), with CUDA tg128 168.05→204.18 (1.215×). CUDA tg128 after a 1024-token prefix measured 139.42 tokens/s, versus 283.89 for llama-bench. See [the full evidence](benchmarks/STAGE2.md) for standard deviations, commands, binary/model hashes, RAM/VRAM, latency, transfers, rejected experiments and environmental caveats.

The new dense CUDA path keeps weights, activations and KV resident, uses 64×64 register-tiled F32 prefill projections (`NYA_CUDA_GEMM_TILE=32` forces the previous tile) and format-specialized decode kernels, and returns only requested logits. Attention coalesces head-element reads within warps and partitions value accumulation across context positions. The reference attention kernel remains available with `NYA_CUDA_REFERENCE=1`. `NYA_CUDA_DEBUG=1` reports admission/setup failures; kernel launch failures preserve driver status in stderr diagnostics. `NYA_CUDA_FAIL_ALLOCATION_AFTER=N` exercises rollback after N successful request allocations, and `NYA_CUDA_FAIL_AFTER=N` exercises CPU prefix replay after execution failure. These are diagnostic controls, not production scheduling policies.

Pageable CUDA uploads now have an explicit copy-stream dependency before the nonblocking execution stream consumes them. Expanded resizing tests caught that the previous implicit ordering assumption could produce zero/stale inputs. This dependency is outside resident layer execution. Batched embedding gather uses a bounded token packet and one kernel, reducing pp512 from 844 to 333 kernels while retaining one final-logit download/fence.

Current passing checks: CPU C17 21/21; CUDA+Vulkan C17 34/34; ASan+UBSan 21/21; standalone C23+ONNX Runtime 22/22; physically CUDA-free CPU 21/21 and Vulkan 24/24; live HTTP/process checks 36/36. New tests cover tile/K tails, all finite F16/BF16 encodings, double-precision attention/quantized-dot oracles, scratch resize/reuse and overflow rejection. Supplied Gemma 12B logits passed prefixes 8/7/6 on CPU and CUDA, with worst scaled error 0.000813 against the unchanged 0.001 bound. TinyLlama 65/64/63 and synthetic 1024/1023/1022 cache checks also passed. Existing independent Gemma, speculative/MTP, multimodal, finite-difference gradient, optimizer, checkpoint and export tests remain in the suite. No sanitizer findings occurred in the exercised paths; this is not proof that all UB is absent.

Performance remains below llama.cpp. Final profiles attribute 87% of CUDA pp512 kernel time and 63% of CPU prefill wall time to projections. The next substantial steps are numerically validated tensor-core operand packing, cache-blocked CPU weight panels/quantized activation kernels, stable device request metadata for reusable decode graphs, and tiled online-softmax attention/F16 KV. The attempted TF32 path was not shipped: its fast form failed numerical checks, and its corrected form was slower. General buffer/op scheduling, continuous batching, resident PLE/MoE/MTP/multimodal/Vulkan execution and deliberate per-layer hybrid offload remain incomplete. Oversized dense CUDA plans use whole CPU reference execution; the 2048 cached-tensor entry bound remains. Training/autograd stays on its independent CPU reference graph.

Experimental CUDA wide value reduction is compiled with `-DNYA_ENABLE_WIDE_VALUE=ON` and selected with `NYA_CUDA_WIDE_VALUE=1`. It processes sixteen output columns per lane while preserving the native accumulation order. It applies to single-token decode with head widths 256/512 in the existing long-context graph topology; other shapes and prefill retain their existing dispatch. The source lives in `optcpp/attention/wide_value16.cu`; removing `optcpp` gracefully omits this feature even when requested. Both build and runtime options default off. This is an original Fyodor kernel, not an implementation of upstream FlashAttention-4.

The independent `NYA_CUDA_MTP_WIDE_VALUE=1` opt-in also selects unsplit wide-value
attention for borrowed MTP prefixes above 256 with widths 256/512 when the target
plan already enables wide-value kernels. Real Gemma linear/ring KV tests match
the native result bitwise and pass float64 checks and CUDA memcheck. Full-generation
performance remains unproven; see [borrowed-attention evidence](benchmarks/mtp-borrow-wide-20261113/README.md).

`NYA_CUDA_WIDE_BATCH=1` additionally enables unsplit wide-value attention for
verification batches exactly 2/4 at positions >=256 with widths 256/512. It is
captured at plan creation, defaults off, and requires the existing wide-value
build/runtime options. [Batched-attention
validation](benchmarks/wide-batch-20261113/README.md) covers native/float64 kernel
parity, real Gemma logits and C17/C23 reset/rewind tests. Diagnostic 8K generation
improves 15.1%/11.4% for MTP windows 2/4, respectively, but still trails ordinary
decode and does not establish a new accepted llama.cpp score.

`NYA_ENABLE_WIDE_BATCH_SPLIT=ON` builds optional per-query split attention;
`NYA_CUDA_WIDE_BATCH_SPLIT=1` enables it alongside the wide-value/batch options.
Both default off, and `NYA_CUDA_SPLIT_ATTENTION=0` disables it. Batch two uses
four partitions for eligible wide attention at positions >=256. Batch four
uses them only for full attention of width 512 at positions >=8192; smaller
or sliding batch-four workloads retain unsplit dispatch because measurements
did not show a consistent benefit. Partial storage is budgeted before admission
and reduced with the admitted batch limit. Missing optional sources preserve
the existing path. See [split-attention evidence](benchmarks/wide-batch-split-20261114/README.md).

`NYA_ENABLE_ALIGNED_PREFIX=ON` and `NYA_CUDA_ALIGNED_PREFIX=1` add an experimental
serial-aligned prefix path for the tested dense Gemma 12B geometry. Both default
off. It requires portable-attention/FDPP, wide-value/batched-split, and small-batch
weight-reuse components, with their runtime switches enabled and FDPP set to
`short`. Prefix projections use serial-order reductions and attention chunks
stop at position 256. Single-token decoding and existing narrow verification
matrix kernels remain selected as before. Per-query partials are checked and
budgeted before admission; plans of capacity <=256, other geometries and missing
dependencies retain existing execution. This addresses observed prefix drift,
not a demonstrated decode speedup. See [integration validation and remaining
gates](benchmarks/aligned-prefix-runtime-20261114/README.md).

`NYA_GENERATION_PROFILE=1` reports generation-loop wall time and separate
monotonic start/end timestamps for matching external GPU activity evidence.
Windows records use QPC. Zero-duration or invalid clock readings are marked
invalid; profiling output does not certify benchmark cleanliness. See the
[interval validation](benchmarks/gpu-monitor-20261114/README.md).

Optional `NYA_ENABLE_SMALL_BATCH_REUSE=ON` plus `NYA_CUDA_SMALL_BATCH_REUSE=1`
reuses quantized weights across Q4_K/Q6_K batches exactly 2/4. Both default off;
other shapes and physically absent optional sources preserve fallback behavior.
[Correctness and generation evidence](benchmarks/small-batch-reuse-20261113/README.md)
shows diagnostic batched-MTP improvements, still below ordinary generation.

The internal native session interface now provides `nya_llm_session_verify` for all-position logits with explicit output capacity. CUDA batches transformer work and reuses its existing single-position output scratch; other providers fall back to serial session execution. Invalid input does not advance the session; execution failure invalidates it until reset and partial output must be discarded. This is an API foundation, not yet an accelerated MTP generation path. See [verification validation](benchmarks/gemma4-batch-verify-20261113/README.md) and the [MTP execution audit](docs/gemma4-mtp-execution-audit.md).

### Experimental standalone speculative batching

`NYA_SPECULATIVE_BATCH=1` enables CUDA all-position verification for compatible
standalone drafts and bridged MTP assistants, with explicit rejection rewind and bounded ring retention.
Other providers retain serial verification; MTP requires the resident-target bridge below. Default is off:
current TinyLlama diagnostics regress with small-batch quantized GEMM. See
[correctness tests and profiling evidence](benchmarks/speculative-batch-20261113/README.md).
This does not implement a fully resident Gemma assistant or establish a decode speedup.

The optional `NYA_ENABLE_SMALL_BATCH=ON` build and `NYA_CUDA_SMALL_BATCH=1`
runtime setting replace padded narrow CUDA GEMM with native row-dot grids for
2..8 inputs. [Current correctness and diagnostic timing](benchmarks/small-batch-dot-20261113/README.md)
show the standalone verifier regression removed on TinyLlama. Both switches
remain opt-in; a fully resident Gemma assistant and accepted decode speedup are still pending.

### Experimental Gemma MTP resident target

`NYA_MTP_RESIDENT_TARGET=1` keeps the CUDA target and its KV cache resident while
the existing assistant transfers hidden/query/result vectors. Combine with
`NYA_SPECULATIVE_BATCH=1` for batched target verification, and optionally the
small-batch kernel described above. Default remains the host path; the assistant
is not fully resident. [Validation and limits](benchmarks/mtp-resident-target-20261113/README.md)
include real Gemma/assistant greedy parity across the sliding-window boundary.
No MTP throughput gain has been accepted yet.

Greedy speculative decoding now rejects a first proposal that disagrees with
the already-available target choice before drafting more tokens or verifying
that batch. This applies to standalone drafts and MTP; sampled decoding is
unchanged. Set `NYA_SPECULATIVE_EARLY_REJECT=0` to restore the previous path for
matched diagnostics. [Validation and measurements](benchmarks/mtp-early-reject-20261113/README.md)
show 8.6-11.2% diagnostic improvements in batched Gemma MTP at short/8K contexts,
while MTP still trails ordinary decode. This changes no accepted llama.cpp score.
