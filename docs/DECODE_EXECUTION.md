# Fyodor decode and desktop verification, 17 December 2026

**The later [CPU/CUDA split run](SPLIT_64K.md) populated 65,536 tokens on the selected 31B model.** The CPU and resident-GPU controls below are the earlier baseline. Their memory checks stopped before prefill. Their revision and patch hashes refer to that baseline.

## Start on this machine

The [Windows x64 installer](E:/fyodor-run/packaging/frontend/src-tauri/target/release/bundle/nsis/Fyodor_0.3.0_x64-setup.exe) is unsigned and ships the C23 CPU backend and trainer. Its SHA-256 is `265ea779215303032eaf7b61c39f638faf68528621bbc5c818f5f3666c66c2ce`. The archive, extracted binaries, checksums and CLI startup were verified. No installation, signature, external publishing or OS startup entry was performed. The local build is also available as [a desktop executable](E:/fyodor-run/packaging/frontend/src-tauri/target/release/fyodor-desktop.exe) with its resource directory.

Open Models, choose a readable text GGUF and review the preview before loading. The planned capacity is an estimate. Actual generation allocates for the tokenized request and requested continuation. Open Chat, send a message, use Stop to retain a partial answer and open Memory for the last measured execution. In Benchmarks, run a short diagnostic or import `report.json` from a CLI run. Imports never count as a local measurement. Results stay in the current window until exported.

For a development launch from this checkout, use the existing lockfile and an installed Rust/Tauri toolchain. Set explicit paths so the preparation script picks the freshly built sidecars. Use `cuda23` for both paths to try the native CUDA build with NVRTC. The optional CPU fork has separate [setup and upstream refresh instructions](../integration/llama/README.md).

```powershell
$env:FYODOR_BACKEND_BIN = 'E:/fyodor-run/c23/fyodor-backend.exe'
$env:FYODOR_TRAIN_BIN = 'E:/fyodor-run/c23/fyodor-train.exe'
Set-Location frontend
# Run npm ci first on a new checkout.
npm run desktop:dev
```

## Run the experiment

Use Node.js 22 or newer. The vocabulary adapter compiles on first use with `gcc` or the compiler named by `CC`. It reads the pinned stock headers and shared library. On Windows the process sampler also uses this compiler. The tools cache these executables under `.tools`.

From the repository root, the [bootstrap](../scripts/bootstrap_decode.mjs) builds the current native tree and pinned matched pair. To reuse the verified local builds skip bootstrap. New run directories have unique names under the selected root. Specify `--out` for a new, unused folder. Use `--suite` with either the prepared folder below or independently supplied UTF-8 bodies. The builder refuses to overwrite an existing suite.

```powershell
$root = 'E:/fyodor-run'
$model = 'E:/models/Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf'
node scripts/bootstrap_decode.mjs --root $root --cuda --jobs 3
node scripts/qualify_decode.mjs fixture --root $root --model .tools/tinyllama-q4_k_m.gguf --threads 2 --page 32 --cuda --ffn-layers 4
# Run this once on a new checkout. The suite is already prepared on this machine.
node scripts/prepare_decode_suite.mjs --root $root --model $model
node scripts/qualify_decode.mjs hardware --root $root --model $model --suite E:/fyodor-run/heldout --threads 2 --page 32 --cuda
```

`results.json` contains hardware, plans, binary and input hashes, attempts and summaries. `manifest.json` freezes settings and input hashes before inference. Once trials start, `attempts.jsonl` records each attempt including errors and warmups. `RESULTS.md` and `report.json` are readable and desktop-sized summaries. Exit 0 means the requested trials were valid. Exit 1 indicates invalid trials. Exit 2 indicates a blocker. None of these process codes certifies a release pass.

The [suite builder](../scripts/prepare_decode_suite.mjs) uses disjoint excerpts from the pinned stock Git objects. Technical prose comes from documentation, code from C++ source, and retrieval from separate tool and example documentation. Each retrieval case embeds a unique lookup at token 51, 16,384 or 58,982 respectively. These inputs were withheld from optimization. Their overlap with pretraining data is unknown. Two builds produced byte-identical bodies. [Nine input hashes](../backend/benchmarks/paged-decode/suite.json) matched across the three tokenizers. Only checksums, counts and lookup positions are retained in the repo.

A custom suite uses `{prose,code,retrieval}-{512,32768,65536}.txt`. Each file contains only the user body. The runner wraps it with `<|turn>user\n` and `<turn|>\n<|turn>model\n`, then uses the pinned tokenizer with special tokens and BOS enabled. Every driver must reproduce the exact IDs. A diversity filter rejects obvious repeated filler. This check cannot establish provenance or task quality.

The [runner](../scripts/qualify_decode.mjs) uses one active sequence and no prefix reuse. All engines consume the same IDs with greedy argmax and lowest-ID tie breaking. One warmup and five measured rounds per workload and configuration use 512 committed continuations after sampling the first token outside the timer. EOS is retained for the fixed-length trial. The driver checks logical depth, reserves another 32 positions, synchronizes after prefill and final decode, and counts wall time including sampling. It records prefill, first token, handoff, per-step gaps, peak process RSS, page faults and selected device allocations. These process counters include soft faults and do not establish swap-free operation. Desktop delivery gaps are measured separately. Same-precision output hashes must match stock or the native F32 control. An invalid attempt stays in the report. The runner can report FAIL on invalid trials or a primary FP16 median below 30. Even a high median stays UNVERIFIED pending independent quality and stable-fit verification. Fixture mode uses three tiny public prompts, six timed steps and one round. It cannot certify a release.

## Revision and architecture map

- The Fyodor base is `0d06246fcf2ad30d271da49657ded259ae57610e` with local changes. The [integration manifest](../integration/llama/manifest.json) pins upstream `0c4e8c850d34eaa7e6db4760ed764a3ade667f28` and patch SHA-256 `b686e9578c4e19dcb018fe2d408f96b3cc2a8e8b69207c9364a6d4e8845dd1c6`. The full-history private branch is `codex/fyodor-decode`. The control is clean. No source or model was published.
- Desktop `main.js`, `api.js`, `stream.js`, `placement.js`, `activity.js` and `benchmark-runner.js` use Tauri's existing supervised sidecars and authenticated loopback. `POST /api/v1/models/plan` uses `placement.c` and the same GGUF inspector as `fyodor-plan`. The planner reads the directory, layer mapping and tokenizer before allocating any generation cache. It accounts for the mapped working set, KV, scratch, overhead, reserve and live availability. The native runtime checks admission again, including when resident creation or replay falls back to CPU.
- `POST /api/v1/generate` enters `server.c` and `server_stream.inc`. The server pins model mappings, registers the stream, and passes cancellation and committed output callbacks through `generation.c` to `llm_cpu.c`. The prefill code uses a writable arena view, followed by direct per-head page reads, sampling and stop/UTF-8 filtering. Writes have bounded deadlines. `POST /api/v1/generate/cancel`, disconnect and unload signal active work. A provider call already in flight may finish first. Normal complete responses remain available.
- `backend/decode` has synchronous ABI v1, checked page sizing, per-layer ownership, branch/refcount operations, copy-on-write, rewind and online softmax. Native text uses F32. The optional fork uses FP16 and a live-mask index over its original KV cells. Both invoke the C attention kernel. The native CUDA provider remains under `CUDA/`. Existing accelerated 256/512-wide kernels and the experimental FFN split have separate measurements.
- `NYA_PAGE_SIZE=16|32|64` selects native CPU F32 paging. Use `0` for contiguous. `NYA_SPECULATIVE_BATCH=1` opts into causal batched CPU verification with a compatible draft. `NYA_COMPUTE=cpu`, `NYA_CUDA_ASSISTED_FFN=1` and `NYA_DECODE_FFN_LAYERS=4` on the CUDA build offload a dense suffix's FFNs during decode. `NYA_RESERVE_MIB` defaults to 512. Unsupported combinations return errors. Fork settings and ABI checks are in the [integration guide](../integration/llama/README.md).

## Hardware and fit

The selected HauhauCS QAT GGUF is 18,687,062,176 bytes with SHA-256 `71667f9e601a4b914a98425c59150b731f6e15d260d661dbd1f1ee07469fc7db`. The [Unsloth reference](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/blob/c1ac76e99d5513b141e8adde7288b85c3f9c32ec/gemma-4-31B-it-Q4_K_M.gguf) has a different identity, `38bd64c852c4b460434cc7162fa9bdcf242faf86502581a754cb72956bb17f84`. The selected file reports 833 tensors, 262,144 vocabulary entries, a 262,144-position limit and 18,671,229,168 tensor bytes. Q4_K accounts for 14,213,283,840 bytes and Q6_K for 4,452,618,240. Tensor payload is distinct from disk length, resident pages and traffic per pass.

The [model configuration](https://huggingface.co/google/gemma-4-31B-it/blob/main/config.json) and the loaded graph give 50 local and 10 global layers. A 1,024-token window, 16 local heads of width 256 and 4 global heads of width 512 imply 5.78 GiB active FP16 KV at exactly 65,536. Keys and values are separate. Capacity 66,080 includes the 512 timed outputs and 32 lookahead positions.

| Placement at 66,080 | Estimated reserved KV | Outcome |
|---|---:|---|
| Native contiguous F32 | 110.91 GiB | Exceeds physical RAM or VRAM |
| Native CPU paged F32 | 13.21 GiB | 31.17 GiB total planned, above available host capacity |
| Stock / companion CPU FP16 | 6.23 GiB | 24.46 GiB total planned, above available host capacity |
| Native CUDA resident | 110.91 GiB | Tensor payload alone exceeds VRAM |
| CPU/GPU FP16 split | Unmeasured | No qualifying split implemented |

The machine runs Windows 11 Pro on a Ryzen 5 9600X with six logical processors visible, 2 × 16 GiB DDR5 configured at 6000 MT/s in A/B slots, and a display-active RTX 5060 Ti with 16,311 MiB and driver 617.42. Actual channel mode remains unverified. [Load samples](../backend/benchmarks/paged-decode/bandwidth-link.csv) show PCIe Gen5 ×8, 180 W limit and observed clocks. The [initial preflight](../backend/benchmarks/paged-decode/initial-preflight.json) included an idle competing inference service. After verifying there were no established connections, the idle KoboldCpp worker was stopped with authorization. Available host memory rose substantially. Other desktop programs remained open. A separate CPU and GPU budget is necessary even when their combined free memory exceeds the logical payload.

At 30 tokens/s, 33.33 ms × the requested 448 GB/s peak permits 14.93 decimal GB of traffic. Rereading 18.67 GB of tensors once would require avoiding or amortizing at least 3.74 GB per step, about 20%, before KV reads and computation. This is a conditional lower bound. The [independent bandwidth probe](../backend/benchmarks/paged-decode/bandwidth.json) measured medians of 45.34 GB/s for a single CPU read loop, 28.59 GB/s host to device, 28.34 GB/s device to host and 172.70 GB/s of device copy payload, 345.40 GB/s counting reads plus writes. The measurements cannot be added together. No inference trace established sustained weight traffic, overlap, a fastest valid 31B rate or remaining milliseconds per token. The next useful test is a bounded FP16 split with global KV and a subset of layers resident on the GPU, then a matched offloaded upstream control on the same inputs.


## Results and remaining work

[Final hardware report](../backend/benchmarks/paged-decode/hardware.json) recorded 16,023,519,232 bytes of free host memory (14.92 GiB) and 13,755,187,200 bytes of free VRAM (12.81 GiB) at the companion snapshot. The host plan fell short by 9.54 GiB. All nine input hashes were verified and zero timed 31B trials ran.

The first [six-worker fixture](../backend/benchmarks/paged-decode/matched.json) ran alongside CUDA tests and experienced multi-second stock and fork stalls. Three fresh matrices ran after those tests at [one](../backend/benchmarks/paged-decode/thread-1.json), [two](../backend/benchmarks/paged-decode/thread-2.json) and [four workers](../backend/benchmarks/paged-decode/thread-4.json). All 63 attempts passed shape, wall-clock, output and dispatch checks. Background desktop activity remained and some tokenization checks overlapped the four-worker run. A single short trial per case cannot establish a speedup. At two workers the code fixture measured 61.95 tok/s for stock and 53.73 for fork paging. The latter processed 4,224 paged heads across six timed steps. The split ran 24 GPU FFNs across six steps, with 83,804,160 device weight bytes. The [separate split benchmark](../backend/benchmarks/paged-decode/ffn-split.json) recorded 96 calls across three eight-step trials.

| Feature | Verified work | Open work |
|---|---|---|
| Daily desktop | GGUF preview, recent paths, session rail, drafts, model switcher, inspector, keyboard commands, jobs and partial responses | Manual screen-reader assessment, long-duration use and other OS checks |
| Streaming | Authenticated native SSE, bounded writes, UTF-8 and stops, cancel, disconnect, unload, complete-response parity and rejected incompatible companion | Long slow-reader soak and cancellation timing inside long device calls |
| Benchmarks | Launch, repeat, cancel, export, failure state, result imports, comparison warnings and measured delivery gaps | Full qualification runs through CLI. Desktop runs a short diagnostic. Hardware identity on imports is unverified |
| Placement | Shared CPU, GPU and companion planner, live free bytes, memory deltas, selected execution and measured buffers | Per-stage allocation peaks, simultaneous draft accounting and driver fragmentation remain estimates or unavailable |
| Portable core | Strict C23 and C17 builds, ABI v1, bounded pages, reference counts, pinned readers, copy-on-write and rollback | No new GPU page kernels or asynchronous GPU page reclamation |
| Fork | Pinned CPU control, fork-off and mask-indexed FP16 CPU attention, optional in-process bridge | Dedicated fork page allocator, best upstream GPU configuration, non-greedy companion sampling |
| Weight storage | Real Q4_K and Q6_K groups reconstructed byte-for-byte. Indexed layout grew by 1.39% and 1.90%. All groups chose raw fallback | No derived cache or compressed kernel enabled. Reversible KV storage and mixed Q8/Q4 quality evaluation remain open |
| Hybrid | Decode-only CUDA FFN suffix transfers activations. Native GPU resident and CPU controls exercised | Transfers are synchronous. Overlap, queue tuning, persistent FP16 split and row partitions remain open |
| Speculation | Native CPU paged causal verifier, rewind, rejection and seeded sampling tests, acceptance and rollback telemetry | No 31B assistant timing, full distribution certification, adaptive draft selection or prompt lookup comparison |
| Calibration | Explicit settings, page-size diagnostics and CPU worker sweep | No persisted per-device tuning policy. Defaults stay conservative |
| Release | Exact workload IDs, model identity, hardware, memory gate and failure records | No valid populated 64K result, quality certification, stability trace or qualified throughput |

See [paging, numerical tolerances, compression and bandwidth measurements](../backend/benchmarks/paged-decode/README.md) and [desktop delivery evidence](../backend/benchmarks/paged-decode/desktop-diagnostic.json).

## Test and package log

All Windows logs and captures below are relative to `E:/fyodor-run`. The parent project used GCC 16.2, MinGW Makefiles, Release, extensions off and `NYA_WARNINGS_AS_ERRORS=ON`. The baseline registered 83 tests, 79 passed and four skipped. The pre-change UI suite and build passed. Core validation commands were run from the repository root.

```powershell
$env:PATH = "$pwd\.tools\w64devkit\bin;$env:PATH"
cmake -S . -B build-qualification-c17 -G "MinGW Makefiles" -DNYA_C_STANDARD=17 -DNYA_ENABLE_CUDA=OFF -DNYA_WARNINGS_AS_ERRORS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-qualification-c17 --parallel 3
ctest --test-dir build-qualification-c17 --output-on-failure
cmake --build build-qualification-c17 --target verify-cpu-only verify-without-optcpp verify-without-rocm verify-without-mlx
$runtime = "$pwd/.tools/cuda-sdk/cuda_nvrtc-windows-x86_64-13.1.115-archive"
$headers = "$pwd/.tools/cuda-sdk/cuda_cudart-windows-x86_64-13.1.80-archive/include"
cmake -S . -B build-qualification-c23 -G "MinGW Makefiles" -DNYA_C_STANDARD=23 -DNYA_ENABLE_CUDA=ON -DNYA_WARNINGS_AS_ERRORS=ON -DCMAKE_BUILD_TYPE=Release "-DNYA_CUDA_INCLUDE_DIR=$headers" "-DNYA_NVRTC_INCLUDE_DIR=$runtime/include" "-DNYA_CUDA_NVRTC_LIBRARY=$runtime/bin/x64/nvrtc64_130_0.dll"
cmake --build build-qualification-c23 --parallel 3
ctest --test-dir build-qualification-c23 --output-on-failure
cmake --build build-qualification-c23 --target verify-without-cuda verify-without-cutlass
node backend/tests/test_qualify_decode.mjs
node integration/llama/test_pair.mjs --root E:/fyodor-run
$env:FYODOR_LLAMA_LIBRARY = 'E:\fyodor-run\fork\bin\libllama.dll'
$env:FYODOR_LLAMA_PAGE_SIZE = '32'
node backend/tests/stream_http.mjs E:/fyodor-run/c23/fyodor-backend.exe .tools/tinyllama-q4_k_m.gguf llama-fyodor
$env:FYODOR_QA_PREFLIGHT = 'E:/fyodor-run/hardware-final/report.json'
$env:FYODOR_QA_MATCHED = 'E:/fyodor-run/thread-2/report.json'
node frontend/tests/native-browser.mjs E:/fyodor-run/packaging/unpacked-final/backend/fyodor-backend.exe .tools/tinyllama-q4_k_m.gguf
Set-Location frontend
node --test tests/*.test.mjs
npm run build
```

| Check | Result | Evidence |
|---|---|---|
| Strict C17 CPU | 85 passed, four provider skips | `strict17-final.log` |
| C23 CUDA | Full run 202 passed and seven skips. Latest focused run 15/15 after fallback, split and Unicode work | `win23-tests.log`, `strict23-retest.log` |
| Clang C23 with ASan and UBSan | First focused run 20 passed, two skips. Latest focused run 12/12 | `asan-tests.log`, `asan-final.log` |
| Removal copies | CPU-only and copies without CUDA, optional C++, ROCm, MLX or CUTLASS passed. CUTLASS removal ran 262 with five skips | `standalone.log`, `removal.log`, `removal-c17.log`, `verify-rocm-final.log`, `removal-cutlass.log` |
| Stock and fork | Both passed upstream quantization, RoPE and 108/108 GGUF checks. Full upstream suite was not run | `upstream-tests.log` |
| HTTP | Native and companion stream parity, cancel, disconnect and unload recovery, stock DLL rejection followed by working native generation | `stream/nya-paged.log`, `stream/companion.log`, `stream/stock-rejected.log` |
| Frontend | 104 Node tests and production build passed. Chrome exercised ten themes, 390 px, keyboard scrolling, focus, reduced motion, Stop, drafts, code overflow, inspector, both engines and report imports | `ui/node-complete.log`, `ui/vite-final.log`, `ui/regression8.log`, `ui/verified.log`, `ui/verified/` |
| Windows package | Tauri NSIS archive test, extracted hashes and CLI startup passed | `packaging/build.log`, `packaging/verified.csv`, `packaging/test.log`, `packaging/desktop-verify.log` |

The native tests skipped unavailable ROCm and MLX hardware and optional cuBLAS/CUTLASS integrations where applicable. Earlier Windows console and store tests were intermittent under concurrent load. The final serial runs passed. A CMake subprocess initially decoded a Unicode filename with the wrong code page. Specifying UTF-8 fixed it and the test checks the actual returned filename.

The packaging build ran from a separate staging copy with explicit C23 sidecars, MSVC 14.44.35207, SDK 10.0.18362.0 and `npm.cmd run desktop:build -- --bundles nsis --ci --no-sign -- --locked --offline`. During verification the Python launcher provisioned a temporary 3.15 runtime and removed previous user registrations and shortcuts. The temporary runtime was removed. Python 3.10 and 3.14 registrations, all seven shortcuts, alias files, original executable targets and the default 3.14.3 selection were verified after restoration. Regenerated timestamps or shortcut metadata may differ.

If admission fails, inspect `fyodor-plan MODEL 66080 llama-fyodor`, free memory and rerun the same protocol. The inspector also previews smaller contexts explicitly. Those runs are ineligible for 64K. A companion error calls for checking the absolute path, matching GGML dependencies and ABI. Leave the variable unset for native-only startup. Never combine diagnostic rates from different workloads or KV formats.
