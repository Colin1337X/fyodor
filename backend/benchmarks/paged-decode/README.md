# CPU decode experiments, 17 December 2026

The later [four-model comparison](../../../docs/FOUR_MODEL_PARITY.md) uses a stock llama.cpp CUDA control and 65,536 input tokens.

**See the [31B CPU/CUDA split results](../../../docs/SPLIT_64K.md) for the later 65,536-token runs.** The earlier CPU baselines in this directory used TinyLlama for timing. The initial 31B tests checked metadata, a storage sample, memory admission and nine exact-length inputs across three tokenizers. See the [baseline execution log](../../../docs/DECODE_EXECUTION.md) and [initial hardware evidence](hardware.json).

## Run the paged path

Build the native CPU configuration from the repository root with GCC 16.2. These PowerShell examples use MinGW Makefiles.

```powershell
cmake -S . -B build-c23 -G "MinGW Makefiles" -DNYA_C_STANDARD=23 -DNYA_WARNINGS_AS_ERRORS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-c23 --parallel 3
ctest --test-dir build-c23 -R 'paged|benchmark-cli|inference-session-parity|inference-cpu|generate-native-gguf|validate-gemma-graphs' --output-on-failure
$env:NYA_CPU_THREADS='4'
$env:NYA_CPU_BATCH='32'
$env:NYA_KV_TYPE='f32'
foreach ($size in 0,16,32,64) {
    ./build-c23/fyodor-bench -m .tools/tinyllama-q4_k_m.gguf -b cpu -p 32 -n 8 --context 32 -r 3 --warmup 1 --page-size $size --json
}
```

Set `NYA_PAGE_SIZE` to 16, 32 or 64 before starting the native backend for CPU F32 text sessions. Unset it or use 0 for the existing contiguous path. Paging rejects requests combining it with GPU execution, TurboQuant or multimodal prefill. The model's context and precision stay unchanged. The shared library can be built alone from `backend/decode`. The public header documents its synchronous ABI, caller-owned buffers and pinning protocol.

Each owning layer reserves a pair of bounded arenas. Shared layers use the source layer's table. Full attention retains every row. Local attention retains at least its window and 32 rollback rows when available. It reserves up to two windows or the window plus rollback, tile and rounding space, whichever is larger, capped by rounded sequence capacity. The extra space amortizes compaction at prefill tile boundaries. The same arena supports the existing batched projections and attention kernels. Decode traverses physical pages in logical order with a running softmax. It never gathers the full history. Page counts and bytes describe reserved payload, excluding table metadata and allocator overhead.

Also set `NYA_SPECULATIVE_BATCH=1` to verify multiple draft positions in a causal CPU tile on eligible dense paged models. Supply a compatible draft in the usual request. The existing distribution before the first proposal remains intact. A rejected suffix is rewound before processing the replacement. When every proposal is accepted the final normalized target state is available for the next MTP step. A single proposal, known first-token rejection or missing batched CPU kernels uses serial verification. Serving metrics expose actual verification batches, time, rollback and paged head calls. This path is experimental and has no measured end-to-end speedup on the release model.

## Correctness and sizing

The 11 targeted tests above passed under GCC 16.2 C23 Release with warnings as errors and Clang 23.1 C17 Debug with AddressSanitizer and UndefinedBehaviorSanitizer. The pool tests include reference-counted tail copies, exhaustion while a reader pins pages, stale rows, abort, commit, window wraparound, masked F16 rows with transposed values and a double-precision oracle with absolute tolerance 2e-6. The session tests use the existing scaled logit tolerance 5e-4 and cache tolerance 1.5e-4 times one plus the reference magnitude. Verification tests cover 17 per-position output distributions, rewind and replacement. The MTP fixture checks greedy windows 1 through 8 and 16 seeded sampling runs. The ordinary draft test includes 32 seeded serial versus batch comparisons and a 4,096-seed sampling check.

[CPU paged logits](paged-parity.txt) differed from the scalar oracle by at most 4.18e-7 in these synthetic fixtures. The existing CUDA resident path was compared separately against the same scalar oracle on the [256-wide](cuda-fixture-2.txt) and [512-wide](cuda-fixture-3.txt) inputs with maximum absolute error below 6.56e-7. These CUDA checks exercise existing accelerator kernels. Reproduce with `nya-test-inference --paged-shapes PATH` on CPU with two threads and batch 17, then invoke the CUDA-enabled `nya-test-inference PATH-2.gguf resident` and `PATH-3.gguf` with `NYA_COMPUTE=cuda`.

For the 18,687,062,176-byte local Gemma 4 QAT file, the native planner reported 50 sliding layers, a 1,024-row window and 10 global layers. At capacity 66,048 and page size 32 the estimated F32 KV allocation dropped from 119,034,347,520 bytes contiguous to 14,176,747,520 bytes paged. The logical active payload is 12,499,025,920 bytes. The current machine did not have sufficient free RAM for this CPU plan. Those values are estimates before generation.

## Independent bandwidth calibration

The [standalone Windows probe](../../../CUDA/bandwidth_probe.c) uses the CUDA driver directly. It does not run during inference. It keeps one 128 MiB pinned host allocation and two 128 MiB device allocations. The CPU reads and sums the pseudorandom buffer on one thread. CUDA copies run in a single nonblocking stream with synchronization before timing and after the last copy. The wall clock includes submission and final synchronization. Initialization, first touch, clearing the destination, checksum validation, extra readback and one warmup batch per mode are outside each timed interval.

[Raw trials](bandwidth.json) contain five wall-clock samples per mode and GPU event durations. All checksums passed. [Concurrent telemetry](bandwidth-link.csv) recorded an RTX 5060 Ti on PCIe 5.0 ×8, driver 617.42, a 180 W power limit and an active display. The final telemetry record ended before the display field, which is left empty. Telemetry is sampled across the short run and cannot separate individual phases.

| Operation | 128 MiB passes per trial | Median payload GB/s | Median logical traffic GB/s |
|---|---:|---:|---:|
| Single-thread CPU read | 4 | 45.34 | 45.34 |
| Pinned host to device | 12 | 28.59 | 28.59 |
| Device to device | 32 | 172.70 | 345.40 |
| Device to pinned host | 12 | 28.34 | 28.34 |

Rates use decimal GB and synchronized wall time. Device copy traffic counts a source read and a destination write per byte. PCIe traffic counts the one-way payload. These are logical rates and do not measure physical DRAM transactions, kernel efficiency or overlap. A 33.33 ms interval at the observed H2D median carries about 0.95 GB of payload, before accounting for any other work. The rates cannot be summed to predict model throughput.

Build with GCC 16.2 using an installed CUDA 13.1 header. The binary dynamically loads the system driver. To capture link telemetry, run the last command in another terminal during the probe and stop it with Ctrl+C.

```powershell
$include='.tools/cuda-sdk/cuda_cudart-windows-x86_64-13.1.80-archive/include'
gcc -std=c23 -O3 -march=native -Wall -Wextra -Wconversion -Wshadow -Werror -isystem $include CUDA/bandwidth_probe.c -o build-c23/bandwidth-probe.exe
./build-c23/bandwidth-probe.exe | Set-Content -Encoding utf8 build-c23/bandwidth.json
nvidia-smi --query-gpu=timestamp,name,driver_version,pcie.link.gen.current,pcie.link.width.current,clocks.current.sm,clocks.current.memory,power.draw,power.limit,memory.free,display_active --format=csv -lms 250
```

## Short fixed-ID timings

Windows, Ryzen 5 9600X, four CPU threads, one warmup and three trials, TinyLlama SHA-256 `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`. Each decode trial feeds eight predetermined IDs after 32 untimed prefix tokens. Timing excludes sampling, tokenization and delivery. The first numeric column is a separate prompt-only test.

| Raw evidence | Prompt tokens/s | Decode steps/s, mean ± SD | Paged heads in timed decode | Paged KV bytes |
|---|---:|---:|---:|---:|
| [Contiguous](page-0.json) | 136.30 | 34.70 ± 4.45 | 0 | N/A |
| [16 rows](page-16.json) | 92.62 | 35.49 ± 5.35 | 16,896 | 2,162,688 |
| [32 rows](page-32.json) | 99.46 | 35.77 ± 2.68 | 16,896 | 2,883,584 |
| [64 rows](page-64.json) | 101.57 | 23.89 ± 5.28 | 16,896 | 2,883,584 |

These brief runs shared a busy host with other workloads. The prompt slowdown and the 64-row result warrant an isolated repeat. The small differences at 16 and 32 rows fall within run-to-run variation. Paging remains off by default.

## Lossless storage probe

The [offline C probe](weight_probe.c) maps a GGUF read-only through the native inspector. It selects one deterministic stripe per tensor by hashing the tensor name and sampling up to 32 groups of eight blocks. This samples tensors equally and does not predict a whole-model ratio. Each group preserves the original scale and minimum metadata. The most frequent contiguous band maps to 7 or 31 common codes, with a reserved escape and an original-width exception stream. Every candidate is decoded and byte-compared, including losing candidates. Truncated encodings must fail. The experimental layout includes a 16-byte random-access entry with offset, length, encoding, base and checksum, plus 32-byte payload alignment. It reuses the canonical tensor directory.

| Evidence | Class | Groups | Sample bytes | Layout bytes | Change |
|---|---|---:|---:|---:|---:|
| [TinyLlama](tinyllama.json) | Q4_K | 4,320 | 4,976,640 | 5,045,760 | +1.39% |
| [TinyLlama](tinyllama.json) | Q6_K | 672 | 1,128,960 | 1,150,464 | +1.90% |
| [Gemma 4 31B QAT](gemma4-31b-qat.json) | Q4_K | 11,360 | 13,086,720 | 13,268,480 | +1.39% |
| [Gemma 4 31B QAT](gemma4-31b-qat.json) | Q6_K | 1,792 | 3,010,560 | 3,067,904 | +1.90% |

**All groups selected raw fallback.** This codec failed the 15% savings hypothesis. The JSON includes original symbol entropy, metadata, escape counts and eight hot-buffer read/check rounds. Q6_K has no separate minimum. The timings include materialization and byte comparison, with a checksum on the first round. They measure indexed access to the chosen layout. No compressed kernel or derived cache was enabled.

```powershell
$b='build-c23/backend'
gcc -std=c23 -O3 -I backend/core -I backend/include backend/benchmarks/paged-decode/weight_probe.c "$b/libnya-engine.a" "$b/decode/libfyodor-decode.a" -lbcrypt -o build-c23/weight-probe.exe
./build-c23/weight-probe .tools/tinyllama-q4_k_m.gguf
./build-c23/weight-probe E:/models/Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf
```
