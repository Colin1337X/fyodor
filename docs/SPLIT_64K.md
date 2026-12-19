# Running Gemma 4 31B at 65,536 tokens on one RTX 5060 Ti

This page covers single-model generation. See the [four-model benchmark](FOUR_MODEL_PARITY.md) for the later matched llama.cpp control with MTP, the image projector and Nomic.

**It fits. It misses 30 tokens/s.** On 17–18 December 2026 the pinned Fyodor CUDA fork completed five timed trials per workload, with 512 measured outputs per trial. It committed 7,680 timed tokens in 2,584.90 seconds of decode. The per-workload medians determine the result.

| Workload | Five trials in order, tokens/s | Median tokens/s | Median prefill s | Gap p50 / p95 ms | Longest gap ms | Result |
|---|---|---:|---:|---:|---:|---|
| Prose | 2.759, 3.015, 3.005, 3.013, 3.028 | 3.013 | 246.48 | 331.27 / 367.08 | 789.29 | FAIL |
| Code | 2.744, 3.025, 2.958, 3.023, 3.031 | 3.023 | 244.52 | 332.48 / 376.17 | 988.71 | FAIL |
| Retrieval | 3.003, 3.001, 3.007, 2.974, 3.025 | 3.003 | 245.35 | 331.78 / 346.37 | 528.43 | FAIL |

Each measured trial began at logical depth 65,536 and ended at 66,048. The first continuation token was selected outside timing. Median handoff took 0.75–0.88 ms. The [audit](../backend/benchmarks/paged-decode/split-64k/audit.json) found one stable output hash per workload across both sessions. All five retrieval continuations returned the exact requested code before the first turn boundary. This is one repeated lookup at 90% depth. It does not measure broad retrieval accuracy.

The first session was interrupted at 32,768 input tokens in its first timed retrieval attempt. There was no decode result for that attempt. The resumed session revalidated the original two timed rows and three warmups, repeated all three warmups, and finished the remaining 13 timed rows. Six warmups are excluded. The two sessions took place on successive days, with different desktop activity. The second session ran with Wallpaper Engine paused. Both sessions used the same driver binary, libraries, model, inputs, policies and hardware. Offline builds finished before the timed trials.

The [complete timing rows and hardware summaries](../backend/benchmarks/paged-decode/split-64k/results.json) and [desktop import](../backend/benchmarks/paged-decode/split-64k/report.json) are included here. The original process samples, driver JSON and logs are in [the first session](E:/fyodor-run/split/primary) and [the combined run](E:/fyodor-run/split/continued). The second directory includes the revalidated driver records from the first. The runner's exit code 1 records the rate miss. The underlying driver exited cleanly.

### Where time and memory went

The fork reused the tied output table and allocated 13,118.05 MiB of CPU weights. The GPU held 4,688.27 MiB of weights, 6,380 MiB of KV and 310.14 MiB of compute buffers. Peak process working set was 13.54 GiB. The minimum sampled free capacities across both sessions were 2.83 GiB RAM and 1,915 MiB VRAM. These are machine-wide samples, separate from the buffer counts.

Across 169 samples inside timed decode, median GPU utilization was 20%. The median CPU consumption over the 15 timed windows was 3.75 cores with four worker threads. Within each window the driver's cumulative read byte counter stayed flat from the first interior sample to the last. Interior samples exclude one second at each boundary. This points to substantial host work and rules out continuous model-file reads in those intervals. These counters cannot isolate kernel time or measure DRAM or PCIe traffic.

Reading the 13,118.05 MiB host weight allocation once per token at 30 tokens/s would require about 413 GB/s of host bandwidth. The [separate CPU read probe](../backend/benchmarks/paged-decode/bandwidth.json) measured 45.34 GB/s. The estimate is conditional on reading those weights every step. Even the fastest workload median needs a reduction of 297.44 ms/token to reach 33.33 ms/token. The next useful experiment is batched verification of multiple draft tokens per read of the host feed-forward projections, measuring acceptance, rollback and full end-to-end cost. No draft acceleration, matched CUDA stock speedup, custom paged CUDA execution or quality parity is claimed here.

## Machine and inputs

The selected file is `Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf`, 18,687,062,176 bytes, SHA-256 `71667f9e601a4b914a98425c59150b731f6e15d260d661dbd1f1ee07469fc7db`. The Unsloth IT reference in the project brief has a different checksum. Its gate remains **UNVERIFIED**.

The PC has a Ryzen 5 9600X, 32 GB of RAM and a 16 GB GeForce RTX 5060 Ti. This is an interactive Windows machine. The runner records live memory, driver information and 15-second resource samples. Free VRAM is system-wide. Sample extrema cannot capture every transient allocation.

Each input has exactly 65,536 IDs including the chat template and special tokens. [Workload construction](../scripts/prepare_decode_suite.py) uses distinct technical prose, source code and a retrieval task with a key near 90% of the prompt. They were held out from the implementation fixtures. Pretraining overlap is unknown. The driver checks the token sequence against the suite manifest plus the stock, fork and native tokenizers before measuring.

## What runs

* `host-ffn` maps attention in all 60 layers and all FP16 KV buffers to CUDA. Feed-forward projection weights and the tied embedding/output table stay on the CPU. The scheduler can offload operations during large-batch prefill. Single-token generation uses four CPU threads.
* A numeric policy places that many final repeating layers and their KV on CUDA. Earlier layers and their KV run on the CPU. The output projection remains on the CPU. The layer count passed to llama.cpp includes the output slot.
* Both use FP16 flash attention, 50 sliding-window layers and 10 full-context layers. The 512-token microbatch and padded cache allocate 66,304 positions and 6,380 MiB of KV in total. The sliding windows follow Gemma's architecture. There is no context shift. This route leaves the experimental CPU page operator disabled.

## Desktop

On this machine run [Start-Fyodor-Split.cmd](E:/fyodor-run/split/desktop-snow/Start-Fyodor-Split.cmd). In Models choose `llama-fyodor`, select the GGUF and inspect placement before loading. Send a message in Chat. The Memory panel displays estimated CPU and CUDA allocations separately from the last request's execution and KV bytes. The desktop opens the companion on demand and reloads the model per request. Expect a substantial cold start from a hard drive. The 64K job runs from the command line and the desktop imports its report.

The [launcher](../scripts/Start-Fyodor-Split.cmd) sets variables only for the launched process tree. It sets the base native provider to CPU for model inspection and tokenization. The companion uses CUDA. Place it beside `fyodor-desktop.exe` with the native executables in `backend` and the five linked llama/ggml DLLs plus three NVIDIA runtime DLLs in `llama`. Keep dependencies from the same build together. The executable is unsigned. The prior CPU installer remains separate. Run the executable without the launcher in a clean environment to omit the companion.

The [snow leopard SVG](../frontend/app-icon.svg) is the source for the navigation mark, assistant avatar, empty chat, favicon and generated operating system icons. From `frontend`, run `npm run tauri -- icon app-icon.svg --output src-tauri/icons` after changing the vector. The Tauri build script watches that directory so Windows resources refresh on incremental builds.

With split execution enabled the desktop allows up to 60 seconds for backend startup. Two cold launches of the backend during concurrent disk activity hit the test harness's earlier 15-second limit. If startup still times out, check that the DLLs are present and the drive is responsive. For the measured configuration, keep `FYODOR_UBATCH=512` and `FYODOR_LLAMA_PAGE_SIZE=0`. Make sure no other inference worker is holding the GPU. Browser and game launcher working sets were trimmed before this run to make headroom. Wallpaper Engine was paused for the continuation and resumed after it finished.

### Verification on this PC

| Check | Evidence |
|---|---|
| C17 compatibility | 85 tests passed and four unavailable ROCm or MLX hardware checks skipped |
| C23 regression set | 14 focused tests passed |
| Python checks | Seven memory planner tests including the real GGUF, six split driver and recovery tests and three qualification tests passed |
| Frontend | 106 tests passed. The [live browser check](E:/fyodor-run/split/final-verified.log) exercised TinyLlama generation, cancellation, measured CUDA execution, report import and 10 palettes |
| App presentation | [Snow leopard chat](E:/fyodor-run/split/ui-verified/native-leopard-chat.png), [memory inspector](E:/fyodor-run/split/ui-verified/native-companion.png) and [31B report in Benchmarks](E:/fyodor-run/split/ui-verified/native-import-hardware.png) |

The 31B timing runs used the command-line driver. The small-model UI checks used the same packaged backend and CUDA libraries. The imported report presents each median alongside the missed threshold. The existing Windows installer was left unchanged.

## Placement diagnostics

These two cold pre-screening trials used the local b10809 CUDA release, identical prose input IDs and the selected GGUF. The older loader duplicated the tied table on the CPU. Some compilation ran during prefill and stopped before timed decode. These rows are excluded from the primary medians.

| Policy | Prefill s | 512 output s | tok/s | Gap p50 ms | p95 ms | Max ms |
|---|---:|---:|---:|---:|---:|---:|
| [GPU attention and KV](../backend/benchmarks/paged-decode/split-64k/b10809-host-ffn.json) | 268.23 | 191.57 | 2.673 | 370.50 | 402.82 | 491.85 |
| [Last 29 layers on GPU](../backend/benchmarks/paged-decode/split-64k/b10809-layers29.json) | 273.58 | 441.80 | 1.159 | 857.32 | 938.08 | 1,323.41 |

The 29-layer trial placed 3,214 MiB of FP16 KV in host memory and 3,166 MiB on the GPU. The faster policy kept all 6,380 MiB on the GPU. The two continuations have different SHA-256 hashes. The hash difference alone cannot identify a numerical tie or establish correctness. Neither diagnostic provides a matched speedup against the pinned stock engine.

## Reproduce the run

Start in the Fyodor checkout in PowerShell. Build the [pinned source pair](../integration/llama/README.md) and [CUDA companion](../integration/llama/CUDA-WINDOWS.md) first. The local drive already has the CUDA DLLs, native CUDA planner, CPU tokenizers and suite. On a fresh machine, run the bootstrap before building the companion, then generate the suite. Change the drive letters to suit the installation.

```powershell
$root = 'E:/fyodor-run'
$model = 'E:/models/Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf'
python -B scripts/bootstrap_decode.py --root $root --cuda --jobs 2
# Build the CUDA DLLs using integration/llama/CUDA-WINDOWS.md.
python -B integration/llama/build_split.py --root $root --engine fork
# Only if the suite is absent
python -B scripts/prepare_decode_suite.py --root $root --model $model
```

To run all three workloads with the existing build and suite, close other model servers and leave the GPU free.

```powershell
python -B scripts/run_split.py --root $root --model $model --suite "$root/heldout" --engine fork --split host-ffn
```

Use `--case prose --diagnostic` for one cold attempt. Use `--split 29` for the layer split. The older Windows CUDA binaries require a separate `--engine b10809` driver built with their own headers. The pinned control requires a separate `--engine stock` build. Each invocation writes a fresh evidence directory. The runner checks the model hash, matching driver source and runtime DLL hashes, reserves host and device memory independently, and rejects unconfirmed placement or a changed model.

Each configuration predeclares one warmup and five timed trials per workload in round-robin order. The diagnostic mode skips warmup and has one trial. Only weights are reused. Every new trial clears KV data and metadata and must start at depth zero. At depth 65,536 the runner synchronizes and selects the first greedy token outside timing. It measures 512 subsequent committed outputs through the last synchronization, finishing at 66,048. The first maximum wins ties. EOS does not shorten fixed-length timing. Times include greedy selection and transfers in the decode loop. TTFT starts at prefill and excludes model loading. Gaps are engine intervals. Client streaming and task accuracy require separate checks.

Each run saves `results.json` with hashes, settings, detailed timings, attempts, placement and resource summaries. `attempts.jsonl` contains the completed attempt records. `run.log` contains device allocations and logical cache depths, `monitor.jsonl` contains raw samples and `report.json` is a small import for Benchmarks. Generated IDs stay in the local driver records. A measured median below 30 tokens/s on any workload rules out a pass. The process exits 1 for a throughput miss, 2 for a run error and 0 for a completed run without a confirmed miss. Exit 0 alone cannot certify the release.

### Recover an interrupted primary run

Add `--resume "$root/split/primary"` to the same hardware command, leaving the original evidence untouched. The runner requires a complete warmup set and a prefix of the declared measured order. It checks the model, input IDs, engine and library hashes, placement, machine identity and original driver records. It carries the verified rows into a fresh directory, logs the interrupted attempt under `previous_sessions`, runs fresh warmups for every workload and continues from the first incomplete timed trial. It also compares the continuation hashes across sessions. Keep the earlier directory for its raw hardware samples.

To audit this run, use the local driver records and suite. This checks timing arithmetic, resets, the count of committed tokens, the order of trials and the retrieval output. It reloads the vocabulary and hashes the model without generating new tokens.

```powershell
python -B scripts/audit_split.py --root $root --model $model --suite "$root/heldout" --run "$root/split/continued"
```
