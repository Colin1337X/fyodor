# Four-model llama.cpp parity at 65,536 input tokens

**The Fyodor CUDA fork reached baseline parity on this PC. The 30 tok/s target remains unmet.** The baseline check requires five matched continuations and identical speculative commit groups per workload, plus a Fyodor median at least as fast as upstream on each workload. The [audit](../scripts/audit_parity.py) checks the raw driver records, model and binary identities, device placement, activity of the two encoders, timers and process logs.

## Screened results, 18–19 December 2026

All 15 pairs matched on the complete token sequence and the size of every MTP commitment. Both engines returned the exact requested code before the first turn boundary in all five repeats of the same lookup at 90% depth. The table uses five eligible trials per workload per engine. The stock and Fyodor columns give median committed tokens per second.

| Workload | Stock llama.cpp | Fyodor | Gain | p95 gap, stock → Fyodor | Fyodor ms/token above budget |
|---|---:|---:|---:|---:|---:|
| Prose | 4.816 | 6.416 | 33.2% | 573.65 → 458.78 ms | 122.54 |
| Code | 4.840 | 6.392 | 32.1% | 573.44 → 450.14 ms | 123.12 |
| Retrieval | 6.434 | 8.504 | 32.2% | 575.84 → 448.52 ms | 84.26 |

Fyodor's median verification times fell from 102.98 to 76.84 s for prose, 102.50 to 76.84 s for code and 77.06 to 57.77 s for retrieval. Median prefill took 240.76–248.07 s on Fyodor and 243.71–244.49 s on stock. Median handoff took 0.75–0.86 ms. The shortest observed overlap of both encoder calls during a selected decode was 58.916 ms.

Open [the comparison](../backend/benchmarks/paged-decode/four-model/comparison.json) in Run → Benchmarks → Import result. Earlier desktop builds can import [the compact six-row report](../backend/benchmarks/paged-decode/four-model/report.json). The [original comparison](../backend/benchmarks/paged-decode/four-model/original.json) and [timing rows](../backend/benchmarks/paged-decode/four-model/) preserve the primary runs. The [local run directory](E:/fyodor-run/parity) includes all raw driver IDs, logs and device samples.

## Original five-trial comparison

These are the complete results from 18 December 2026, including trials under memory pressure. Each column gives the median of five decode rates in committed tokens per second. The speed ratio divides the two medians.

| Workload | Stock llama.cpp | Fyodor | Ratio | Identical tokens | Identical commit groups |
|---|---:|---:|---:|---:|---:|
| Prose | 4.784 | 6.416 | 1.341× | 2,560 / 2,560 | 5 / 5 trials |
| Code | 4.840 | 6.375 | 1.317× | 2,560 / 2,560 | 5 / 5 trials |
| Retrieval | 6.387 | 8.357 | 1.309× | 2,560 / 2,560 | 5 / 5 trials |

Each pair also agreed on the first, untimed continuation token. All three warmup pairs agreed. The 7,680 measured tokens took 1,548.604 seconds on stock and 1,172.308 seconds on Fyodor, excluding model loading, prefill and warmups. The full process ran stock first and Fyodor second on an interactive PC. Desktop activity and available memory varied between sessions.

| Workload | Build | Prefill s | Time to first token s | Decode s | Draft s | Verify s | p95 gap ms | Max gap ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Prose | Stock | 244.489 | 244.490 | 107.028 | 3.235 | 103.812 | 694.52 | 998.02 |
| Prose | Fyodor | 248.067 | 248.068 | 79.806 | 3.160 | 76.844 | 527.34 | 3,908.59 |
| Code | Stock | 243.707 | 243.708 | 105.788 | 3.156 | 102.498 | 692.30 | 910.36 |
| Code | Fyodor | 246.944 | 246.945 | 80.308 | 3.136 | 77.475 | 520.28 | 739.71 |
| Retrieval | Stock | 244.231 | 244.232 | 80.167 | 2.492 | 77.667 | 700.03 | 949.48 |
| Retrieval | Fyodor | 244.956 | 244.956 | 61.265 | 2.347 | 58.857 | 474.31 | 963.77 |

Durations are independent medians. Gaps pool 2,560 deliveries per row. Each verified group becomes available together, so tokens within a burst have zero additional delay and the median gap is zero. A final synchronization and wait for the auxiliary jobs is charged to the last gap. The p95 and maximum describe visible stalls better than the median here. The clock uses Windows QueryPerformanceCounter through `llama_time_us`. The earlier short dispatch probes and an initial load stopped before warmup used a different timer and are excluded.

## Handling competing GPU activity

A competing game client used RAM, GPU time and VRAM during the stock run. A [screening rule](../backend/benchmarks/paged-decode/four-model/selection.json) was recorded after that contention appeared and before the candidate and supplemental runs. The original results above retain every timed attempt. The second analysis screens the entire attempt including prefill for any 15-second sample below 900 MiB of free VRAM. Each workload uses the first five eligible rows in execution order on each engine. No speed threshold is used for selection.

Numbering starts at zero and includes one warmup per workload at the start of each process. The screen excludes stock timed rows 5–9 and Fyodor timed rows 3–5. The replacement plan adds two rounds on stock and one on Fyodor with fresh warmups. Free VRAM is a system-wide signal. Sampling can miss brief contention and cannot establish physical residency throughout each kernel.

The supplemental stock rows had at least 1,854 MiB free during timing. The supplemental Fyodor rows had at least 1,695 MiB. Stock code row 25 was eligible and unused because five earlier eligible results already existed. The audit reconciles all 51 raw attempts, including all warmups and extra rows, with the original output hashes.

## What the baseline measures

The [stock control](../integration/llama/stock/README.md) uses the unmodified llama.cpp source at `0c4e8c850d34eaa7e6db4760ed764a3ade667f28`. A [shared C++ driver](../integration/llama/parity_driver.cpp) exercises its public APIs and the [Fyodor fork](../integration/llama/manifest.json) under the same settings. The fork build additionally reads allocation counters. Of nine loaded inference and runtime DLLs, only `llama.dll` and `ggml-cpu.dll` change. The CUDA, GGML base, mtmd and NVIDIA binaries match byte for byte. This test measures the benchmark driver. Desktop chat, the independent native engine and llama-server defaults have separate execution paths.

The owner selected these four GGUFs. The [input manifest](E:/fyodor-run/parity/inputs/manifest.json) records their full checksums, sizes, modification times and the hash of each token sequence.

| File | Use |
|---|---|
| `Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf` | One target stream, four threads, host FFNs and tied output, CUDA attention and KV |
| `mmproj-Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-BF16.gguf` | One CPU thread, image projection |
| `mtp-gemma-4-31B-it.gguf` | CUDA assistant sharing the target KV, three proposals per full step |
| `nomic-embed-text-v2-moe-q8_0.gguf` | One CPU thread, non-causal mean-pooled embeddings |

* Each process loads all four models together. The [auxiliary probe](../integration/llama/parity_aux.h) projects a 480 × 336 RGB test pattern to 70 vectors of width 5,376 and embeds a 19-token query to 768 dimensions. It runs before and after the sequence and once during every decode. Both encoders must overlap each other inside the generation interval and finish before the timer stops. Their outputs must match their own first run at cosine similarity ≥ 0.99999. The encoder calls run independently of the text prompt. These checks cover concurrent requests and repeatability. They do not measure sustained encoder throughput, semantic quality or simultaneous execution of four individual kernels.
* Each process warms up once on each workload, then runs prose, code and retrieval in order per round. Every attempt clears KV, starts at depth zero and performs a fresh 65,536-token prefill in microbatches of 512. The [held-out inputs](../scripts/prepare_decode_suite.py) include the chat template and special tokens. The preparation tool compares token IDs across three tokenizers. Pretraining overlap is unknown.
* The first target continuation token is selected outside the decode timer. A trial measures the next 512 greedy outputs, ending at logical depth 66,048 with capacity 66,304. The [MTP loop](../integration/llama/mtp_greedy.h) commits only target-verified predictions plus a correction or bonus. It rolls back unused positions. The fixed length includes tokens after a turn boundary. In particular, the retrieval answer ends at generated index 14, counting the untimed token as index zero. Most of that workload's throughput comes from subsequent generation. The lookup score stops at the first boundary.
* This parity result compares the same MTP algorithm on both builds. The previous [single-model split](SPLIT_64K.md) used target-only decoding. The original stock MTP prose continuation agreed with that earlier run for 112 IDs before diverging. No general equivalence to non-MTP generation or to another 31B checkpoint is established.

## Machine and cost

Windows 11 Pro, Ryzen 5 9600X, two 16 GiB DIMMs configured at 6,000 MT/s, RTX 5060 Ti with 16,311 MiB reported VRAM, driver 617.42, display enabled and 180 W power limit. DIMM labels indicate channels A and B. Active channel mode was unverified. Under load the link reached PCIe Gen 5 ×8. Peak working sets in the original stock and candidate processes were both 15.52 GiB. Sampled free RAM fell to 1.94 GiB and 0.43 GiB respectively, and free VRAM to 507 and 95 MiB.

The target placed 13,118.05 MiB of weights on the CPU, 4,688.27 MiB on CUDA and 6,380 MiB of FP16 KV on CUDA. Flash attention was enabled, with sliding windows on 50 layers and full attention on ten. CUDA target compute buffers totaled 310.14 MiB. The assistant used 251.93 MiB of CUDA weights. The projector and Nomic ran on the host. Both builds set `GGML_OP_OFFLOAD_MIN_BATCH=32`.

| Per timed trial | Accepted / proposed | Verification cycles | Outputs per cycle | Fyodor four-column operations |
|---|---:|---:|---:|---:|
| Prose | 324 / 561 | 188 | 2.72 | 33,847 |
| Code | 325 / 558 | 187 | 2.74 | 33,666 |
| Retrieval | 372 / 419 | 140 | 3.66 | 25,159 |

The [four-column kernel](../integration/llama/zen/README.md) reuses each decoded quantized block across the four input columns of a full verification step. The AVX-512 VNNI dispatch counter confirmed 181 matrices per full step on the candidate and zero custom calls on stock. The narrow tail uses upstream dispatch. Most of the measured improvement came during verification. The separate CPU matrix tests also showed gains. Desktop load differences prevent assigning the entire end-to-end change to the kernel.

At 30 tok/s the budget is 33.33 ms per delivered token. If each full verification rereads the 13,118.05 MiB host allocation once, even perfect acceptance at four outputs per pass calls for 103.2 GB/s. At the observed acceptance, the corresponding estimates are 151.5, 150.7 and 112.8 GB/s. The [separate CPU read probe](../backend/benchmarks/paged-decode/bandwidth.json) measured 45.34 GB/s. These are conditional estimates for this placement and proposal width. A wider verification strategy or different weight placement would need its own matched baseline and quality checks.

## Reproduction

Use a fresh build root for a rebuild. Follow the [pinned bootstrap](../integration/llama/README.md), [Windows CUDA setup](../integration/llama/CUDA-WINDOWS.md), [control build](../integration/llama/stock/README.md) and [kernel build](../integration/llama/zen/README.md). Prepare the [tokenizer suite and planner](SPLIT_64K.md) first. The staged binaries, held-out suite and prepared IDs already exist under `E:/fyodor-run` on the test machine. The commands below assume PowerShell 7 from the repository root.

```powershell
$env:PATH = "$PWD\.tools\w64devkit\bin;$env:PATH"
$root = 'E:/fyodor-run'
$models = 'E:/models'
$p = "$root/parity"
# Only when preparing a fresh build
python -B integration/llama/build_parity.py --root $root stock zen fork
python -B scripts/prepare_parity.py --root $root --models $models --suite "$root/heldout" --out "$p/inputs"
```

Run sequentially on an idle machine. Each output directory must be new. The runner exits with 1 when a measured median fails the 30 tok/s goal, 2 for a run error and 0 for normal completion without a recorded failure. Check the exit code and the results after each run. A shorter diagnostic cannot establish a release pass.

```powershell
$run = @('--root', $root, '--models', $models, '--widths', '3')
python -B scripts/run_parity.py @run --variant stock --out "$p/stock-qpc"
python -B scripts/run_parity.py @run --variant zen --out "$p/fyodor-qpc" --reference "$p/stock-qpc"
$audit = @('--root', $root, '--models', $models, '--suite', "$root/heldout",
           '--stock', "$p/stock-qpc", '--candidate', "$p/fyodor-qpc")
python -B scripts/audit_parity.py @audit --out "$p/original.json"
```

For the observed contention, keep the original [selection file](E:/fyodor-run/parity/selection.json) and the replacement runs with the raw reports. The full audit also rehashes all four GGUFs and staged binaries, re-tokenizes the prompts with the stock vocabulary and checks the first retrieval answer. The audit exits with 1 on a baseline parity miss. The 30 tok/s result is recorded separately.

```powershell
python -B scripts/run_parity.py @run --variant stock --trials 2 --out "$p/stock-extra"
python -B scripts/run_parity.py @run --variant zen --trials 1 --out "$p/fyodor-extra"
python -B scripts/audit_parity.py @audit --extra-stock "$p/stock-extra" --extra-candidate "$p/fyodor-extra" --selection "$p/selection.json" --out "$p/comparison.json" --original-out "$p/original.json" --desktop "$p/report.json"
python -B -m unittest discover -s backend/tests -p 'test_*parity.py'
```
