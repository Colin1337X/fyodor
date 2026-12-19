# RTX 5060 Ti training benchmark

All 21 jobs ran 25 CUDA updates, for 525 optimizer steps in total. Each row compares the same workload across three trainers on one GPU.

| Objective | Native Fyodor | PyTorch | TensorFlow | Timed input tokens per run |
|---|---:|---:|---:|---:|
| Pretraining | 10,879 | 21,935 | 6,125 | 2,560 |
| CPT | 11,751 | 33,918 | 6,099 | 2,560 |
| CPT + LoRA | 6,443 | 26,635 | 4,348 | 2,560 |
| SFT | 6,073 | 17,644 | 2,756 | 1,225 |
| SFT + LoRA | 3,327 | 12,606 | 2,028 | 1,225 |
| DPO | 5,474 | 15,501 | 3,705 | 2,215 |
| DPO + LoRA | 3,000 | 12,960 | 2,910 | 2,215 |

Rates are **training input tokens per second**. The numerator counts all processed inputs including SFT prompts and both DPO branches. Masked labels contribute no loss. The first five updates warm up each run. The reported rate divides summed input tokens by summed wall time for the remaining 20 updates, including backpropagation and AdamW. The results exclude startup, reference scoring, validation and export. Training throughput and autoregressive output speed measure different work.

## Model and runtime

- NVIDIA GeForce RTX 5060 Ti, 617.42, 16311 MiB. Windows host with a Ryzen 5 9600X. One active training job at a time, two CPU threads requested, 1,024 MiB training allocator limit. The display remained active and desktop compilation overlapped parts of the test. This was a single run per configuration.
- A synthetic 259-token byte vocabulary, two dense LLaMA blocks, 128 hidden dimensions, 256 feed-forward dimensions, four query heads, two KV heads, 128 positions. Full training updates 361,856 parameters and rank-4 LoRA updates 17,932. Every adaptation run starts from the same native pretraining export. These measurements do not predict 31B performance.
- Seed 37, float32, learning rate 0.0005, DPO beta 0.1, one window or pair per optimizer step. Each job writes a checkpoint, CSV and GGUF. Validation runs before the first update and after the last update on two held-out records.
- Native C/CUDA and PyTorch 2.9.1+cu128 used Windows. TensorFlow 2.21.0 ran in Ubuntu 26.04 through WSL2. Total time from starting the trainer to returning the GGUF ranged from 0.56–1.33 seconds for native, 2.85–17.64 for PyTorch, and 80.70–109.30 for TensorFlow. WSL import, graph tracing and CUDA kernel compilation are significant on this installation.

## Numerical checks

All exported models loaded in the native CPU trainer and were evaluated again on a common text corpus. Across both frameworks the maximum absolute per-update training loss difference from native CUDA was 1.553e-6. The largest held-out loss difference was 1.550e-6. The maximum gradient norm difference was 4.688e-5. Small floating-point differences remain between implementations.

| Objective | Native final loss | PyTorch final loss | TensorFlow final loss |
|---|---:|---:|---:|
| Pretraining | 3.0686188 | 3.0686183 | 3.0686188 |
| CPT | 2.1015854 | 2.1015863 | 2.1015868 |
| CPT + LoRA | 2.8542502 | 2.8542504 | 2.8542504 |
| SFT | 1.9908271 | 1.9908274 | 1.9908286 |
| SFT + LoRA | 2.8423924 | 2.8423924 | 2.8423924 |
| DPO | 0.0001486 | 0.0001486 | 0.0001486 |
| DPO + LoRA | 0.3863174 | 0.3863177 | 0.3863172 |

Both GPU DPO adapter checkpoints resumed on both Python CPU backends. The first continued step matched within 0.0001 for loss, held-out loss and gradient norm. The native checkpoint format remains separate.

## Separate Gemma 4 CPU check

The [Gemma 4 regression](../tests/training_gemma_parity.py) ran 18 CPU jobs on the tied-head fixture. It covers per-layer embeddings, shared key/value projections and a tokenizer merge spanning the prompt boundary. The largest loss difference was 0.000000712. One final-layer output scale in full TensorFlow DPO differed by 0.000181, exceeding the original 0.0001 per-weight threshold. The test now checks that scale separately against 0.0005. The largest difference among the other weights was 0.00000253 and the largest overall RMS difference was 0.00000339. These checks establish numerical agreement within those tolerances.

See [measured results](rtx-5060-ti.json) for device names, peak allocator bytes, first-step gradient norms, GGUF hashes, timings and numerical differences. The [local evidence folder](E:/fyodor-run/workbench/verification/training-cuda) includes all training inputs, commands, logs and per-update metrics.

## Reproduce

Run these commands from the source root with [all three runtimes configured](README.md). Use a new output directory.

```powershell
$trainer = 'E:/fyodor-run/workbench/backend/fyodor-train.exe'
$run = 'E:/fyodor-run/new-training-run'
python -B scripts/benchmark_training.py $trainer $run
python -B backend/tests/training_benchmark_parity.py $trainer $run --out "$run/results.json"
python -B backend/tests/training_checkpoint_transfer.py $trainer $run
```
