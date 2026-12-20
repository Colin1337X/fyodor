# Native CUDA QLoRA

Fyodor keeps a frozen GGUF quantized, trains low-rank matrices in the native reverse-mode engine and writes a standalone GGUF LoRA adapter. This supports CPT, SFT and DPO on supported dense LLaMA and Gemma 4 decoders. The CLI, TUI and desktop use the same native trainer.

## Requirements

Use a CUDA build with a compatible NVIDIA driver, NVRTC and cuBLAS. The packed CUDA path needs BF16 support (SM 80 or newer) and cuBLAS with GEMM and workspace support. The Windows workbench can use the matching cuBLAS and cuBLASLt DLLs beside the executable or in its `llama.cpp` folder. Run `fyodor train --capabilities` and check `qlora` before starting. The probe checks the runtime. A specific model must still fit in the selected budgets.

## Run and resume

From the workbench's `backend` folder, use the existing GGUF and an input file with one prompt and completion separated by a tab per line. Set `--context` high enough for complete records. Start with a short sample.

```powershell
$base = 'E:\models\Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf'
.\fyodor.exe train --mode sft --compute cuda --qlora --base $base --data answers.tsv --eval-data validation.tsv --eval-records 1 --eval-every 7 --steps 7 --context 96 --rank 4 --lr 0.00003 --seed 42 --device-memory-mib 12288 --qlora-gpu-mib 9216 --qlora-cpu-mib 12288 --metrics first.csv --checkpoint first.ckpt --output first-adapter.gguf
.\fyodor.exe train --mode sft --compute cuda --qlora --base $base --data answers.tsv --steps 1 --context 96 --rank 4 --seed 42 --device-memory-mib 12288 --qlora-gpu-mib 9216 --qlora-cpu-mib 12288 --resume first.ckpt --metrics next.csv --checkpoint next.ckpt --output next-adapter.gguf
```

Keep the original GGUF. Use it together with the exported adapter in a compatible inference runtime. The checkpoint separately stores the trained matrices, gradients, AdamW moments, update number and run identity. Resume verifies the base, data, model and optimizer configuration. Save to new paths. A failed or interrupted write may be incomplete.

## Memory and precision

- `--device-memory-mib` (default 12288) caps the training arena. The driver may admit a smaller arena when free VRAM is low. The log and CSV report the active budget. Leave room outside the arena for the driver, compiler, graphics and other applications.
- `--qlora-gpu-mib` reserves up to the specified amount for packed frozen matrices. It defaults to 75% of the device budget capped at 7168 MiB. Embedding tables must fit. Fyodor then places whole matrices in decoder order, so the last few MiB can remain unused.
- `--qlora-cpu-mib` (default 12288) caps additional packed matrices in system RAM. The GGUF mapping, host optimizer snapshot and OS file cache use additional memory. Two pinned staging buffers stream tiles for GPU execution.
- `--memory-mib` (default 4096) limits parameters and graph allocations separately. Reducing the GPU cache gives activations more space. Reducing the context or rank can also help. A longer prompt or two DPO responses can substantially increase memory requirements.
- With `--qlora-recompute on`, Gemma blocks replay during backward. This saves activation memory and adds compute and offload traffic. The automatic setting enables replay for Gemma and disables it for LLaMA. Use `off` when the full graph fits. The native QLoRA optimizer reuses graph scratch only after all backward work has finished using it.
- The packed path converts frozen matrix tiles and activations to BF16 for tensor-core multiplication with FP32 accumulation. Adapter parameters and optimizer state remain FP32. Q4_K_M is a mix of tensor encodings. Supported quantized matrices include Q4_K, Q6_K, Q4_0 and Q8_0.

## Reproduce the RTX 5060 Ti comparison

These commands use Node.js built-ins to orchestrate the native executable and check the resulting files. They run from the repository root with the same `$base` as above. Each job folder must be fresh. The script hashes the model and records commands, training CSVs, GPU telemetry, checkpoints, adapters and wall time. The adapter validator is specific to this 31B Gemma layout.

```powershell
$trainer = 'E:\fyodor-run\workbench\backend\fyodor-train.exe'
node scripts/benchmark_qlora.mjs $trainer $base match --jobs sft resume --gpu-mib 9216 --no-recompute
node scripts/benchmark_qlora.mjs $trainer $base match --jobs cpt dpo --gpu-mib 7168 --no-recompute
node scripts/benchmark_qlora.mjs $trainer $base replay --jobs cpt --gpu-mib 7168 --recompute
node scripts/benchmark_qlora.mjs $trainer $base long --jobs cpt --context 256 --gpu-mib 9216 --recompute
node backend/tests/qlora_benchmark.mjs match/sft match/resume match/cpt match/dpo replay/cpt long/cpt --compare backend/training/qlora-31b.json --out verified.json
```

[Benchmark results](BENCHMARK.md) distinguish measured training throughput, startup costs and held-out losses. The test corpus is deliberately small, with two synthetic training records and one held-out record.
