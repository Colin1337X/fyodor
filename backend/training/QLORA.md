# Train a GGUF adapter on one GPU

In **Create → Training**, choose **PyTorch**, select CPT, SFT or DPO, then choose **QLoRA · quantized GGUF** under **Base weights**. Select the original GGUF, training data and a new output path ending in `.gguf`. Use a separate `.npz` path for the optional resumable checkpoint. For Gemma 4, choose **Recompute to save VRAM** when activations are large.

## Run from PowerShell

This example uses the deployed workbench on this PC. Use fresh output names for every run.

```powershell
$bin = 'E:\fyodor-run\workbench\backend'
$model = 'E:\models\Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf'
$data = 'E:\fyodor-run\qlora\gemma31b\sft\train.txt'
& "$bin\fyodor.exe" train --backend pytorch --compute cuda --qlora `
  --base $model --mode sft --data $data --rank 4 --lr 0.00003 --context 96 `
  --steps 7 --device-memory-mib 12288 --memory-mib 4096 `
  --qlora-gpu-mib 7168 --qlora-cpu-mib 12288 `
  --metrics run.csv --output adapter.gguf --checkpoint state.npz
```

* **CPT** reads a text stream in consecutive next-token windows. **SFT** takes a prompt and response on each tab-separated line. **DPO** takes a prompt, chosen response and rejected response. Both response modes exclude prompt labels from the loss. Their complete records must fit the context. DPO computes reference log probabilities with adapters bypassed, including when resuming.
* **Resume** by adding `--resume state.npz` and changing all three output paths. `--steps` counts additional updates. Keep the same base, data, rank, seed, context, objective and optimizer settings. Use the same cache sizes for reproducible floating-point reductions. The checkpoint stores only adapter weights, AdamW moments and run identity. It requires this PyTorch path and the matching original base.
* **Use the adapter** with a compatible runtime, for example `llama-completion -m $model --lora adapter.gguf -p "At Alder" -n 16`. The original GGUF remains unchanged. The adapter file contains FP32 low-rank matrices and an alpha of twice the rank. It requires the base to run.

## What goes into memory

The GGUF stays in its existing quantization. This implementation uses the model's Q4_K and Q6_K blocks directly, without conversion to NF4. It assigns packed rows to a GPU slab and keeps the remainder in system RAM. Frozen projections transfer the needed CPU rows to CUDA, unpack at most 128 MiB of BF16 weights per tile and rerun that operation for input gradients. A custom autograd function avoids saving the full dense base. The adapter factors, their gradients and optimizer state use FP32. Only the low-rank factors receive optimizer updates.

| Flag | QLoRA default | Purpose |
|---|---:|---|
| `--rank` | 4 | Size of each low-rank update |
| `--context` | 96 | Token window or maximum record length |
| `--lr` | 0.00003 | AdamW learning rate for a new run |
| `--device-memory-mib` | 12288 | PyTorch CUDA allocator budget, including the packed GPU slab |
| `--qlora-gpu-mib` | 7168 or 75% of the device budget, whichever is smaller | Maximum packed bytes resident on GPU, expressed in MiB |
| `--qlora-cpu-mib` | 12288 | Separate limit for packed rows in host memory |
| `--memory-mib` | 4096 | Parameter and optimizer size checks, separate from the frozen CPU cache |
| `--qlora-recompute` | off | Set to `on` for Gemma 4 to replay blocks during backward and reduce retained activations |

The two packed caches must fit the frozen tensors, approximately 17.39 GiB here. Leave additional host memory for the framework, data, staging and checkpoint I/O. Leave additional GPU memory for the CUDA context and other applications. PyTorch peak allocated bytes and the whole-card peak reported by NVIDIA measure different things.

If a job reaches the device limit, enable recomputation on Gemma, reduce the packed GPU cache while increasing the CPU allowance, or shorten the sequence. Full-vocabulary logits still take space. DPO retains two response graphs. A 96-token context does not guarantee that two 96-token DPO branches will fit. Measured memory depends on actual record lengths.

This path requires PyTorch CUDA, BF16 support and NVRTC with its matching builtins. The launcher looks for CUDA PyTorch in `backend/training/cuda-torch` or the training interpreter. The kernel loader checks the backend and PyTorch library directories, with `FYODOR_NVRTC` as an explicit library override. Native Fyodor and TensorFlow continue to provide standard LoRA. Training targets the text decoder. The projector, speculative assistant and embedding service are outside this benchmark.

## Gemma 4 31B Q4_K_M results

These are local training measurements from one NVIDIA GeForce RTX 5060 Ti with 16,311 MiB available to the driver. The system used Windows, driver 617.42 and PyTorch 2.9.1+cu128. The base was `Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf`, SHA-256 `71667f9e601a4b914a98425c59150b731f6e15d260d661dbd1f1ee07469fc7db`. The trainer hashed every file byte while loading the packed weights.

Across 60 decoder blocks, rank 4 and alpha 8 gave 30,607,360 trainable parameters in 410 projections. Each fresh job ran seven AdamW updates with seed 42, learning rate 0.00003, one microbatch per update and DPO beta 0.1. The table uses total input tokens divided by summed synchronized update times for steps 3–7. These are five consecutive timed steps in one run per configuration. They exclude loading, reference scoring, validation, warmup and export. Whole-process times appear in the [machine-readable results](qlora-31b.json). Disk activity during setup varied, including a desktop build during DPO.

| Objective | Context cap | GPU / CPU packed GiB | Recompute | Tokens / seconds | Train tok/s | PyTorch peak GiB | Card peak MiB | Validation loss before → after |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| CPT | 256 | 9.00 / 8.39 | On | 1,136 / 28.08 | **40.46** | 10.67 | 14,485 | 1.1180 → 0.8245 |
| CPT | 96 | 7.00 / 10.39 | Off | 480 / 18.51 | 25.93 | 11.56 | 14,982 | 2.9289 → 2.3310 |
| CPT | 96 | 7.00 / 10.39 | On | 480 / 25.17 | 19.07 | 7.85 | 11,422 | 2.9289 → 2.3310 |
| SFT | 96 | 9.00 / 8.39 | Off | 216 / 14.96 | 14.44 | 11.32 | 14,642 | 2.0415 → 0.5888 |
| DPO | 96 | 7.00 / 10.39 | Off | 430 / 35.96 | 11.96 | 11.04 | 14,585 | 0.6931 → 0.0019 |

The 256-token CPT result includes four 256-token windows and one 112-token tail. The two 96-token CPT jobs used the same cache split and produced identical adapter SHA-256 hashes. Recomputing cut peak allocated memory by 32.0% and throughput by 26.5%. A prior 96-token CPT attempt with a 9 GiB frozen GPU cache and recomputation off exhausted the 12 GiB PyTorch budget before its first update. The successful 256-token configuration changes both the cache split and window length.

SFT throughput includes masked prompts. The 96 supervised labels equal 6.42 labels/s. DPO counts both sequences of each pair, with five measured pairs at 0.139 pairs/s. A fresh process reloaded the SFT checkpoint and reproduced validation loss 0.588807344 before completing step eight at 0.489140749. That cold resume step is excluded from speed comparisons.

These synthetic field reports use two training examples, repeated for CPT, with a third location held out. Each validation used one window, record or pair. Differences between objective losses or context lengths cannot establish model quality. These rates describe training on short sequences and do not measure autoregressive decoding.

## Reproduce the measurements

Run these commands from the repository root in PowerShell, using the `$bin` and `$model` above. Choose a fresh results directory. Each job loads the base in a fresh process, saves the exact command and datasets, polls NVIDIA telemetry every 500 ms and exports a standalone adapter and checkpoint.

```powershell
$py = "$bin\training\venv\Scripts\python.exe"
$out = 'E:\fyodor-run\qlora-retest'
$sha = '71667f9e601a4b914a98425c59150b731f6e15d260d661dbd1f1ee07469fc7db'
$bench = @('scripts\benchmark_qlora.py', "$bin\fyodor-train.exe", $model)
& $py @bench "$out\gemma31b" --sha256 $sha --jobs sft --gpu-mib 9216
& $py @bench "$out\gemma31b" --sha256 $sha --jobs cpt dpo --gpu-mib 7168
& $py @bench "$out\gemma31b" --sha256 $sha --jobs resume --gpu-mib 9216
& $py @bench "$out\recompute96" --sha256 $sha --jobs cpt --gpu-mib 7168 --recompute
& $py @bench "$out\recompute256" --sha256 $sha --jobs cpt --gpu-mib 9216 --context 256 --recompute
& $py -B backend\tests\qlora_benchmark.py "$out\gemma31b\sft" "$out\gemma31b\cpt" `
  "$out\gemma31b\dpo" "$out\gemma31b\resume" "$out\recompute96\cpt" `
  "$out\recompute256\cpt" --out "$out\verified.json"
```

The verifier checks the Gemma 4 31B tensor directory, matching FP32 GGUF payloads and checkpoint arrays, nonzero B matrices, finite AdamW moments, base identity, step accounting and measured rates. Keep the large model and all exported adapters outside source control.

## Export check

All six saved adapters matched their checkpoint weights byte-for-byte across 820 tensors. Each checkpoint had 410 nonzero B matrices. A CPU run of llama.cpp b10809 opened the original 31B file with the step-seven SFT adapter and completed a four-token generation request. The loader warned about special-token metadata in the base and used standard CPU buffers for several LoRA tensors where repacked buffers were unavailable. This was a load and generation check only.
