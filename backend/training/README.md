# Native Fyodor training

Fyodor trains dense causal decoders on CPU and NVIDIA CUDA. The desktop, TUI and CLI all launch the same native executable. Training requires no Python interpreter, external training framework or WSL environment. Use `fyodor train --capabilities` to check devices in the current build. An explicit CUDA request fails if CUDA is unavailable.

## Start a run

In the package's `backend` directory, create UTF-8 files named `train.txt` and `heldout.txt`. These commands train a small byte-level model from scratch, inspect the metrics and continue from the saved optimizer step.

```powershell
.\fyodor.exe train --backends
.\fyodor.exe train --capabilities
.\fyodor.exe train --mode pretrain --data train.txt --output first.gguf --steps 20 --context 64 --dimension 64 --ff 128 --layers 2 --heads 4 --kv-heads 2 --threads 2 --checkpoint first.ckpt --metrics first.csv --eval-data heldout.txt --eval-every 5
.\fyodor.exe monitor --metrics first.csv
.\fyodor.exe train --mode pretrain --data train.txt --resume first.ckpt --output second.gguf --checkpoint second.ckpt --steps 10 --context 64 --dimension 64 --ff 128 --layers 2 --heads 4 --kv-heads 2 --threads 2 --metrics second.csv
```

Run `fyodor-train --help` for all options. `--backend native` is optional. Earlier framework selectors are rejected. The checkpoint format is native to Fyodor. Old framework NPZ files cannot resume in this trainer.

## Choose an objective

| Mode | Input | Trainable weights |
| --- | --- | --- |
| `pretrain` | Text split into consecutive next-token windows | New dense decoder with a 259-token byte vocabulary |
| `cpt` | Continued pretraining on a text corpus | Dense LLaMA or Gemma 4 GGUF base |
| `sft` | One prompt and completion per line, separated by a tab | Same supported base models |
| `dpo` | One prompt, chosen answer and rejected answer per line, separated by tabs | Same supported base models |

SFT and DPO mask the prompt. Each record must fit the context. DPO compares the sum of each response's log probabilities with a frozen reference policy. Set the preference scale with `--beta` (default 0.1). For QLoRA, reference scoring uses the same packed base with adapters disabled.

Use `--rank 0` for full updates or a positive rank for LoRA (default 8). Regular LoRA merges into a model GGUF on export. [QLoRA](QLORA.md) keeps the base quantized, offloads packed weights between CPU and GPU, and exports a standalone adapter.

```powershell
.\fyodor.exe train --compute cuda --mode cpt --rank 0 --context 64 --base first.gguf --data train.txt --steps 10 --output adapted.gguf
.\fyodor.exe train --compute cuda --mode sft --rank 4 --context 64 --base adapted.gguf --data answers.tsv --steps 10 --checkpoint sft.ckpt --output supervised.gguf
.\fyodor.exe train --compute cuda --mode dpo --rank 4 --context 64 --base supervised.gguf --data preferences.tsv --beta 0.1 --steps 10 --metrics dpo.csv --output aligned.gguf
```

## Control training

- `--accumulate N` groups sequences or preference pairs into one AdamW update. Gradients are normalized by supervised token count or pair count. The trainer clips gradients and checks for numerical failures.
- `--checkpoint` saves the current weights, optimizer state and progress. Resume with the same input data, objective, base, and model settings. Omit `--lr` on resume or use the original learning rate. `--steps` specifies additional updates. Each output, checkpoint and metrics path must be new.
- `--eval-data` runs validation before the first update, at `--eval-every` intervals and after the last update. `--eval-records` limits the validation set to a fixed prefix.
- `--memory-mib` limits each of the parameter and graph budgets. On CUDA, `--device-memory-mib` separately limits the device arena. Driver allocations, the mapped base and OS caches also need headroom.
- `--metrics` writes per-update losses, token and objective counts, preparation, forward, backward, optimizer and complete step times. CUDA kernels use device events. The throughput metric uses complete step time.

[Benchmark results](BENCHMARK.md) cover a small decoder and the separate 31B QLoRA workload. Fyodor currently targets these decoder workflows. Distributed training, arbitrary user-defined networks, MoE training, multimodal projector updates and MTP head training are outside this scope.
