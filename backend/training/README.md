# Training with Fyodor, PyTorch or TensorFlow

Use **Create → Training** in the desktop or run `fyodor train`. The standalone `fyodor-train` accepts the same arguments. Native is the default. A CUDA request fails if the selected provider cannot use a GPU.

| Provider | Device | Objectives | Outputs | Resume |
|---|---|---|---|---|
| Native Fyodor | CPU, CUDA | Pretrain, CPT, SFT, DPO | GGUF | Native checkpoint |
| PyTorch | CPU, CUDA | Pretrain, CPT, SFT, DPO | GGUF | Shared Python NPZ |
| PyTorch QLoRA | CUDA with CPU offload | CPT, SFT, DPO | Standalone GGUF adapter | Adapter and AdamW NPZ |
| TensorFlow | CPU, CUDA | Pretrain, CPT, SFT, DPO | GGUF | Shared Python NPZ |

From-scratch pretraining builds a dense causal decoder with a 259-token byte vocabulary. The adjacent `fyodor-train-bridge` prepares the same initial weights, tokenizer, masks and GGUF tensor layout for all three training providers. CPT, SFT and DPO require `--base` with a supported dense LLaMA or Gemma 4 GGUF. For these objectives, use `--rank 0` for full updates or a positive rank for LoRA. Regular LoRA defaults to rank 8 and merges updates into the exported GGUF. [QLoRA](QLORA.md) defaults to rank 4 and saves a separate adapter. Use the original base and checkpoint to resume adapter training.

CPT uses consecutive next-token windows. SFT uses one prompt and completion per line separated by a tab. DPO uses prompt, chosen answer and rejected answer separated by tabs. SFT and DPO mask prompt labels and require complete records to fit the context. DPO scores the original frozen policy before loading resumed weights. The loss uses the sum of response log probabilities and `--beta` (default 0.1). Accumulation divides by supervised labels for token losses or by preference pairs for DPO. PyTorch autograd and TensorFlow GradientTape compute gradients and run clipped AdamW on the selected device.

The standard Python loaders expand quantized weights to float32. A 31B base alone would need roughly 115 GiB at that precision, before gradients, optimizer states or working memory. PyTorch `--qlora` keeps frozen weights packed in CPU and GPU memory. Native and Python training support dense decoders. MoE, the projector, MTP heads, encoders and distributed training are outside this implementation.

## Run a small job

From a terminal in the package's `backend` directory, supply a UTF-8 corpus. For example, in PowerShell with existing `train.txt` and `heldout.txt` files,

```powershell
.\fyodor.exe train --backends
.\fyodor.exe train --backend pytorch --mode pretrain --data train.txt --output first.gguf --steps 20 --context 64 --dimension 64 --ff 128 --layers 2 --heads 4 --kv-heads 2 --threads 2 --checkpoint first.npz --metrics first.csv --eval-data heldout.txt --eval-every 5
.\fyodor.exe monitor --metrics first.csv
.\fyodor.exe train --backend tensorflow --data train.txt --resume first.npz --output second.gguf --checkpoint second.npz --steps 10 --context 64 --threads 2 --metrics second.csv
.\fyodor.exe inspect second.gguf
.\fyodor.exe train --backend native --mode cpt --base second.gguf --data train.txt --output continued.gguf --rank 0 --context 64 --steps 2
```

Resume adds the requested number of steps. Keep the exact original corpus, seed, decoder dimensions, context, accumulation and learning rate. A Python checkpoint contains numeric tensors, AdamW moments, step, hyperparameters and a data checksum. It stores no text. It is shared across the two Python backends. A switch of framework can change floating-point rounding. A GGUF contains inference weights without optimizer state.

The optional evaluation corpus is read before training, at the requested interval and on the final update. Monitor CSV files include loss, throughput, gradient norm, learning rate, backend and held-out loss when measured. Python reports synchronized update wall time and leaves unavailable counters empty. The desktop uses a pipe to send `S` on Stop. With `--control-stdin 1`, EOF also requests an orderly stop. The runner discards any incomplete accumulation and saves the last completed update. A forced termination can leave incomplete files.

Python inputs must be nonempty UTF-8 without NUL bytes, up to 64 MiB each. The default memory budget is 256 MiB each for estimated parameter/optimizer storage and activations. Framework overhead, temporary allocations and the OS are additional. A larger `--memory-mib` raises the estimate limit. Failed framework imports and unsupported combinations return errors without changing providers.

## CUDA examples

```powershell
.\fyodor.exe train --backend pytorch --capabilities
.\fyodor.exe train --backend tensorflow --capabilities
.\fyodor.exe train --backend pytorch --compute cuda --mode cpt --rank 0 --context 64 --base first.gguf --data train.txt --steps 10 --output adapted.gguf
.\fyodor.exe train --backend tensorflow --compute cuda --mode sft --rank 4 --context 64 --base adapted.gguf --data answers.tsv --steps 10 --checkpoint sft.npz --output supervised.gguf
.\fyodor.exe train --backend pytorch --compute cuda --mode dpo --rank 4 --context 64 --base supervised.gguf --data preferences.tsv --beta 0.1 --steps 10 --metrics dpo.csv --output aligned.gguf
```

`--device-memory-mib` limits the training allocator, with 1024 MiB as the default. Driver allocations, JIT compilation, library workspaces and other applications can consume additional memory. Python metrics include allocator peaks. Native arena and framework allocator measurements have different scopes. Set `FYODOR_TRAIN_TMP` to a local directory with room for the model and temporary training buffers.

## Install the optional CPU runtimes

The native trainer builds and runs independently. From the source root, point the installer at the directory containing `fyodor-train.exe`. It creates an isolated environment inside `training/venv`, stages the adapters and fetches the requested wheels. Use a local disk with several GiB free.

```powershell
py -3.10 -B scripts/setup_training.py --bin E:/fyodor-run/workbench/backend
```

For one provider append `--providers pytorch` or `--providers tensorflow`. To complete an interrupted installation, add `--resume`. An absolute `FYODOR_TRAIN_PYTHON` path selects an existing trusted interpreter instead. The launcher uses Python isolated mode and loads the adapters beside the executable. A cloned folder needs an equivalent environment on the destination PC. Discovery checks for the scripts and importable package locations. The installation step verifies actual framework imports.

## CUDA runtimes

On Windows, keep the CPU environment and install a matched PyTorch CUDA wheel in a separate directory for CUDA runs. From the source root, after CPU setup, use the commands below. This wheel requires a compatible NVIDIA driver.

```powershell
$bin = 'E:/fyodor-run/workbench/backend'
& "$bin/training/venv/Scripts/python.exe" -m pip install --no-deps --only-binary=:all: --target "$bin/training/cuda-torch" torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
```

TensorFlow GPU on this Windows workbench uses WSL2. The Windows runner prepares the model and datasets, starts an isolated Linux Python worker, and exports GGUF after the worker finishes. Input and output paths must be on mounted Windows drives. To set up a fresh runtime, in a GPU-enabled Linux distribution with uv installed, create a directory on a drive with several GiB available, then run

```bash
uv venv --python 3.11 tf
uv pip install --python tf/bin/python 'tensorflow[and-cuda]==2.21.0' 'numpy==1.26.4'
cp /path/to/fyodor/backend/training/tensorflow-wsl.sh .
chmod +x tensorflow-wsl.sh
```

Create `training/tensorflow-wsl.json` beside the runner using the installed distribution name and the absolute Linux path to that launcher. For example,

```json
{"distribution":"Ubuntu-26.04","launcher":"/mnt/e/fyodor-runtime/tensorflow-wsl.sh"}
```

The tested local installation uses `E:/fyodor-run/training-cuda/launch-tf.sh` and a linked environment named `tf-gpu`. Preserve the entire `training-cuda` directory including `managed` and `cache/archive-v0` when using it. It contains the interpreter and installed CUDA packages. On Linux an existing trusted GPU environment can be selected directly with `FYODOR_TRAIN_PYTHON`. Verify the device with the provider-specific capabilities command before a large job.

## Verification

See the [RTX 5060 Ti training benchmark](BENCHMARK.md) for measured throughput, numerical differences, startup time and the scripts that reproduce the comparison.

```powershell
$bin = 'E:/fyodor-run/workbench/backend'
$python = "$bin/training/venv/Scripts/python.exe"
& $python -B backend/tests/training_provider.py pytorch
& $python -B backend/tests/training_provider.py tensorflow
python -B backend/tests/training_workflow.py "$bin/fyodor-train.exe" --evidence "training-evidence-$(Get-Date -Format yyyyMMdd-HHmmss).json"
```

The gradient tests compare attention and rotary operations against an independent float64 reference. The workflow checks both native and CLI entry points, validation after native GGUF reload, resume, provider changes, overwrite protection and graceful stop.

The [recorded workflow](verification.json) passed 20 small CPU jobs on Windows with Python 3.10, PyTorch 2.9.1+cpu, TensorFlow 2.20.0 and NumPy 1.26.4. All three trainers reduced the loss on the 28-byte test corpus. Each Python export loaded in the native trainer with validation loss within 0.00005 of the original. Both directions of PyTorch/TensorFlow checkpoint transfer passed. This is a functional test of a one-layer decoder. It does not establish performance or quality at larger scales.
