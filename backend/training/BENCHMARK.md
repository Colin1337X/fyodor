# Native training on the RTX 5060 Ti

These are single-run training measurements from the same 16,311 MiB RTX 5060 Ti and Windows driver 617.42. Fyodor executed all new runs with its own C/CUDA engine. The PyTorch numbers come from archived results on this machine. The removed providers are not required to run Fyodor or to compare the saved JSON reports.

## Gemma 4 31B QLoRA

The frozen base was `Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf`, SHA-256 `71667f9e601a4b914a98425c59150b731f6e15d260d661dbd1f1ee07469fc7db`. Both trainers used the same input files, rank 4, seed 42, learning rate 0.00003, one example per update, a 12 GiB host cache cap and the GPU cache requests shown below. DPO used beta 0.1. The validation prefix was one separate synthetic example. For each objective, seven updates ran with two warm-ups and five timed steps. Resume was a separate cold process and one extra update.

| Objective | Window | Recompute | GPU cache | Input tokens | Fyodor tok/s | PyTorch tok/s | Relative speed | Final held-out loss, Fyodor / PyTorch |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SFT | 96 | Off | 9 GiB | 216 | 19.40 | 14.44 | 1.34× | 0.572414 / 0.588807 |
| CPT | 96 | Off | 7 GiB | 480 | 35.79 | 25.93 | 1.38× | 2.330093 / 2.330952 |
| DPO | 96 | Off | 7 GiB | 430 | 18.44 | 11.96 | 1.54× | 0.001095 / 0.001893 |
| SFT resume | 96 | Off | 9 GiB | 42 | 19.41 | 3.36 | 5.78× | 0.488650 / 0.489141 |
| CPT | 96 | On | 7 GiB | 480 | 27.44 | 19.07 | 1.44× | 2.330093 / 2.330952 |
| CPT | 256 | On | 9 GiB | 1136 | 53.26 | 40.46 | 1.32× | 0.818174 / 0.824455 |

At 96 tokens, enabling block recomputation reduced peak CPT arena usage from 11.43 to 7.98 GiB. The SFT and DPO adapters also matched byte for byte across the two settings. Resume produced the same update-8 adapter in both configurations.

The throughput numerator counts processed input tokens, including prompts and both sides of a preference pair. SFT timed 96 supervised labels and DPO timed five pairs. The denominator sums complete step times including preparation, forward, backward, synchronization and AdamW. Reading the base, validating the data, scoring the reference policy, evaluation, and saving outputs are outside the timed steps. End-to-end wall times and peak device memory are in [the native 31B results](native-31b.json). Wall times include cold starts and disk activity. Some model loads shared the drive with verification or the desktop build. For example, SFT took 266.9 seconds end to end versus 236.5 in the archive, even though the timed steps were faster. The one-step resume result has no warm-up and should be used to check continuity. The [archived 31B measurements](qlora-31b.json) used PyTorch 2.9.1 with CUDA 12.8.

Each native checkpoint contains 30,607,360 trainable values. The verifier compared all 820 exported factors against checkpoint weights, checked nonzero updates in all 410 B matrices and validated finite gradients and optimizer state. The SFT checkpoint resumed at update 8 and continued from the previous validation loss. At 96 tokens the CPT adapter was byte-identical with and without recomputation.

The mixed-precision kernels and whole-tensor placement can differ between runtimes. The absolute loss differences on this fixture quantify the measured agreement. Two repeated synthetic field reports and a held-out third report cannot establish general model quality or convergence on other data. These are training rates and do not measure inference or long-context generation. See [the reproduction commands](QLORA.md).

## Small dense decoder

| Task | Trainable weights | Timed input tokens | Fyodor tok/s | PyTorch tok/s | Relative speed |
| --- | --- | ---: | ---: | ---: | ---: |
| Pretraining | Full | 2560 | 60672.56 | 21934.63 | 2.77× |
| CPT | Full | 2560 | 62571.49 | 33917.75 | 1.84× |
| CPT | LoRA rank 4 | 2560 | 47305.87 | 26634.71 | 1.78× |
| SFT | Full | 1225 | 31802.73 | 17644.18 | 1.80× |
| SFT | LoRA rank 4 | 1225 | 27256.32 | 12606.02 | 2.16× |
| DPO | Full | 2215 | 38490.88 | 15500.52 | 2.48× |
| DPO | LoRA rank 4 | 2215 | 26616.42 | 12960.26 | 2.05× |

The two-layer model used width 128, FFN width 256, four query heads, two KV heads, context 128 and a 259-token vocabulary. Each case used five warm-ups and twenty measured AdamW steps. Pretraining started at seed 37. All six fine-tuning cases used the same archived pretraining export, SHA-256 `eddec4985b728dfeb2747b7a12911076299b2e8a35ad6b0271f1dd8e67eacd3e`. Regular LoRA imports use the original adapter initializer with seed 42. The maximum absolute difference in final training loss versus archived PyTorch was below 0.000001. All seven GGUF exports reloaded on CPU.

CUDA Graph replay is enabled for repeated records with a fixed layout and accumulation of one. Short, repeated sequences benefit especially from reduced launch overhead. The regression suite compares eager and replayed losses, gradients, models and optimizer checkpoints. Results on larger models, distinct examples and other GPUs can differ.

### Repeat the small benchmark

From the repository root, select a fresh output folder. The optional `--base` pins fine-tuning to the archived file. Omit it for a self-contained run with the new pretraining export. The comparison checks the common base hash before reporting a matched result.

```powershell
$trainer = 'E:\fyodor-run\workbench\backend\fyodor-train.exe'
$base = 'E:\fyodor-run\training-cuda\native-pretrain-0\model.gguf'
node scripts/benchmark_training.mjs $trainer small --compute cuda --base $base
node backend/tests/training_benchmark_parity.mjs $trainer small --out small/results.json
node backend/tests/training_benchmark_parity.mjs --compare small/results.json backend/training/rtx-5060-ti.json --out small/comparison.json
```

See [native measurements](native-5060-ti.json) and [the historical comparison data](rtx-5060-ti.json). The training implementation covers these decoder workflows. This comparison does not establish parity across the wider PyTorch API.
