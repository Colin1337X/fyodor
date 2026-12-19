# Optional four-column CPU kernel

The Fyodor acceleration build swaps just `ggml-cpu.dll`. It uses the same CUDA, GGML base, projector and runtime libraries as the paired stock and fork builds. Stock llama.cpp remains untouched. [The implementation](fyodor-four.inc) and [dispatch hook](hook.inc) are applied to an isolated copy of the pinned GGML tree. Revert by selecting the ordinary `fork` variant in the [driver builder](../build_parity.py).

## Build on the test PC

Use PowerShell 7, Python 3.11+, Visual Studio 2022 Community with MSVC 14.44.35207, the Windows SDK 10.0.18362.0, and the Ninja and CMake locations from the [CUDA build](../CUDA-WINDOWS.md). The Fyodor source-pair bootstrap creates `integration.json` in the build root. Build the [control libraries](../stock/README.md) before testing this kernel.

```powershell
$root = 'E:/fyodor-run'
pwsh -NoProfile -File integration/llama/zen/build.ps1 -Root $root -Test
python -B integration/llama/build_parity.py --root $root zen
```

The first command requires a new output directory and defaults to `$root/cuda-zen-build`. This PC already has that build. For an independent test repeat, supply `-Output E:/fyodor-run/cuda-zen-rebuild`. The parity builder looks for the default path. Omit `-Test` to compile without running synthetic work. Only the CPU DLL from `build/bin` is needed for the candidate.

The repository script consolidates the staged configure, copy, injection, build and test steps. The original build logs and probe results are under [cuda-zen-build](E:/fyodor-run/cuda-zen-build). The clean stock checkout was `C:/Users/Colin/.codex/worktrees/fyodor-control/llama.cpp` at `0c4e8c850d34eaa7e6db4760ed764a3ade667f28`. The GGML subtree is `b925d2a615b3c770165b84a5e56c9fa6d12f1984`. Its standalone build expects a pkg-config template missing in this snapshot. The script creates a comment-only placeholder in the copy. No install target is used.

## Dispatch and arithmetic

This Windows x64 build retains the original AVX2 compiler target. The four-column path uses explicit AVX-512 VNNI intrinsics. Runtime dispatch checks CPUID, OSXSAVE and XCR0 before using those instructions. The [hardware probe](cpuid.c) reported a Ryzen 5 9600X with XCR0 `0xe7`, AVX2, AVX-VNNI, AVX-512 F, CD, BW, DQ, VL, VBMI, VNNI and BF16. A separate build with global AVX-512 flags had little advantage on these shapes. The kernel described here uses the guarded path.

The hook handles only plain 2D `Q4_K` or `Q6_K` by `Q8_K` products with exactly four activation columns, one complete four-column work slice and an F32 output. All other shapes and types use upstream dispatch. Inference typically reaches this shape when verifying one current token and three proposed tokens. The exported `uint64_t fyodor_cpu_four_calls(void)` increments once per dispatched matrix on the thread owning the first output row. A nonzero count proves this shape dispatched. It does not count accepted tokens or establish model performance.

Each block of 256 weights is unpacked once and applied to four activation columns. Two consecutive unsigned weights times signed bytes cannot exceed the range of a signed 16-bit pair sum. VNNI `VPDPWSSD` multiplies these pairs by the per-group scales, accumulating in signed 32-bit lanes. The high and low 256-bit halves are combined as integers before F32 conversion. Separate Q4 minima, Q6 offset correction, fused multiply-adds and the final eight-lane reduction retain the original operation order. The synthetic test checks output bytes across the two libraries. It does not prove general model parity.

Release C flags included `/O2 /Ob2 /DNDEBUG -std:c11 -MD /arch:AVX2 /utf-8 -openmp`. GGML OpenMP, CPU repacking, llamafile, FMA, BMI2 and F16C were enabled. Compiler-wide AVX-512, AVX-VNNI and native tuning were disabled. This CPU-only build leaves CUDA in the independently matched GPU DLL.

## Paired synthetic test on 18 December 2026

The [C probe](probe.c) constructs real GGML matrix multiplications with deterministic synthetic activations and 64 distinct weight rows repeated in memory. It tests 213 output rows at widths one through five, then both Gemma 4 31B feed-forward shapes at widths one and four. It uses four threads and one untimed compute per case. The [test runner](test.py) compares four complete output files and verifies exactly 130 candidate matrix dispatches per invocation.

The [paired timings](paired.json) use two 31-trial blocks per variant, in stock, candidate, candidate, stock order. Raw medians are wall times for a GGML graph computation, including activation conversion. The first run overlapped another task and showed substantial timing variation even on the unchanged one-column path. Its [raw timings](paired-contested.json) are retained separately. The table uses the repeat after that task exited, at 13:53:12–13:53:15 KST. No target model or GPU inference took place in this probe.

| Weight type | Input × output | Columns | Stock ms | Candidate ms | Stock / candidate |
|---|---|---:|---:|---:|---:|
| Q4_K | 5376 × 21504 | 4 | 2.163 | 1.410 | 1.534 |
| Q4_K | 21504 × 5376 | 4 | 2.242 | 1.518 | 1.477 |
| Q6_K | 5376 × 21504 | 4 | 2.431 | 1.687 | 1.441 |
| Q6_K | 21504 × 5376 | 4 | 2.715 | 1.635 | 1.660 |
| Q4_K | 5376 × 21504 | 1 | 0.819 | 0.802 | 1.021 |
| Q4_K | 21504 × 5376 | 1 | 0.887 | 0.887 | 1.000 |
| Q6_K | 5376 × 21504 | 1 | 1.270 | 1.372 | 0.926 |
| Q6_K | 21504 × 5376 | 1 | 1.392 | 1.496 | 0.930 |

### Recorded SHA-256 values

| Artifact | SHA-256 |
|---|---|
| Stock CPU DLL | `611ca90e0656802722572773b34eba036d22c7061f45a683bc307aebdd557da3` |
| Candidate CPU DLL | `3563c87157f024ea660e795a0c19191ca1b735ffdc005d2f3dd40791b40132fd` |
| Shared base DLL | `ea0e132a9213f076f219d32a169d4720bcc7ba080940da0f4cd73f5febdeff64` |
| Probe executable | `feed3967e56638a4de690dbb1e2872e808f69039bb62e172d02ede2e4ba46a4c` |
| Identical output bytes across builds | `85656329ff190460424f3460740d71afc4174ad3c8f95af6ba977d862524d3cc` |

PE timestamps and build paths can change DLL or executable hashes on rebuild. Keep each benchmark's build manifest with its timing report.
