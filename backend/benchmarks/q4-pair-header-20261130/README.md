# Paired Q4_K aligned header load

This candidate loads the two FP16 coefficients and the 12 packed metadata
bytes of each native Q4_K block together. Each weight block advances by 144
bytes. The kernel requires a 16-byte-aligned base and row stride, a workgroup
of 256 threads, four interleaved F32 inputs and columns divisible by 256.
Tail warps retain the existing dummy-row read and guard the output write.
The half conversion, metadata extraction, quantized nibble values, F32
accumulation order and warp shuffle tree are retained by construction.

The candidate is an optional CUDA source with a C-linkage entry point.
Current builds and dispatch do not select it. The original paired kernel
already uses four quantized byte-load sites per row, so explicit nibble reuse
did not warrant a second implementation.

## Offline evidence

From the worktree root, run the three scripts in order with the bundled
NVRTC/PTXAS 13.1.115 tools. The scripts refuse to overwrite prior evidence,
so use a clean worktree or relocate existing output first.

```powershell
python backend/benchmarks/q4-pair-header-20261130/compile.py
python backend/benchmarks/q4-pair-header-20261130/assemble.py
python backend/benchmarks/q4-pair-header-20261130/inspect.py
```

| SM120 assembly | Paired baseline | Aligned header |
| --- | ---: | ---: |
| Static instructions | 455 | 439 |
| Registers per thread | 80 | 80 |
| Stack / spill store / spill load bytes | 0 / 0 / 0 | 0 / 0 / 0 |
| FP32 fused multiply-add sites | 80 | 80 |
| 128-bit global load sites | 8 | 10 |
| 32-bit global load sites | 7 | 0 |
| 16-bit global load sites | 2 | 0 |
| 8-bit global load sites | 8 | 8 |

The narrower header load sites are replaced by two 128-bit sites, one per
row. Instruction counts describe offline assembly and do not measure latency,
memory traffic, or achieved occupancy.

## GPU validation status

Both the existing factor-2 unroll oracle and the aligned header oracle reached
the existing GPU preflight and exited with status 1 because another GPU
workload remained. preflight.json retains both exits and the desktop snapshot.
No CUDA context was created by either oracle.

On November 30, `check_kernel.py --shared-device` ran all 224 numerical cases
on the RTX 5060 Ti. The three kernels produced byte-identical results and all
12 rejection checks passed. The largest aligned-header error used 4.20% of the
existing float64 error bound. `shared-device-oracle.json` records each case.
The shared-device option permits concurrent applications for numerical checks
and writes a separate artifact. The performance harness requires idle checks.

Three separate Compute Sanitizer launches repeated the same oracle. Use
`compute-sanitizer --tool TOOL --error-exitcode 91 --log-file LOG python -B
backend/benchmarks/q4-pair-header-20261130/check_kernel.py --shared-device --TOOL`
from the repository root with a new output location for logs. Each oracle file
is write-once. Memcheck and synccheck each reported zero errors and racecheck
reported zero hazards. See the `shared-*.log` transcripts and corresponding
per-case JSON files. These checks cover the standalone kernels.

`benchmark.py NEW_OUTPUT_DIRECTORY` compares the existing and aligned-header
kernels on four shapes using CUDA events. Repeat with a second directory and
`--mirror` to reverse order. The first timing attempt stopped at the process
check. Kernel latency, full-model parity and decode throughput remain open.
