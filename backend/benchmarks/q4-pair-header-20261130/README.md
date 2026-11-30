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

Once the device is clear, run check_kernel.py from the worktree root. It uses
the same 224 cases, byte equality to the native metadata kernel, independent
float64 error bounds, and input/output guards as the factor-2 oracle. Four
additional rejection cases verify the new alignment guards. The test accepts
the existing memcheck, racecheck and synccheck labels for instrumented runs.
Kernel timing, full-model parity and throughput validation are pending.
