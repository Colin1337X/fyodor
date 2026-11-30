# Decode-first target architecture

Status: implementation plan, 2026-11-30. This describes the target and the first
parallel implementation batch; it does not declare the performance target met.
The current source and per-run evidence take precedence over older plans.

## Objective and scope

Reach at least 125% of llama.cpp throughput for both short and long decode on
equivalent, explicitly recorded workloads. Optimize decode first. Preserve
native training, checkpoint/resume, export, CPU inference, API and TUI behavior.
Prefill performance and new training optimizations follow the decode milestone.

The product remains C17/C23. General optional C++ belongs in root `optcpp/`;
dedicated CUDA components stay in `CUDA/`, with ROCm, MLX and Vulkan independently
detachable. This root location follows the user's later instruction, superseding
the original brief's `backend/optcpp` location. Benchmark tooling may use Python;
the deployed runtime does not acquire a Python or foreign framework dependency.

## Existing boundaries to preserve

| Layer | Existing owner | Target responsibility |
|---|---|---|
| Application | `fyodor-client`, `fyodor-inference`, HTTP server, TUI | Validate requests, cancellation, presentation and resource identity |
| Model and generation | `model.c`, `generation.c`, `llm_cpu.c` | Fyodor-owned tensors, tokenization, sampling, MTP acceptance and session semantics |
| Compute contract | `compute.h`, `compute_backend.h`, `compute.c` | C descriptors, provider selection, ownership and truthful feature/status reporting |
| Resident execution | Provider `plan_*` operations | Immutable resident weights; request-owned KV, scratch, graph capture and replay |
| Kernels | Native C, `CUDA/`, `optcpp/`, `backend/vulkan/`, `rocm/`, `mlx/` | Shape/precision-specific implementations with explicit eligibility |
| Training | Training graphs, executors and resident sessions | Preserve parameter leases, gradients, optimizer state and checkpoint semantics |
| Evidence | Benchmark scripts and immutable run artifacts | Separate correctness, diagnostics, throughput and comparison eligibility |

Do not merge generic named-tensor execution and autoregressive generation merely
to make a single interface: their lifecycles differ. Reuse compute capabilities
and allocation rules where the semantics actually match.

## Provider and execution contract

Distinguish four facts: a provider name is known, its implementation was compiled,
its runtime initialized, and a specific operation/shape is supported. A compiled
feature mask is not evidence that hardware or a particular model is supported.
Initialization reporting must not create a second context just to probe status.

The CPU path stays available without optional source directories, SDKs or a C++
compiler. Missing providers are excluded during configuration. Unsupported plans
are declined before execution. Existing operation fallback semantics remain
explicit; a partially executed resident plan cannot silently continue on stale
CPU state. After a failed mutating operation, discard or reset the affected
session according to its existing contract.

Contexts own resident immutable weights and provider resources. Plans own KV,
scratch and capture state, and borrow model/context storage. Destroy plans before
contexts, then release model mappings. MTP verification and rewind preserve the
same position, retained-window and hidden-state invariants as ordinary decode.

## Decode pipeline

1. Validate model, precision, context capacity and operation support in C.
2. Create a resident plan and reserve bounded reusable scratch.
3. Keep quantized weights and KV resident through target and draft execution.
4. Dispatch kernels by measured shape eligibility, with reference fallbacks.
5. Reuse graph captures where pointer, shape and state invariants allow it.
6. Return only sampling/acceptance data needed by the host; expose diagnostic
   readback separately from the normal decode loop.

Prioritize measured Q4 matrix-vector/batched matrix-vector cost and long-context
attention. Start with the already prepared paired-row Q4 unroll candidate; do not
promote it based on static register counts or a single microbenchmark. Retain
rejected candidates and their evidence. A kernel improvement must survive the
representative model, MTP modes, both context lengths and unchanged numerical
checks before becoming default dispatch.

Flash-Decoding++ and portable online-softmax implementations already exist as
optional work. They are not complete upstream FA4 integration. FA4 AOT and any
FP16/BF16 path need separate precision and hardware contracts. SM120 support must
not imply B200 pipeline support; CUDA compilation must not imply RDNA/CDNA
execution. Vulkan residency and AMD-specific implementations remain explicit
future work, not capabilities inferred from a source file's presence.

## Measurement and reporting

Normal timing uses an optimized executable without Compute Sanitizer, compiler
memcheck instrumentation or diagnostic per-layer synchronization. Correctness
and sanitizer runs are separate artifacts bound to source/build identities.
Never interpret instrumented token latency as production throughput.

Each run records executable/model hashes, revision and dirty state, command and
environment, provider/device, quantization/KV precision, prompt/context sizes,
generation count, MTP mode, warmups, repetition order, raw timings and telemetry.
Compute decode tokens/sec from the measured decode interval, excluding load and
prefill. Preserve incomplete runs and explain why they are incomplete.

Reports distinguish measured throughput from an accepted comparison. An eligible
comparison needs matched workloads and explicit correctness/environment evidence;
missing or failed GPU coverage remains visible. A basic nvidia-smi sample cannot
be relabeled continuous process coverage. Historical baselines are labeled as
historical and do not establish a fresh win. No automated report may silently
loosen existing acceptance gates.

For eligible comparisons, percent of llama.cpp is
`100 * Fyodor_tokens_per_second / llama_tokens_per_second`. The milestone is met
only when both independently measured short and long results reach 125%. No
arbitrary aggregate completion percentage substitutes for those two values.

The completed normal run `normal-benchmark-20261115132519` measured MTP-joint3 at
56.319 tokens/sec short and 39.849 tokens/sec at an 8205-token prompt, three
repetitions per mode/context with 32 generated tokens. It lacks a fresh llama.cpp
reference and continuous per-process coverage, so these are observations, not an
accepted updated comparison. Its original artifacts remain in the user's
`saved-results` directory.

## First implementation batch

Three GPT-6.2 Sol agents work in the existing engineering checkout with disjoint
file ownership; the coordinator owns this plan, review and integration.

| Workstream | Deliverable | Acceptance |
|---|---|---|
| Backend contract | Additive initialization/status and compiled-feature reporting; repair demonstrated removal/build gating defects | Strict C17/C23 and safe copied-tree physical-removal tests |
| Decode kernels | Validate paired Q4 candidate, implement justified optimization or preserve a rejected experiment | Independent numerical/guard checks, repeatable kernel timing, no unsupported model-speed claim |
| Benchmark contract | Maintainable normal-run/report tooling with comparable-baseline validation and saved provenance | Synthetic malformed/mismatched evidence tests plus ingestion of real saved results |

Only the decode agent runs GPU work initially. Model benchmarking follows after
exclusive GPU ownership is released and integration passes review. CPU builds
use separate build directories. Agents do not commit or merge; the coordinator
stages only reviewed changes and preserves unrelated user modifications.

## Following milestones

1. Integrate this batch and verify strict C builds and fallback behavior.
2. Run controlled normal-speed short/long model comparisons against llama.cpp,
   save results automatically and report the two actual percentages.
3. Iterate on the dominant measured decode costs until both reach 125%, without
   relaxing correctness or treating MTP workloads as equivalent by assumption.
4. Extend the validated resident pipeline to Vulkan/AMD where hardware/compiler
   evidence is available; preserve explicit unavailable states elsewhere.
5. Surface the same capability and timing truth in TUI/API, then resume training
   performance work with checkpoint/resume and convergence validation intact.

Completing this first batch is an architectural checkpoint, not completion of
the broader runtime, FA4, portability or performance objectives.
