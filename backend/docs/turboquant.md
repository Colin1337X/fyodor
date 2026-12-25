# Experimental TurboQuant KV precision

`NYA_COMPUTE=cpu NYA_KV_TYPE=turboquant3` or `turboquant4` selects
native C compressed KV during text inference. `f32` (also unset) remains the
default. Benchmark JSON reports the actual session precision and
`cpu-turboquant-reference`, never an F32 or GPU result for this mode.
These settings describe the native nya CPU provider. For the separate Taffy
engine, see [TurboQuant on CPU and CUDA](../../integration/llama/README.md#turboquant-on-cpu-and-cuda)
for MTP, draft models and device placement.

The original implementation follows [TurboQuant, Zandieh et al. (2025),
algorithms 1/2 and QJL](https://arxiv.org/abs/2504.19874).
No upstream code was copied. The paper is CC BY 4.0.
A shared Gaussian orthogonal rotation (twice-reorthogonalized QR), a sphere
coordinate Lloyd-Max codebook, packed scalar indices, and Gaussian QJL residual
correction implement keys at (bits-1)+1 bits and values at bits bits.
Codebooks use midpoint quadrature of the exact coordinate density, without
model calibration. Each cache computes the density samples once for both
codebooks. The codec uses dense transforms and groups up to four neighboring
queries per KV head. On x86 GCC and Clang builds the packed codec checks for
AVX2 at runtime. Use `NYA_CPU_ISA=scalar` to test the scalar codec.

A vector additionally stores its F32 norm; keys store an F32 residual norm.
Byte padding and those norms count toward storage. At width 128, 3-bit keys
are 56 bytes and values are 52 bytes: 108 bytes per KV head per token versus
1024 F32 bytes. Shared dense transforms, scratch and object overhead count in
`nya_turboquant_bytes`; for short contexts that overhead can outweigh savings.
The model integration keeps only one-token F32 staging, not an F32 shadow cache.
CPU session `kv_bytes` includes compressed storage, transform and codec scratch;
this is host memory, not VRAM. Ordinary run-state scratch is separate.

Public C API: `backend/include/turboquant.h`. Widths 32..512; codec bit widths
2..4, runtime exposes 3 and 4. Each request owns the cache. Store is atomic
on invalid input and supports append/overwrite, enabling prefix replay.
Packed-key query products and weighted rotated values are consumed by stable
online softmax without materializing a full F32 cache or attention matrix.
Seed fixes transforms for a cache; serialization of these experimental caches
is not supported. Cross-platform byte-identical transforms are not promised.

`nya_turboquant_from_tables` creates an empty cache that borrows immutable
tables from a cache created by `nya_turboquant_create`. Keep that owner alive
until all borrowers are freed. Each borrower has independent token storage and
scratch. Its byte count includes the tables, so summing cache sizes can count
shared tables more than once. Taffy uses this API for repeated CPU requests.

On AVX2 CPUs, the structured 4-bit encoder computes norms for two
vectors together, keeping the original coordinate order within each
sum. It uses the rounded key norm stored in the cache when computing
the residual. Each worker handles its own vectors and processes an odd
last vector separately. The transform applies the input diagonal during
the first Walsh–Hadamard butterfly. The encoder classifies four coordinates
at a time and packs the sketch signs into the key nibbles.

In structured 4-bit attention, each key nibble supplies a centroid and
a sketch sign. Pairs of query heads sharing a KV head score eight rows
at a time. Groups of three or four score four rows at a time and precompute
the 16 weighted value centroids for each row. Both paths can accumulate
four consecutive values in one pass over the output buffer while the
running softmax maxima stay fixed. A new maximum flushes pending values
in token order before rescaling. A short final batch keeps the same order.
Output normalization stays in double precision until conversion to float.
The packed layout is unchanged.

The scalar parity tests cover widths 32 through 512, zero norms,
one- and two-token graph writes, partial batches, and softmax rescaling
when only some heads see a new maximum.

The structured constructor `nya_turboquant_create_fast` uses two
Walsh–Hadamard transforms with random sign diagonals for the rotation and
a separate structured sketch with a Gaussian diagonal. It accepts 4-bit
caches with power-of-two widths from 32 to 512. The rotation is orthogonal
but has a different distribution from the QR rotation. Sketch rows are
correlated, so variance and model output can differ. The compact factors
take four doubles per coordinate across both transforms. The CPU path is
opt-in through [the CPU experiment settings](../../integration/llama/README.md#cpu-experiments).

Taffy CUDA uses the structured transform by default for eligible 4-bit layers.
Set `NYA_TQ_FAST_TRANSFORM=0` before launch to use the earlier dense projection.
The dense and structured table accessors reject each other's layout. CUDA
stores four width-sized diagonals and 24 codebook entries per physical layer.
At width 512 this reduces the table allocation from 4,194,496 to 16,576 bytes.
Each KV head still uses 524 bytes per token. The device encoder stores each
key centroid and QJL sign in a single nibble. Attention reads those nibbles
directly, and the MTP assistant reuses the target's physical cache.

Each CUDA session reuses one temporary buffer for its sequential attention
calls. It grows to fit the largest tile. Each physical layer keeps its own
packed rows and sequence length. The backend counts the shared buffer once
in `device_scratch_bytes` and reports the packed cache in `device_kv_bytes`.

Validation separates two contracts: math equivalence to attention over the
decoded cache, and lossy error versus original F32 KV/logits. Synthetic MSE,
QJL bias across seeds, finite outputs and exact request replay do not establish
real-model perplexity or long-context retrieval quality. Existing F32 tolerances
remain unchanged. Do not compare this mode to an F32 llama.cpp run as if the
precision were matched. Long-context retrieval quality needs separate testing.

Measured 12-token real-model logit RMSE versus F32 is 1.65/0.69 (3/4-bit)
for TinyLlama and 3.90/1.73 for Gemma4 12B. These are substantial changes;
quality-neutral deployment is not established. Reproducible diagnostic evidence:
`backend/benchmarks/turboquant-flash-20261029`.
