"""Estimate single-GPU Gemma 4 31B decode-trial splits without loading weights.

python -B scripts/split_budget.py --model MODEL.gguf --planner PATH/TO/fyodor-plan

The JSON keys under plans are FYODOR_SPLIT settings. All sizes are bytes unless
marked otherwise. A fit is a preflight estimate for a single sequence with flash
attention. Recheck free memory before launching and measure actual peaks.
"""
import argparse
from collections import Counter
import json
import math
import mmap
import os
from pathlib import Path
import struct
import subprocess


MIB = 1 << 20
CONTEXT = 66080
UBATCHES = (128, 256, 512, 1024)
LAYERS = 60
WINDOW = 1024
SWA = [i % 6 != 5 for i in range(LAYERS)]
TYPES = {0: (1, 4), 12: (256, 144), 14: (256, 210)}  # F32, Q4_K, Q6_K


def padded(value, alignment=256):
    return (value + alignment - 1) // alignment * alignment


def tensor_index(data, file_bytes):
    """Read a bounded GGUF v3 directory. Leave vocabulary and weight data in place."""
    formats = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
               10: "Q", 11: "q", 12: "d"}

    def take(fmt):
        size = struct.calcsize("<" + fmt)
        raw = data.read(size)
        if len(raw) != size:
            raise ValueError("Truncated GGUF directory")
        return struct.unpack("<" + fmt, raw)[0]

    def skip(size):
        if size > len(data) - data.tell():
            raise ValueError("GGUF metadata exceeds directory limit")
        data.seek(size, 1)

    def string():
        size = take("Q")
        if size > 1024:
            raise ValueError("Invalid GGUF identifier")
        raw = data.read(size)
        if len(raw) != size:
            raise ValueError("Truncated GGUF identifier")
        return raw.decode("utf-8")

    def value(kind, keep):
        if kind == 8:
            return string() if keep else skip(take("Q"))
        if kind == 9:
            subtype, count = take("I"), take("Q")
            if count > 1 << 20 or (keep and count > LAYERS):
                raise ValueError("Unexpected GGUF array length")
            if subtype == 8 and not keep:
                for _ in range(count):
                    skip(take("Q"))
                return
            if subtype not in formats:
                raise ValueError("Unexpected GGUF array type")
            if keep:
                return [take(formats[subtype]) for _ in range(count)]
            return skip(count * struct.calcsize("<" + formats[subtype]))
        if kind not in formats:
            raise ValueError("Unknown GGUF metadata type")
        return take(formats[kind])

    if data.read(4) != b"GGUF" or take("I") != 3:
        raise ValueError("Expected GGUF v3")
    tensors, fields = take("Q"), take("Q")
    if tensors != 833 or fields > 4096:
        raise ValueError("Unexpected Gemma 4 31B directory size")
    expected = {
        "general.architecture": "gemma4", "general.alignment": 32,
        "gemma4.block_count": LAYERS, "gemma4.embedding_length": 5376,
        "gemma4.feed_forward_length": 21504, "gemma4.attention.head_count": 32,
        "gemma4.attention.head_count_kv": [16 if local else 4 for local in SWA],
        "gemma4.attention.shared_kv_layers": 0, "gemma4.attention.sliding_window": WINDOW,
        "gemma4.attention.sliding_window_pattern": SWA,
        "gemma4.attention.key_length": 512, "gemma4.attention.value_length": 512,
        "gemma4.attention.key_length_swa": 256, "gemma4.attention.value_length_swa": 256,
    }
    metadata = {}
    for _ in range(fields):
        key = string()
        if key in metadata:
            raise ValueError("Duplicate GGUF metadata key")
        metadata[key] = value(take("I"), key in expected)
    metadata.setdefault("general.alignment", 32)
    for key, wanted in expected.items():
        if metadata.get(key) != wanted:
            raise ValueError("Unsupported GGUF geometry at " + key)

    index, sizes, spans = {}, Counter(), []
    for _ in range(tensors):
        name, rank = string(), take("I")
        if name in index or rank not in (1, 2):
            raise ValueError("Duplicate or invalid tensor " + name)
        dims = tuple(take("Q") for _ in range(rank))
        kind, offset = take("I"), take("Q")
        if kind not in TYPES or min(dims) == 0 or dims[0] % TYPES[kind][0]:
            raise ValueError("Unsupported GGML type or row width at " + name)
        block, size = TYPES[kind]
        length = math.prod(dims) // block * size
        spans.append((offset, length))
        sizes[kind] += length
        index[name] = (dims, length)
    start, end = padded(data.tell(), 32), 0
    for offset, length in sorted(spans):
        if offset != padded(end, 32) or start + offset + length > file_bytes:
            raise ValueError("Invalid GGUF tensor extent")
        end = offset + length
    return index, sizes


def inventory(model):
    with Path(model).open("rb") as source:
        size = os.fstat(source.fileno()).st_size
        with mmap.mmap(source.fileno(), min(size, 32 * MIB), access=mmap.ACCESS_READ) as data:
            tensors, sizes = tensor_index(data, size)

    def weight(name, *shape):
        dims, length = tensors.pop(name + ".weight", (None, None))
        if dims != shape:
            raise ValueError("Missing or malformed weight " + name)
        return length

    embedding = weight("token_embd", 5376, 262144)
    shared = embedding + weight("output_norm", 5376)
    rope = weight("rope_freqs", 256)
    rows = []
    for i, local in enumerate(SWA):
        prefix = f"blk.{i}."
        head, width = (256, 4096) if local else (512, 2048)
        ffn = (weight(prefix + "ffn_gate", 5376, 21504) + weight(prefix + "ffn_up", 5376, 21504)
               + weight(prefix + "ffn_down", 21504, 5376))
        weights = ffn + weight(prefix + "layer_output_scale", 1)
        for name in ("attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm"):
            weights += weight(prefix + name, 5376)
        weights += weight(prefix + "attn_q_norm", head) + weight(prefix + "attn_k_norm", head)
        weights += weight(prefix + "attn_q", 5376, head * 32)
        weights += weight(prefix + "attn_output", head * 32, 5376)
        weights += weight(prefix + "attn_k", 5376, width)
        if local:
            weights += weight(prefix + "attn_v", 5376, width)
        # Full attention projects both K and V with attn_k but stores both.
        rows.append(dict(layer=i, sliding=local, weights=weights, ffn=ffn, kv_stride=4 * width))
    if tensors or shared + rope + sum(row["weights"] for row in rows) != sum(sizes.values()):
        raise ValueError("Unaccounted GGUF weights")
    return dict(file_bytes=size, weights_bytes=sum(sizes.values()), q4_k_bytes=sizes[12],
                q6_k_bytes=sizes[14], shared=shared, embedding=embedding, rope=rope, layers=rows)


def split_budget(graph, native, *, ubatch=512, ram_mib=None, vram_mib=None):
    """Check companion totals and estimate each eligible decode_trial split."""
    if type(ubatch) is not int or ubatch not in UBATCHES:
        raise ValueError("Unsupported microbatch size")
    if not isinstance(native, dict):
        raise ValueError("Missing fyodor-plan result")
    rows = graph["layers"]
    full = padded(CONTEXT)

    def cells(row, batch):
        return padded(min(full, WINDOW + batch)) if row["sliding"] else full

    # fyodor-plan currently uses a fixed 512 microbatch for its CPU companion.
    expected = dict(version=1, ok=True, supported=True, architecture="gemma4",
                    engine="llama-fyodor", kv_type="f16", context_length=CONTEXT,
                    window=WINDOW, local_layers=50, global_layers=10, tensors=833,
                    kv_bytes=sum(cells(r, 512) * r["kv_stride"] for r in rows),
                    active_kv_bytes=sum((WINDOW if r["sliding"] else CONTEXT) * r["kv_stride"]
                                        for r in rows))
    for key in ("file_bytes", "weights_bytes", "q4_k_bytes", "q6_k_bytes"):
        expected[key] = graph[key]
    for key, wanted in expected.items():
        if native.get(key) != wanted:
            raise ValueError("fyodor-plan disagrees with GGUF or cache configuration at " + key)

    limits = {}
    for device, cap in (("ram", ram_mib), ("vram", vram_mib)):
        measured = native.get(device, {})
        if not isinstance(measured, dict):
            raise ValueError("Missing memory snapshot for " + device)
        free, total = measured.get("free"), measured.get("total")
        if type(free) is not int or type(total) is not int or not 0 <= free <= total or total <= 0:
            raise ValueError("Missing or inconsistent memory snapshot for " + device)
        if cap is not None and (type(cap) is not int or cap < 0):
            raise ValueError("Invalid memory cap for " + device)
        limits[device] = dict(free=free, total=total, available=min(free, cap * MIB) if cap is not None else free)

    # The host allowance covers companion scratch, metadata, transient copies
    # and memory fluctuations. CUDA has an additional 512 MiB for the driver
    # and workspace. The host-ffn 512 trial's device-free delta at context
    # creation exceeded payload by 1,353 MiB. Keep >512 MiB above that delta.
    # These allowances do not guarantee runtime peaks.
    reserve_mib = {"ram": 1536, "vram": 2048}
    layers = [dict(r, cells=cells(r, ubatch), kv=cells(r, ubatch) * r["kv_stride"]) for r in rows]
    total_kv = sum(r["kv"] for r in layers)

    def budget(device, weights, kv):
        payload = weights + kv
        reserve = (reserve_mib[device] + (512 if ubatch > 512 else 0)) * MIB
        required = payload + reserve
        return dict(weights=weights, kv=kv, payload=payload, reserve=reserve,
                    required=required, margin=limits[device]["available"] - required)

    def placement(count, host_ffn=False):
        cut = LAYERS - count
        cpu, gpu = layers[:cut], layers[cut:]
        move = sum(r["ffn"] for r in gpu) if host_ffn else 0
        # Despite tied weights, b10809 with LLAMA_LOAD_MODE_NONE logged a
        # 14,220.55 MiB host-ffn CPU buffer, including another 1,102.5 MiB
        # token table. Charge this copy on both policies, once per model.
        cpu_weights = graph["shared"] + graph["embedding"] + sum(r["weights"] for r in cpu) + move
        gpu_weights = sum(r["weights"] for r in gpu) - move
        if any(not r["sliding"] for r in cpu):
            cpu_weights += graph["rope"]
        if any(not r["sliding"] for r in gpu):
            gpu_weights += graph["rope"]
        ram = budget("ram", cpu_weights, sum(r["kv"] for r in cpu))
        vram = budget("vram", gpu_weights, sum(r["kv"] for r in gpu))
        # The pinned llama.cpp includes the virtual output slot in n_gpu_layers.
        return dict(fit=min(ram["margin"], vram["margin"]) >= 0,
                    first_gpu_layer=cut, n_gpu_layers=-1 if host_ffn else count + 1,
                    ram=ram, vram=vram)

    plans = {str(k): placement(k) for k in range(1, LAYERS + 1)}
    plans["host-ffn"] = placement(LAYERS, True)
    # Prefer a contiguous suffix to keep intermediate activations on device.
    priority = [str(k) for k in range(LAYERS, 0, -1)] + ["host-ffn"]
    choice = next((key for key in priority if plans[key]["fit"]), None)
    return dict(version=1, fit=choice is not None, recommended=choice, context=CONTEXT,
                ubatch=ubatch, flash=True, kv_type="f16", swa_full=False, offload_kqv=True,
                cpu_tied_output=True, weights_bytes=graph["weights_bytes"], kv_bytes=total_kv,
                shared_cpu_bytes=graph["shared"], tied_output_copy_bytes=graph["embedding"],
                rope_bytes_per_global_backend=graph["rope"],
                limits=limits, layers=layers, plans=plans)


def plan_split(model, planner, **options):
    graph = inventory(model)
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("FYODOR_", "NYA_", "GGML_", "LLAMA_"))}
    native = json.loads(subprocess.check_output(
        [planner, model, str(CONTEXT), "llama-fyodor"], env=env, timeout=120))
    return split_budget(graph, native, **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--planner", type=Path, required=True)
    parser.add_argument("--ubatch", type=int, choices=UBATCHES, default=512)
    parser.add_argument("--ram-mib", type=int, help="Cap observed free RAM in MiB")
    parser.add_argument("--vram-mib", type=int, help="Cap observed free VRAM in MiB")
    try:
        result = plan_split(**vars(parser.parse_args()))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0 if result["fit"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
