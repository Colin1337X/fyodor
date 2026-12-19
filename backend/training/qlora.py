"""GGUF QLoRA storage and projection adjoints.

Every frozen row lives in exactly one packed cache. A projection borrows a
bounded span, dequantizes on the execution device, and drops it after the
matmul. Backpropagation decodes the same rows again instead of retaining a
dense 31B model in the autograd graph.
"""

from dataclasses import dataclass
import hashlib
import os

import torch


# GGML type -> (elements, bytes) per quantization block.
_BLOCKS = {0: (1, 4), 1: (1, 2), 30: (1, 2), 2: (32, 18),
           8: (32, 34), 12: (256, 144), 14: (256, 210)}
_MIB = 1 << 20


def cpu_dequant(packed, ggml_type, columns, dtype=torch.bfloat16):
    """CPU reference for the native GGML layouts in core/llm_quant.c."""
    rows = packed.shape[0]
    if ggml_type in (0, 1, 30):
        original = {0: torch.float32, 1: torch.float16, 30: torch.bfloat16}[ggml_type]
        return packed.view(original).reshape(rows, columns).to(dtype)
    blocks = packed.view(-1, _BLOCKS[ggml_type][1])

    def scale(offset):
        return blocks[:, offset:offset+2].view(torch.float16).float()

    if ggml_type == 8:  # Q8_0
        values = scale(0) * blocks[:, 2:].view(torch.int8)
    elif ggml_type == 2:  # Q4_0
        q = blocks[:, 2:]
        values = scale(0) * (torch.cat((q & 15, q >> 4), 1).float() - 8)
    elif ggml_type == 12:  # Q4_K, eight groups of 32
        lo, minimum, high = blocks[:, 4:16].chunk(3, 1)
        scales = torch.cat((lo & 63, (high & 15) | ((lo >> 6) << 4)), 1)
        mins = torch.cat((minimum & 63, (high >> 4) | ((minimum >> 6) << 4)), 1)
        q = blocks[:, 16:].reshape(-1, 4, 32)
        q = torch.stack((q & 15, q >> 4), dim=2).reshape(-1, 8, 32)
        values = (scale(0) * scales).unsqueeze(-1) * q - (scale(2) * mins).unsqueeze(-1)
    elif ggml_type == 14:  # Q6_K, signed scales per 16 values
        low = blocks[:, :128].reshape(-1, 2, 2, 32)
        low = torch.cat((low & 15, low >> 4), dim=2)
        high = blocks[:, 128:192].reshape(-1, 2, 32)
        high = torch.stack([(high >> shift) & 3 for shift in (0, 2, 4, 6)], dim=2)
        q = (low | (high << 4)).reshape(-1, 16, 16).float() - 32
        scales = blocks[:, 192:208].view(torch.int8)
        values = (scale(208) * scales).unsqueeze(-1) * q
    else:
        raise ValueError(f"Unsupported GGML type {ggml_type}.")
    return values.reshape(rows, columns).to(dtype)


@dataclass
class _Weight:
    offset: int
    kind: int
    rows: int
    columns: int
    row_bytes: int
    vector: bool
    gpu_offset: int = 0
    gpu_rows: int = 0
    gpu: torch.Tensor | None = None
    cpu: torch.Tensor | None = None

    @classmethod
    def from_spec(cls, name, spec):
        shape = spec["shape"]
        kind = spec["type"]
        if len(shape) not in (1, 2) or min(shape) < 1 or kind not in _BLOCKS:
            raise ValueError(f"Invalid or unsupported GGUF weight {name}.")
        rows, columns = (1, shape[0]) if len(shape) == 1 else shape
        block, size = _BLOCKS[kind]
        row_bytes = columns // block * size
        if columns % block or spec["bytes"] != rows * row_bytes or spec["offset"] < 0:
            raise ValueError(f"Invalid GGUF row layout for {name}.")
        return cls(spec["offset"], kind, rows, columns, row_bytes, len(shape) == 1)


class PackedBase:
    def __init__(self, options, device):
        self.device = device
        cuda = device.type == "cuda"
        self.chunk_bytes = (128 if cuda else 4) * _MIB
        if cuda:
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("QLoRA requires CUDA BF16 support.")
            from qlora_cuda import dequant
            self.dequant = dequant
        else:
            self.dequant = cpu_dequant
        self.weights = {name: _Weight.from_spec(name, spec)
                        for name, spec in options["info"].items() if not spec["trainable"]}
        if not self.weights:
            raise ValueError("QLoRA requires frozen GGUF tensors.")
        gpu_limit = int(options["gpu_mib"] * _MIB) if cuda else 0
        cpu_limit = int(options["cpu_mib"] * _MIB)
        if min(gpu_limit, cpu_limit) < 0:
            raise ValueError("Invalid QLoRA offload budgets.")

        # Plan before allocating. Prioritize small normalization vectors. A
        # matrix may span the two caches, always at a complete row boundary.
        ordered = sorted(self.weights.values(), key=lambda w: w.offset)
        end = 0
        for w in ordered:
            if w.offset < end:
                raise ValueError("Overlapping frozen GGUF tensors.")
            end = w.offset + w.rows * w.row_bytes
        if end > os.path.getsize(options["base"]):
            raise ValueError("GGUF tensor exceeds the file size.")
        gpu_used = gpu_bytes = cpu_bytes = 0
        for w in sorted(ordered, key=lambda w: not w.vector):
            start = (gpu_used + 31) & ~31
            w.gpu_rows = max(0, min(w.rows, (gpu_limit - start) // w.row_bytes))
            if w.gpu_rows:
                w.gpu_offset = start
                gpu_used = start + w.gpu_rows * w.row_bytes
                gpu_bytes += w.gpu_rows * w.row_bytes
            cpu_bytes += (w.rows - w.gpu_rows) * w.row_bytes
        if cpu_bytes > cpu_limit:
            raise ValueError(f"QLoRA needs at least {(cpu_bytes + _MIB - 1) // _MIB} MiB of CPU cache "
                             f"with the requested GPU cache.")
        self.stats = dict(
            gpu_limit_bytes=gpu_limit, cpu_limit_bytes=cpu_limit, packed_bytes=gpu_bytes + cpu_bytes,
            gpu_bytes=gpu_bytes, cpu_bytes=cpu_bytes, gpu_slab_bytes=gpu_used,
            gpu_tensors=sum(w.gpu_rows > 0 for w in ordered),
            cpu_tensors=sum(w.gpu_rows < w.rows for w in ordered),
            split_tensors=sum(0 < w.gpu_rows < w.rows for w in ordered), frozen_tensors=len(ordered),
            forward_projections=0, backward_projections=0, embedding_rows=0,
            host_to_device_bytes=0, max_dequant_bytes=0,
        )
        self._load(options["base"], ordered, gpu_used)
        # Vector weights are tiny and stay in FP32. The common F32-on-device
        # case is a direct view into the slab, without another allocation.
        self.vectors = {}
        for name, w in self.weights.items():
            if w.vector:
                packed = w.gpu if w.gpu_rows else w.cpu
                self.vectors[name] = self._decode(w, packed, torch.float32).reshape(-1)

    def _load(self, path, ordered, gpu_used):
        """One ascending read hashes every file byte, including gaps and metadata."""
        slab = torch.empty(gpu_used, dtype=torch.uint8, device=self.device)
        staging = torch.empty(8 * _MIB, dtype=torch.uint8, device="cpu")
        scratch = memoryview(staging.numpy())
        digest = hashlib.sha256()
        with open(path, "rb", buffering=0) as stream:
            def read_exact(view):
                while view:
                    count = stream.readinto(view)
                    if not count:
                        raise ValueError("Truncated GGUF while loading packed weights.")
                    digest.update(view[:count])
                    view = view[count:]

            def skip_to(offset):
                gap = offset - stream.tell()
                while gap > 0:
                    size = min(gap, _MIB)
                    read_exact(scratch[:size])
                    gap -= size

            for w in ordered:
                skip_to(w.offset)
                if w.gpu_rows:
                    size = w.gpu_rows * w.row_bytes
                    dest = slab.narrow(0, w.gpu_offset, size)
                    for start in range(0, size, len(scratch)):
                        length = min(size - start, len(scratch))
                        read_exact(scratch[:length])
                        # Blocking copy before reusing the staging buffer.
                        dest[start:start+length].copy_(staging[:length])
                    w.gpu = dest.view(w.gpu_rows, w.row_bytes)
                if w.rows > w.gpu_rows:
                    w.cpu = torch.empty((w.rows - w.gpu_rows, w.row_bytes), dtype=torch.uint8, device="cpu")
                    host = memoryview(w.cpu.numpy()).cast("B")
                    for start in range(0, len(host), len(scratch)):
                        read_exact(host[start:start+len(scratch)])
            skip_to(os.fstat(stream.fileno()).st_size)
        self.base_sha256 = digest.hexdigest()
        self.stats["base_sha256"] = self.base_sha256

    def _decode(self, w, packed, dtype):
        if packed.device.type != self.device.type:
            self.stats["host_to_device_bytes"] += packed.numel()
            packed = packed.to(self.device, non_blocking=True)
        if w.kind == 0 and dtype == torch.float32:
            return packed.view(torch.float32)
        tensor = self.dequant(packed, w.kind, w.columns, dtype)
        self.stats["max_dequant_bytes"] = max(
            self.stats["max_dequant_bytes"], tensor.numel() * tensor.element_size())
        return tensor

    def chunks(self, w):
        limit = max(1, self.chunk_bytes // (2 * w.columns))
        for offset, part in ((0, w.gpu), (w.gpu_rows, w.cpu)):
            if part is not None:
                for start in range(0, len(part), limit):
                    yield offset + start, part[start:start+limit]

    def embedding(self, ids, name):
        """Gather packed rows first, including repeated IDs. Never decode the table."""
        w = self.weights[name]
        self.stats["embedding_rows"] += ids.numel()
        if w.cpu is None or w.gpu is None:
            table = w.cpu if w.gpu is None else w.gpu
            selected = table.index_select(0, ids.to(table.device))
            return self._decode(w, selected, torch.float32)
        out = torch.empty((len(ids), w.columns), dtype=torch.float32, device=self.device)
        host_ids = ids.cpu()
        for part, offset, mask in ((w.gpu, 0, host_ids < w.gpu_rows),
                                   (w.cpu, w.gpu_rows, host_ids >= w.gpu_rows)):
            indices = mask.nonzero().flatten()
            if len(indices):
                selected = part.index_select(0, (host_ids[indices] - offset).to(part.device))
                out.index_copy_(0, indices.to(self.device), self._decode(w, selected, torch.float32))
        return out

    def linear(self, x, name):
        return _FrozenProjection.apply(x, self, name)


class _FrozenProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, base, name):
        w = base.weights[name]
        ctx.base, ctx.weight = base, w
        base.stats["forward_projections"] += 1
        inputs = x.to(torch.bfloat16)
        out = x.new_empty((len(x), w.rows))
        for start, packed in base.chunks(w):
            weight = base._decode(w, packed, torch.bfloat16)
            out[:, start:start+len(packed)] = inputs @ weight.T
            del weight
        return out

    @staticmethod
    def backward(ctx, grad_output):
        base, w = ctx.base, ctx.weight
        base.stats["backward_projections"] += 1
        grad = grad_output.new_zeros((len(grad_output), w.columns))
        for start, packed in base.chunks(w):
            weight = base._decode(w, packed, torch.bfloat16)
            incoming = grad_output[:, start:start+len(packed)].to(torch.bfloat16)
            grad.add_(incoming @ weight)
            del weight
        return grad, None, None
