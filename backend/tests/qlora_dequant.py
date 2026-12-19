"""Exercise CUDA QLoRA unpacking on generated GGML blocks, with no model files.

Run with a CUDA-enabled PyTorch interpreter and NVRTC available.
"""
from pathlib import Path
import random
import struct
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import qlora_cuda


def half(rng):
    encoded = struct.pack("<e", rng.uniform(-0.1, 0.1))
    return encoded, struct.unpack("<e", encoded)[0]


def block(kind, rng):
    """Encode independent scalar samples, keeping their original F32 values."""
    if kind == 0:
        data = struct.pack("<f", rng.uniform(-10, 10))
        return data, list(struct.unpack("<f", data))
    if kind == 1:
        data, d = half(rng)
        return data, [d]
    if kind == 30:
        data = struct.pack("<f", rng.uniform(-10, 10))[2:]
        return data, [struct.unpack("<f", b"\0\0" + data)[0]]

    scale, d = half(rng)
    if kind == 8:
        q = [rng.randrange(-128, 128) for _ in range(32)]
        return scale + struct.pack("32b", *q), [d * x for x in q]
    if kind == 2:
        q = [rng.randrange(16) for _ in range(32)]
        packed = bytes(lo + 16 * hi for lo, hi in zip(q[:16], q[16:]))
        return scale + packed, [d * (x - 8) for x in q]
    if kind == 12:
        minimum, m = half(rng)
        scales = [rng.randrange(64) for _ in range(8)]
        offsets = [rng.randrange(64) for _ in range(8)]
        header = bytearray(12)
        for i in range(4):
            header[i] = scales[i] | ((scales[i + 4] >> 4) << 6)
            header[i + 4] = offsets[i] | ((offsets[i + 4] >> 4) << 6)
            header[i + 8] = (scales[i + 4] & 15) | ((offsets[i + 4] & 15) << 4)
        groups = [[rng.randrange(16) for _ in range(32)] for _ in range(8)]
        packed = bytes(a | (b << 4) for even, odd in zip(groups[::2], groups[1::2])
                       for a, b in zip(even, odd))
        reference = [d * s * x - m * bias for group, s, bias in zip(groups, scales, offsets)
                     for x in group]
        return scale + minimum + header + packed, reference
    assert kind == 14
    scales = [rng.randrange(-128, 128) for _ in range(16)]
    q = [rng.randrange(-32, 32) for _ in range(256)]
    low, high = bytearray(), bytearray()
    for start in (0, 128):
        codes = [v + 32 for v in q[start:start + 128]]
        low.extend((a & 15) | ((b & 15) << 4) for a, b in zip(codes[:64], codes[64:]))
        for lane in range(32):
            high.append(sum((v >> 4) << (2 * i) for i, v in enumerate(codes[lane::32])))
    reference = [d * scales[i // 16] * value for i, value in enumerate(q)]
    return low + high + struct.pack("16b", *scales) + scale, reference


def check(kind, blocks, stream):
    rng = random.Random(1907 + kind)
    rows = 3
    packed, expected = bytearray(), []
    for _ in range(rows * blocks):
        data, values = block(kind, rng)
        packed.extend(data)
        expected.extend(values)
    target = torch.tensor(expected, dtype=torch.float32).view(rows, -1)
    # Deliberately use an odd storage offset, even on types with 16-bit scales.
    with torch.cuda.stream(stream):
        raw = torch.tensor([0] + list(packed), dtype=torch.uint8, device="cuda")
        source = raw[1:].view(rows, -1)
        for dtype in (torch.float32, torch.bfloat16):
            output = qlora_cuda.dequant(source, kind, target.shape[1], dtype)
            assert output.device == source.device and output.dtype == dtype and output.is_contiguous()
            torch.testing.assert_close(output.cpu(), target.to(dtype), rtol=0, atol=0)
    print(f"GGML type {kind}, {tuple(target.shape)} matches scalar F32 and BF16 exactly.")


def main():
    assert not torch.cuda.is_initialized(), "Importing qlora_cuda initialized CUDA"
    print(f"PyTorch {torch.__version__}, {torch.cuda.get_device_name(0)}")
    stream = torch.cuda.Stream()
    for kind, blocks in ((0, 279), (1, 279), (30, 279), (2, 7), (8, 7), (12, 21), (14, 84)):
        check(kind, blocks, stream)
    source = torch.zeros((2, 144), dtype=torch.uint8, device="cuda")
    for args in ((source, 12, 255), (source, 14, 256), (source, 999, 256),
                 (source.T, 12, 256), (source.cpu(), 12, 256), (source, 12, 256, torch.float16)):
        try:
            qlora_cuda.dequant(*args)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid QLoRA inputs accepted.")
    print("Input validation passed.")


if __name__ == "__main__":
    main()
