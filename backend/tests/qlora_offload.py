"""CPU-only QLoRA regression tests on synthetic packed GGUF payloads.

    python -B backend/tests/qlora_offload.py

The native bridge supplies file offsets and shapes. These tests generate the
same metadata and raw rows directly, without requiring a model or CUDA runtime.
"""

import hashlib
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "training"), str(HERE)]
from qlora import PackedBase, cpu_dequant
from qlora_dequant import block
from torch_backend import Trainer


def gemma_layout(shapes, ple):
    """One K=V source, a local block and two later readers of the first block."""
    del shapes["output.weight"]
    layout = dict(token_embedding="token_embd.weight", output="token_embd.weight",
                  output_norm="output_norm.weight", ple=ple, softcap=3.0, blocks=[])
    if ple:
        layout.update(ple_embedding="per_layer_token_embd.weight",
                      ple_projection="per_layer_model_proj.weight", ple_norm="per_layer_proj_norm.weight")
        shapes[layout["ple_embedding"]] = (259, ple * 4)
        shapes[layout["ple_projection"]] = (ple * 4, 32)
        shapes[layout["ple_norm"]] = (ple,)
    for i, source in enumerate((0, 1, 0, 0)):
        prefix = f"blk.{i}."
        block = dict(head_dimension=8, heads=4, kv_heads=2, kv_source=source,
                     frequencies=[1., .1, .01, .001], sliding_window=2 if i == 1 else 0,
                     key=None, key_norm=None, value=None)
        for key, stem in (("query", "attn_q"), ("attention_norm", "attn_norm"),
                          ("attention_output", "attn_output"), ("feed_forward_norm", "ffn_norm"),
                          ("feed_forward_gate", "ffn_gate"), ("feed_forward_up", "ffn_up"),
                          ("feed_forward_down", "ffn_down")):
            block[key] = prefix + stem + ".weight"
        extra = {"query_norm": (8,), "attention_post_norm": (32,), "ffn_post_norm": (32,),
                 "output_scale": (1,)}
        if source == i:
            block["key"] = prefix + "attn_k.weight"
            extra["key_norm"] = (8,)
        else:
            del shapes[prefix + "attn_k.weight"]
        if i == 1:
            block["value"] = prefix + "attn_v.weight"
        else:
            del shapes[prefix + "attn_v.weight"]
        if ple:
            extra.update(ple_gate=(ple, 32), ple_projection=(32, ple), ple_norm=(32,))
        for key, shape in extra.items():
            block[key] = prefix + key + ".weight"
            shapes[block[key]] = shape
        layout["blocks"].append(block)
    return layout


def fixture(path, gemma_ple=None):
    """Use a small LLaMA by default, or a four-block Gemma with optional PLE."""
    rng = np.random.default_rng(138)
    layers = 2 if gemma_ple is None else 4
    shapes = {"token_embd.weight": (259, 32), "output.weight": (259, 32),
              "output_norm.weight": (32,)}
    for layer in range(layers):
        for key, shape in {
            "attn_norm": (32,), "attn_q": (32, 32), "attn_k": (16, 32),
            "attn_v": (16, 32), "attn_output": (32, 32), "ffn_norm": (32,),
            "ffn_gate": (64, 32), "ffn_up": (64, 32), "ffn_down": (32, 64),
        }.items():
            shapes[f"blk.{layer}.{key}.weight"] = shape
    gemma = None if gemma_ple is None else gemma_layout(shapes, gemma_ple)
    specs, adapters, lora = {}, {}, {}
    with path.open("wb") as f:
        # Unknown metadata, inter-tensor padding and trailing bytes must all
        # contribute to the checkpoint identity even when not cached.
        f.write(b"header" + bytes(2**20))
        for name, shape in shapes.items():
            if len(shape) == 1:
                kind, data = 0, np.ones(shape, dtype="<f4").tobytes()
            else:
                kind = 8
                blocks = rng.integers(0, 255, (np.prod(shape) // 32, 34), dtype=np.uint8)
                blocks[:, :2] = np.frombuffer(np.float16(.0007).tobytes(), dtype=np.uint8)
                data = blocks.tobytes()
                if name not in ("token_embd.weight", "per_layer_token_embd.weight"):
                    a, b = name + ".lora_a", name + ".lora_b"
                    adapters[a] = rng.normal(0, .02, (4, shape[1])).astype(np.float32)
                    adapters[b] = np.zeros((shape[0], 4), np.float32)
                    lora[name] = [a, b]
            specs[name] = dict(shape=shape, offset=f.tell(), trainable=False, type=kind, bytes=len(data))
            f.write(data + b"padding")
        f.write(b"trailer")
    for name, array in adapters.items():
        specs[name] = dict(shape=array.shape, trainable=True)
    config = dict(dimension=32, heads=4, kv_heads=2, layers=layers, context=6, eps=1e-5,
                  rope=10000., trainable=list(adapters), lora=lora,
                  qlora=dict(info=specs, base=str(path), gpu_mib=0, cpu_mib=1))
    if gemma:
        config["gemma"] = gemma
    return config, adapters


class OffloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.path = Path(directory.name) / "synthetic.gguf"
        cls.config, cls.adapters = fixture(cls.path)

    def trainer(self):
        engine = Trainer(self.config, self.adapters, 1)
        # Force many chunks even for small matrices, including a short final row group.
        engine.base.chunk_bytes = 2048
        return engine

    def test_all_native_formats_match_scalar_reference(self):
        for kind in (0, 1, 30, 2, 8, 12, 14):
            with self.subTest(ggml_type=kind):
                rng = random.Random(926 + kind)
                raw, expected = bytearray(), []
                for _ in range(3 * 11):
                    data, values = block(kind, rng)
                    raw.extend(data)
                    expected.extend(values)
                target = torch.tensor(expected).view(3, -1)
                packed = torch.frombuffer(raw, dtype=torch.uint8).view(3, -1)
                for dtype in (torch.float32, torch.bfloat16):
                    result = cpu_dequant(packed, kind, target.shape[1], dtype)
                    torch.testing.assert_close(result, target.to(dtype), rtol=0, atol=0)

    def test_cache_limits_hash_and_layout_checks(self):
        options = self.config["qlora"]
        engine = self.trainer()
        stats = engine.offload_stats()
        expected = sum(v["bytes"] for v in options["info"].values() if not v["trainable"])
        self.assertEqual(engine.base_sha256, hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.assertEqual(stats["packed_bytes"], expected)
        self.assertEqual(stats["cpu_bytes"], expected)
        self.assertEqual(stats["gpu_bytes"], 0)
        self.assertEqual(stats["host_to_device_bytes"], 0)
        self.assertEqual(stats["max_dequant_bytes"], 0)
        with self.assertRaisesRegex(ValueError, "CPU cache"):
            PackedBase(dict(options, cpu_mib=0), torch.device("cpu"))
        name = "output.weight"
        first = options["info"]["token_embd.weight"]["offset"]
        for change, reason in [({"offset": first}, "Overlapping"), ({"type": 41}, "unsupported"),
                               ({"bytes": 1}, "row layout"), ({"offset": 10**8}, "file size")]:
            invalid = {**options["info"], name: {**options["info"][name], **change}}
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, reason):
                PackedBase(dict(options, info=invalid), torch.device("cpu"))

    def test_embedding_gathers_only_requested_rows(self):
        base = self.trainer().base
        name = "token_embd.weight"
        w = base.weights[name]
        ids = torch.tensor([258, 2, 6, 2])
        expected = cpu_dequant(w.cpu, w.kind, w.columns, torch.float32)[ids]
        torch.testing.assert_close(base.embedding(ids, name), expected)
        # Exercise mixed row ordering with two host views. A real GPU placement
        # is measured separately by the CLI benchmark.
        w.gpu_rows = 64
        w.gpu, w.cpu = w.cpu[:64], w.cpu[64:]
        torch.testing.assert_close(base.embedding(ids, name), expected)
        self.assertEqual(base.stats["embedding_rows"], 2 * len(ids))
        self.assertEqual(base.stats["max_dequant_bytes"], len(ids) * w.columns * 4)

    def test_chunked_projection_adjoint(self):
        base = self.trainer().base
        name = "output.weight"
        w = base.weights[name]
        gen = torch.Generator().manual_seed(67)
        x = torch.randn(5, w.columns, generator=gen, requires_grad=True)
        matrix = cpu_dequant(w.cpu, w.kind, w.columns)
        out = base.linear(x, name)
        torch.testing.assert_close(out, (x.bfloat16() @ matrix.T).float(), rtol=0, atol=0)
        incoming = torch.randn(out.shape, generator=gen)
        out.backward(incoming)
        expected = torch.zeros_like(x)
        for start in range(0, w.rows, 32):
            part = slice(start, start + 32)
            expected.add_(incoming[:, part].bfloat16() @ matrix[part])
        torch.testing.assert_close(x.grad, expected, rtol=0, atol=0)
        self.assertEqual(base.stats["backward_projections"], 1)
        self.assertLessEqual(base.stats["max_dequant_bytes"], base.chunk_bytes)

    def test_all_layers_masked_loss_dpo_and_resume(self):
        engine = self.trainer()
        zeros = {k: np.zeros_like(v) for k, v in self.adapters.items()}
        engine.optimizer(zeros, zeros, 0, .001)
        x = np.array([1, 3, 3, 14, 6, 8])
        y = np.array([3, 3, 14, 6, 8, 22])
        mask = np.array([0, 0, 1, 1, 1, 1])
        chosen, rejected = (x, y, mask), (x, y + 1, mask)
        baseline = engine.reference(chosen, rejected)
        sft = [(chosen, None, 0)]
        altered = [((x, np.where(mask, y, 250), mask), None, 0)]
        self.assertEqual(engine.batch(sft, .1, False), engine.batch(altered, .1, False))
        engine.batch(sft, .1, True)
        for _, b in self.config["lora"].values():
            self.assertGreater(engine.params[b].grad.abs().sum().item(), 0, b)
        self.assertEqual(engine.reference(chosen, rejected), baseline)
        engine.batch([(chosen, rejected, baseline)], .1, True)
        self.assertEqual(engine.offload_stats()["adapter_grad_tensors"], len(self.adapters))
        for name, param in engine.params.items():
            self.assertTrue(torch.isfinite(param.grad).all(), name)
            self.assertGreater(param.grad.abs().sum().item(), 0, name)
        weights, m, v = engine.state()
        self.assertEqual(weights.keys(), self.adapters.keys())
        restored = self.trainer()
        restored.load(weights)
        restored.optimizer(m, v, 2, .001)
        cpt = [((x, y, np.ones_like(mask)), None, 0)]
        self.assertEqual(engine.batch(cpt, .1, True), restored.batch(cpt, .1, True))
        for actual, expected in zip(engine.state(), restored.state()):
            for key in actual:
                np.testing.assert_array_equal(actual[key], expected[key])

    def test_gemma_checkpoint_gradient_parity(self):
        x = np.array([1, 3, 3, 14, 6, 8])
        y = np.array([3, 3, 14, 6, 8, 22])
        mask = np.array([0, 0, 1, 1, 1, 1])
        chosen, rejected = (x, y, mask), (x, y + 1, mask)
        for ple in (0, 32):
            with self.subTest(ple=ple):
                config, adapters = fixture(self.path.with_name("gemma.gguf"), ple)
                # Exercise nonzero A and B gradients on the first pass.
                rng = np.random.default_rng(234)
                for _, b in config["lora"].values():
                    adapters[b][:] = rng.normal(0, .02, adapters[b].shape)
                plain = Trainer(config, adapters, 1)
                opts = dict(config["qlora"], checkpoint_blocks=True)
                replay = Trainer(dict(config, qlora=opts), adapters, 1)
                self.assertFalse(plain.offload_stats()["checkpoint_blocks"])
                self.assertTrue(replay.offload_stats()["checkpoint_blocks"])
                self.assertEqual(replay.last_kv_reader, {0: 3})
                baseline = plain.reference(chosen, rejected)
                self.assertEqual(replay.reference(chosen, rejected), baseline)
                self.assertEqual(plain.base.stats["forward_projections"], replay.base.stats["forward_projections"])
                expected_loss, expected = plain.step(x, y, True)
                loss, actual = replay.step(x, y, True)
                self.assertEqual(loss, expected_loss)
                self.assertGreater(replay.base.stats["forward_projections"], plain.base.stats["forward_projections"])
                for key in adapters:
                    self.assertTrue(np.any(expected[key]), key)
                    np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)

                # Chosen and rejected graphs coexist until the DPO backward.
                zeros = {k: np.zeros_like(v) for k, v in adapters.items()}
                pairs = [(chosen, rejected, baseline)]
                for engine in (plain, replay):
                    engine.optimizer(zeros, zeros, 0, .001)
                self.assertEqual(plain.batch(pairs, .1, True), replay.batch(pairs, .1, True))
                for key in adapters:
                    torch.testing.assert_close(plain.params[key].grad, replay.params[key].grad, rtol=0, atol=0)
                    torch.testing.assert_close(plain.params[key], replay.params[key], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
