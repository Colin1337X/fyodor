"""Set FYODOR_SPLIT_TEST_MODEL for the local QAT directory check.

Also set FYODOR_SPLIT_TEST_PLANNER to a built fyodor-plan for plan parity.
Neither check starts inference.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import split_budget as split


def qat_profile():
    # Measured (whole block, three FFN projections) byte counts in the local
    # Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf tensor directory.
    groups = [(269490180, 195084288), (275167236, 195084288), (299294724, 224888832),
              (300457988, 195084288), (304971780, 224888832), (330262532, 224888832)]
    pattern = "444445400403210213201203400403210213201203400403210445444445"
    rows = []
    for i, group in enumerate(pattern):
        weights, ffn = groups[int(group)]
        local = group not in "35"
        rows.append(dict(layer=i, weights=weights, ffn=ffn, sliding=local,
                         kv_stride=16384 if local else 8192))
    totals = dict(file_bytes=18687062176, weights_bytes=18671229168,
                  q4_k_bytes=14213283840, q6_k_bytes=4452618240)
    graph = dict(**totals, shared=1156076544, embedding=1156055040, rope=1024, layers=rows)
    native = dict(**totals, version=1, ok=True, supported=True, fit=False,
                  engine="llama-fyodor", architecture="gemma4", kv_type="f16",
                  context_length=66080, window=1024, local_layers=50, global_layers=10,
                  tensors=833, kv_bytes=6689914880, active_kv_bytes=6252134400,
                  ram=dict(free=16947732480, total=33410097152),
                  vram=dict(free=14229901312, total=17103323136))
    return graph, native


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.graph, self.native = qat_profile()

    def plan(self, **options):
        return split.split_budget(self.graph, self.native, **options)

    @unittest.skipUnless(os.environ.get("FYODOR_SPLIT_TEST_MODEL"), "local QAT model unavailable")
    def test_local_gguf(self):
        self.assertEqual(split.inventory(os.environ["FYODOR_SPLIT_TEST_MODEL"]), self.graph)

    @unittest.skipUnless(os.environ.get("FYODOR_SPLIT_TEST_MODEL") and os.environ.get("FYODOR_SPLIT_TEST_PLANNER"),
                         "local QAT model and planner required")
    def test_companion_placement(self):
        command = [os.environ["FYODOR_SPLIT_TEST_PLANNER"], os.environ["FYODOR_SPLIT_TEST_MODEL"],
                   str(split.CONTEXT)]
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("NYA_", "FYODOR_"))}

        def preview(policy, engine="llama-fyodor", **settings):
            return json.loads(subprocess.check_output(command + [engine], timeout=120,
                              env=dict(env, FYODOR_SPLIT=policy, **settings), stderr=subprocess.PIPE))

        expected = self.plan()["plans"]
        for policy in ("1", "29", "54", "55", "60", "host-ffn"):
            with self.subTest(policy=policy):
                actual = preview(policy)
                self.assertEqual(actual["split"], policy)
                self.assertEqual(actual["compute"], "cuda")
                self.assertEqual(actual["execution"], "cuda-attn-cpu-ffn" if policy == "host-ffn" else "cpu-cuda-layers")
                for field in ("weights_bytes", "kv_bytes", "active_kv_bytes"):
                    self.assertEqual(actual[field], self.native[field])
                for device in ("ram", "vram"):
                    for field in ("weights", "kv", "reserve", "required"):
                        self.assertEqual(actual[device][field], expected[policy][device][field])
                self.assertEqual(actual["fit"], all((actual[d]["free"] or 0) >= actual[d]["required"]
                                                     for d in ("ram", "vram")))
        disabled = preview("0", FYODOR_LLAMA_PAGE_SIZE="32")
        self.assertEqual((disabled["compute"], disabled["page_size"]), ("cpu", 32))
        self.assertNotIn("split", disabled)
        native = preview("host-ffn", "cpu")
        self.assertEqual((native["engine"], native["vram"]["weights"]), ("nya", 0))
        self.assertFalse(preview("29", CUDA_VISIBLE_DEVICES="0")["fit"])
        for value, extra in (("61", {}), ("-1", {}), ("1a", {}), ("host-ffn", {"FYODOR_UBATCH": "1024"}),
                             ("29", {"FYODOR_LLAMA_PAGE_SIZE": "32"})):
            with self.subTest(value=value, extra=extra):
                with self.assertRaises(subprocess.CalledProcessError) as error:
                    preview(value, **extra)
                self.assertIn(b"FYODOR_SPLIT", error.exception.stderr)

    def test_single_gpu_suffix(self):
        result = self.plan()
        self.assertEqual(result["recommended"], "29")
        plans = result["plans"]
        suffix = plans["29"]
        self.assertEqual((suffix["first_gpu_layer"], suffix["n_gpu_layers"]), (31, 30))
        self.assertEqual(suffix["ram"]["weights"], 10180305020 + 1156055040)
        self.assertEqual(suffix["vram"]["weights"], 8490925172)
        self.assertEqual(suffix["vram"]["kv"], (5 * 518 + 24 * 24) * split.MIB)
        self.assertFalse(plans["30"]["fit"])
        self.assertEqual(plans["60"]["n_gpu_layers"], 61)
        for key, row in plans.items():
            with self.subTest(split=key):
                ram, vram = row["ram"], row["vram"]
                rope_copy = 1024 if row["first_gpu_layer"] >= 6 else 0
                self.assertEqual(ram["weights"] + vram["weights"],
                                 18671229168 + 1156055040 + rope_copy)
                self.assertEqual(ram["kv"] + vram["kv"], 6689914880)
                self.assertEqual(row["fit"], ram["margin"] >= 0 and vram["margin"] >= 0)

    def test_host_ffn_and_observed_cpu_buffer(self):
        plan = self.plan()["plans"]["host-ffn"]
        self.assertTrue(plan["fit"])
        self.assertEqual(plan["n_gpu_layers"], -1)
        self.assertEqual(plan["ram"]["kv"], 0)
        self.assertEqual(plan["vram"]["kv"], 6689914880)
        self.assertAlmostEqual(plan["ram"]["weights"] / split.MIB, 14220.55, delta=0.01)
        # GGML adds alignment padding beyond the raw CUDA tensor payload.
        self.assertAlmostEqual(plan["vram"]["weights"] / split.MIB, 4688.27, delta=0.05)
        # b10809 context creation, host-ffn, batch 512. Device-wide counters
        # include other allocations. Leave headroom beyond this observed delta.
        observed_cuda = 15908995072 - 2884747264
        self.assertGreater(plan["vram"]["required"] - observed_cuda, 512 * split.MIB)
        # Companion scratch + metadata estimate and logged CUDA_Host buffers.
        estimated_host = 182278400 + 182557930 + 89 * split.MIB
        self.assertGreater(plan["ram"]["reserve"] - estimated_host, 512 * split.MIB)
        for device in ("ram", "vram"):
            self.native[device]["free"] = plan[device]["required"]
        self.assertEqual(self.plan()["recommended"], "host-ffn")
        for device in ("ram", "vram"):
            self.native[device]["free"] -= 1
            self.assertFalse(self.plan()["fit"])
            self.native[device]["free"] += 1

    def test_ubatch_padding_and_reserves(self):
        for batch, local_rows in ((128, 1280), (256, 1280), (512, 1536), (1024, 2048)):
            with self.subTest(ubatch=batch):
                result = self.plan(ubatch=batch)
                self.assertEqual(result["layers"][0]["cells"], local_rows)
                self.assertEqual(result["layers"][5]["cells"], 66304)
                self.assertEqual(result["kv_bytes"], 50 * local_rows * 16384 + 10 * 66304 * 8192)
                plan = result["plans"]["29"]
                extra = 512 if batch == 1024 else 0
                self.assertEqual(plan["ram"]["reserve"], (1536 + extra) * split.MIB)
                self.assertEqual(plan["vram"]["reserve"], (2048 + extra) * split.MIB)

    def test_caps_cannot_increase_free_memory(self):
        self.assertEqual(self.plan(ram_mib=65536, vram_mib=65536), self.plan())
        self.assertFalse(self.plan(ram_mib=12000)["fit"])
        self.assertIsNone(self.plan(vram_mib=1024)["recommended"])
        for opts in (dict(ram_mib=-1), dict(vram_mib=-1), dict(ubatch=0), dict(ubatch=640)):
            with self.subTest(options=opts), self.assertRaises(ValueError):
                self.plan(**opts)

    def test_fail_closed_on_inconsistent_plan_or_unknown_memory(self):
        for field, value in (("supported", False), ("kv_type", "f32"), ("window", 2048),
                             ("weights_bytes", 1), ("q6_k_bytes", 0), ("kv_bytes", 0),
                             ("ram", {}), ("vram", None), ("vram", dict(free=None, total=1024)),
                             ("ram", dict(free=2048, total=1024))):
            with self.subTest(field=field), self.assertRaises(ValueError):
                split.split_budget(self.graph, {**self.native, field: value})


if __name__ == "__main__":
    unittest.main()
