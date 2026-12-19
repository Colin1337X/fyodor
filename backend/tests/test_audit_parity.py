"""Replay synthetic four-model driver evidence without models or a GPU."""
import datetime
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import audit_parity as audit


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def write_lines(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def session(directory, reference=None, trials=5, contended=(), mismatch=None, variant="stock",
            base_seconds=None, regroup=None):
    """Emit a complete run with a different, deterministic speed for each row."""
    directory.mkdir()
    if reference is not None:
        variant = "zen"
    candidate = variant != "stock"
    names = audit.bench.CASES
    jobs = audit.run.schedule(65536, 512, [3], trials, 1, names)
    dlls = {name: name for name in ("ggml-cuda.dll", "mtmd.dll", "ggml.dll", "ggml-base.dll",
                                    "cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll")}
    dlls.update({"llama.dll": variant, "ggml-cpu.dll": variant})
    day = 12 if trials < 5 else 10
    start = datetime.datetime(2026, 12, day + int(candidate), tzinfo=datetime.timezone.utc)
    data = dict(started=start.isoformat(), names=names, widths=[3], schedule=jobs,
                protocol="four-model-mtp-1", variant=variant,
                settings=dict(kv="f16", capacity=66304, threads=4),
                inputs={name: name for name in names}, files=audit.inputs.FILES,
                hardware=dict(cpu="cpu", os="os", logical_processors=8,
                              dimms=[16, 16], gpu_snapshot="GPU, 1, 16311, 1200"),
                build=dict(engine=variant, revision="rev", compiler="cc", sources={}, dlls=dlls,
                           flags=["-DFY_FORK"] if candidate else []))
    if reference is not None:
        data["reference_sha256"] = audit.bench.digest(reference / "results.json")
    write_json(directory / "manifest.json", data)
    log = ["CPU model buffer size = 13118.05 MiB", "CUDA0 model buffer size = 4688.27 MiB",
           "CUDA0 KV buffer size = 6380.00 MiB", "flash_attn = enabled"]
    if candidate:
        log.append("FY_FORK weights=1")
    def probe(phase):
        return (f"FY_AUX_PROBE phase={phase} image_tokens=70 image_dim=5376 embedding_tokens=19 "
                "embedding_dim=768 image_cos=1 embedding_cos=1 overlap_start=1 overlap_end=1.05 "
                "overlap_ms=50 image_ms=14000 embedding_ms=50")

    log.extend(["FY_TARGET_END", "FY_MTP arch=gemma4-assistant ctx_other=target "
                "shared_kv=1 ctx=66304 ubatch=1 device=CUDA0",
                "FY_AUX_LOAD_BEGIN projector_gpu=0 embedding_gpu=0 threads=1",
                "FY_AUX_LOAD_END", probe("before"),
                "FY_READY"])
    attempts, samples = [], []
    for i, job in enumerate(jobs):
        log.append(f"FY_ROUND index={i} initial_depth=0 n=65536 outputs=512 draft=3")
        log.extend(f"FY_PREFILL position={p}" for p in range(4096, 65537, 4096))
        log.extend(["FY_DECODE depth=65536 prefill=250.000", probe("during")])
        ids = [names.index(job["name"])] * 513
        if job["name"] == mismatch:
            ids[217] = 99
        seconds = (base_seconds or {}).get(job["name"], 64 if candidate else 128) + i
        raw = dict(engine="fyodor" if candidate else "stock", depth=65536, final_depth=66048,
                   kv="f16", allocated_context=66304, committed=512, ids=ids, draft=3,
                   cycles=128, proposed=384, accepted=384, rollbacks=0, groups=[4]*128,
                   four_calls=128*181 if candidate else 0, seconds=seconds,
                   gaps_ms=[seconds*1000/128, 0, 0, 0]*128, verify_s=seconds-9, draft_s=8,
                   aux_ms=15000, overlap_ms=50, prefill_ms=250000, handoff_ms=1, ttft_ms=250001,
                   vram_free=10**9, ram_free=2*10**9)
        if job["name"] == regroup:
            raw.update(groups=[4]*127+[3, 1], cycles=129, accepted=383, rollbacks=1)
            raw["gaps_ms"][-4:] = [seconds*1000/256, 0, 0, seconds*1000/256]
        write_json(directory / f"raw-{i:02d}.json", raw)
        audit.run.verify(raw, job, variant)
        begin = start + datetime.timedelta(minutes=8*i)
        finish = begin + datetime.timedelta(seconds=251+seconds)
        row = dict(job, **raw, valid=True, started=begin.isoformat(), finished=finish.isoformat())
        if reference is not None:
            row["matched"] = job["name"] != mismatch
        attempts.append(row)
        # One transient dip during prefill must exclude the entire attempt.
        for offset, free in [(50, 899 if i in contended else 900), (260, 1200)]:
            samples.append(dict(utc=(begin+datetime.timedelta(seconds=offset)).isoformat(),
                                gpus=[dict(free_mib=free)]))
    log.append(probe("after"))
    (directory / "run.log").write_text("\n".join(log), encoding="utf-8")
    write_lines(directory / "attempts.jsonl", attempts)
    write_lines(directory / "monitor.jsonl", samples)
    monitor = dict(exited=True, exit_code=0, samples=len(samples),
                   gpus={"gpu": {"free_mib": {"min": 899 if contended else 900}}},
                   memory={"peak_working_set_bytes": {"max": 100}, "ram_available_bytes": {"min": 50}})
    data.update(attempts=attempts, errors=[], aux_after=True, monitor=monitor)
    data["summary"] = audit.run.summarise(data)
    write_json(directory / "results.json", data)


class AuditParity(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.stock, self.candidate = root / "stock", root / "zen"
        self.extra, self.extra_candidate = root / "extra", root / "extra-zen"
        self.rule = root / "rule.json"
        self.plan = dict(floor_mib=900, additional_stock_rounds=2, repeat_warmups=1,
                         known_affected_stock_indices=[5, 6, 7, 8, 9],
                         declared="2026-12-11T21:00:00+00:00")
        write_json(self.rule, self.plan)

    def test_stock_replay_uses_first_five_clean_attempts_including_exact_floor(self):
        session(self.stock, contended=[0, 5, 6, 7, 8, 9])
        session(self.candidate, self.stock, contended=[1])
        session(self.extra, trials=2)
        report, retrieval = audit.compare(self.stock, self.candidate, self.extra, self.rule)
        self.assertEqual(report["selection"]["excluded"], [5, 6, 7, 8, 9])
        prose, code, lookup = report["results"]
        self.assertEqual(prose["stock_indices"], [3, 12, 15, 21, 24])
        self.assertEqual(code["stock_indices"], [4, 10, 13, 16, 22])
        self.assertEqual(code["unused_stock_indices"], [25])
        self.assertEqual(lookup["stock_indices"], [11, 14, 17, 23, 26])
        self.assertEqual(prose["original_stock_median"], 512/137)
        self.assertEqual(prose["stock"]["median"], 512/134)
        self.assertEqual((report["matched"], len(retrieval)), (15, 5))
        self.assertTrue(report["output_parity"])
        self.assertTrue(report["baseline_parity"])
        self.assertEqual(report["candidate_gate"], "FAIL")

    def test_candidate_replay_replaces_three_contended_rows_only(self):
        session(self.stock, contended=[5, 6, 7, 8, 9])
        session(self.candidate, self.stock, contended=[9, 10, 11])
        session(self.extra, trials=2)
        session(self.extra_candidate, trials=1, variant="zen")
        with self.assertRaises(ValueError):
            audit.compare(self.stock, self.candidate, self.extra, self.rule)
        report, _ = audit.compare(self.stock, self.candidate, self.extra, self.rule, self.extra_candidate)
        self.assertEqual(report["selection"]["excluded_candidate"], [9, 10, 11])
        for i, row in enumerate(report["results"]):
            self.assertEqual(row["candidate_indices"], [3+i, 6+i, 12+i, 15+i, 21+i])
            self.assertEqual(row["unused_candidate_indices"], [])
            self.assertEqual(row["original_candidate_median"], 512/(73+i))
            self.assertEqual(row["candidate"]["median"], 512/(70+i))
            self.assertEqual(row["speedup"], row["candidate"]["median"]/row["stock"]["median"])
        self.assertEqual(report["matched"], 15)
        self.assertTrue(report["baseline_parity"])

    def test_supplement_must_reproduce_the_original_candidate(self):
        session(self.stock, contended=[5, 6, 7, 8, 9])
        session(self.candidate, self.stock, contended=[9, 10, 11])
        session(self.extra, trials=2)
        session(self.extra_candidate, trials=1, variant="zen", mismatch="code")
        with self.assertRaisesRegex(ValueError, "Session replay differs"):
            audit.compare(self.stock, self.candidate, self.extra, self.rule, self.extra_candidate)

    def test_replay_requires_enough_clean_rows_and_an_advance_rule(self):
        session(self.stock, contended=[3, 6, 9])
        session(self.candidate, self.stock)
        session(self.extra, trials=2)
        with self.assertRaisesRegex(ValueError, "Insufficient uncontended"):
            audit.compare(self.stock, self.candidate, self.extra, self.rule)
        write_json(self.rule, dict(self.plan, declared="2026-12-13T00:00:00+00:00"))
        with self.assertRaisesRegex(ValueError, "Late selection"):
            audit.compare(self.stock, self.candidate, self.extra, self.rule)

    def test_different_token_invalidates_speedup_for_affected_workload(self):
        session(self.stock)
        session(self.candidate, self.stock, mismatch="code")
        report, _ = audit.compare(self.stock, self.candidate)
        prose, code, lookup = report["results"]
        self.assertEqual(report["matched"], 10)
        self.assertFalse(report["output_parity"])
        self.assertFalse(report["baseline_parity"])
        self.assertEqual(code["first_different_index"], 217)
        self.assertIsNone(code["speedup"])
        self.assertGreater(prose["speedup"], 1)
        self.assertGreater(lookup["speedup"], 1)

    def test_equal_tokens_with_different_commit_groups_do_not_pass_output_parity(self):
        session(self.stock)
        session(self.candidate, self.stock, regroup="prose")
        report, _ = audit.compare(self.stock, self.candidate)
        prose = report["results"][0]
        self.assertEqual(report["matched"], 15)
        self.assertEqual(prose["identical_commit_groups"], 0)
        self.assertIsNone(prose["speedup"])
        self.assertFalse(report["output_parity"])
        self.assertFalse(report["baseline_parity"])

    def test_baseline_parity_requires_every_median_to_at_least_tie_stock(self):
        session(self.stock)
        session(self.candidate, self.stock, base_seconds={"prose": 128, "code": 129})
        report, _ = audit.compare(self.stock, self.candidate)
        prose, code, lookup = report["results"]
        self.assertTrue(report["output_parity"])
        self.assertEqual(prose["speedup"], 1)
        self.assertTrue(prose["baseline_parity"])
        self.assertLess(code["speedup"], 1)
        self.assertFalse(code["baseline_parity"])
        self.assertTrue(lookup["baseline_parity"])
        self.assertFalse(report["baseline_parity"])

    def test_matching_claim_rechecked_against_raw_tokens(self):
        session(self.stock)
        session(self.candidate, self.stock, mismatch="retrieval")
        path = self.candidate / "results.json"
        data = json.loads(path.read_bytes())
        for row in data["attempts"]:
            row["matched"] = True
        data["summary"] = audit.run.summarise(data)
        write_lines(self.candidate / "attempts.jsonl", data["attempts"])
        write_json(path, data)
        with self.assertRaisesRegex(ValueError, "Misreported parity"):
            audit.compare(self.stock, self.candidate)

    def test_changed_runtime_or_precision_cannot_pass_as_a_paired_run(self):
        session(self.stock)
        session(self.candidate, self.stock)
        paths = [self.candidate / name for name in ("manifest.json", "results.json")]
        originals = {path: path.read_bytes() for path in paths}
        for key, value in [("ggml-cuda.dll", "other"), ("ggml-cpu.dll", "stock"),
                           ("llama.dll", None), ("unexpected.dll", "extra"), ("kv", "q8_0")]:
            with self.subTest(field=key):
                for path, original in originals.items():
                    data = json.loads(original)
                    fields = data["settings"] if key == "kv" else data["build"]["dlls"]
                    if value is None:
                        del fields[key]
                    else:
                        fields[key] = value
                    write_json(path, data)
                with self.assertRaisesRegex(ValueError, "runtime|settings|DLL"):
                    audit.compare(self.stock, self.candidate)

    def test_read_checks_driver_clock_even_when_saved_attempts_agree(self):
        session(self.stock)
        path = self.stock / "raw-05.json"
        raw = json.loads(path.read_bytes())
        gaps = raw["gaps_ms"].copy()
        gaps[0] += 1
        for key, value in [("gaps_ms", gaps), ("verify_s", raw["seconds"]),
                           ("ttft_ms", raw["prefill_ms"]-1), ("draft_s", float("inf"))]:
            with self.subTest(field=key):
                write_json(path, dict(raw, **{key: value}))
                with self.assertRaisesRegex(ValueError, "wall-clock"):
                    audit.read(self.stock)

    def test_failed_candidate_is_not_comparable(self):
        session(self.stock)
        session(self.candidate, self.stock)
        path = self.candidate / "results.json"
        data = json.loads(path.read_bytes())
        data["monitor"]["exit_code"] = 1
        write_json(path, data)
        with self.assertRaisesRegex(ValueError, "Incomplete process"):
            audit.compare(self.stock, self.candidate)

    def test_auxiliary_calls_are_validated_at_every_step(self):
        session(self.stock)
        log=self.stock / "run.log"
        original=log.read_text(encoding="utf-8")
        for field,bad in [("image_cos=1","image_cos=0.8"), ("embedding_tokens=19","embedding_tokens=0"),
                          ("overlap_end=1.05","overlap_end=1"), ("embedding_ms=50","embedding_ms=1")]:
            log.write_text(original.replace(field,bad,1),encoding="utf-8")
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,"[Aa]uxiliary"):
                audit.read(self.stock)

    def test_partial_kernel_dispatch_cannot_qualify(self):
        session(self.stock)
        session(self.candidate,self.stock)
        path=self.candidate / "raw-03.json"
        raw=json.loads(path.read_bytes())
        raw["four_calls"]-=1
        write_json(path,raw)
        with self.assertRaisesRegex(ValueError,"four-column"):
            audit.read(self.candidate)

    def test_import_reports_rate_failure_separately_from_parity(self):
        session(self.stock)
        session(self.candidate, self.stock)
        report, _ = audit.compare(self.stock, self.candidate)
        report["files"] = {"target": {"name": "model.gguf"}}
        desktop = audit.desktop_report(report)
        self.assertTrue(desktop["baseline_parity"])
        self.assertEqual(len(desktop["summary"]), 6)
        for row in desktop["summary"]:
            self.assertEqual(desktop["configs"][row["config"]]["kv"], "f16")
            self.assertEqual((row["size"], row["trials"], row["status"]), (65536, 5, "FAIL"))


if __name__ == "__main__":
    unittest.main()
