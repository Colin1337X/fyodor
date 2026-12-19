"""Compare CPU training, validation, and merged Gemma 4 weights across providers.

Run nya-test-architectures first to create tiny-gemma4.gguf.tied. Then run
python -B backend/tests/training_gemma_parity.py PATH/TO/fyodor-train PATH/TO/tiny-gemma4.gguf.tied
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile


# The tiny fixture has a merge for "ab". Include an SFT completion and DPO
# preference that cross that merge boundary, plus unequal sequence lengths.
DATA = {
    "cpt": ("abcabcabcababcacabcabca", "abacbcacbabcaa"),
    "sft": ("a\tba\nab\tca\n", "c\tac\nab\tabc\n"),
    "dpo": ("a\tba\tca\nab\tca\tac\n", "c\tab\tac\na\tcc\tbc\n"),
}
PROVIDERS = ("native", "pytorch", "tensorflow")


def run(trainer, bridge, root, base, provider, mode, rank):
    work = root / f"{mode}-{rank}-{provider}"
    work.mkdir()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", NYA_COMPUTE="cpu",
               TF_CPP_MIN_LOG_LEVEL="3", FYODOR_TRAIN_TMP=str(work))
    data, val = work / "data", work / "val"
    data.write_text(DATA[mode][0], encoding="utf-8")
    val.write_text(DATA[mode][1], encoding="utf-8")
    output, metrics = work / "trained.gguf", work / "steps.csv"

    def execute(*args):
        result = subprocess.run(args, env=env, cwd=work, capture_output=True, timeout=150)
        if result.returncode:
            raise RuntimeError(f"{work.name}: {result.stderr.decode('utf-8','replace')[-1500:]}")

    execute(trainer, "--backend", provider, "--compute", "cpu", "--base", base,
            "--data", data, "--eval-data", val, "--eval-every", "1", "--threads", "1",
            "--mode", mode, "--rank", str(rank), "--steps", "2", "--context", "12",
            "--metrics", metrics, "--output", output)
    with metrics.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 and all(r["compute"] == "cpu" for r in rows), work.name
    # Reload the *merged* export through the native parser and compare the
    # canonical dense tensors. This includes shared KV readers and PLE paths.
    inspect = work / "inspect"
    inspect.mkdir()
    execute(bridge, "prepare", inspect, "--mode", "cpt", "--base", output, "--rank", "0",
            "--data", data, "--output", work / "unused.gguf")
    config = json.loads((inspect / "model.json").read_text(encoding="utf-8"))
    assert config["arch"] == "gemma4" and config["ple"] == 4
    assert config["output"] == config["token_embedding"]
    assert [block["kv_source"] for block in config["blocks"]] == [0, 1, 0, 1]
    weights = (inspect / "params.bin").read_bytes()
    return rows, config, struct.unpack(f"<{len(weights)//4}f", weights)


def compare(actual, reference):
    rows, config, weights = actual
    expected, expected_config, expected_weights = reference
    assert config == expected_config
    assert len(weights) == len(expected_weights) > 0
    assert all(math.isfinite(x) for x in (*weights, *expected_weights))
    deltas = [abs(a-b) for a, b in zip(weights, expected_weights)]
    weight_delta = max(deltas)
    rms_delta = math.sqrt(math.fsum(x*x for x in deltas) / len(deltas))
    # The final scalar precedes RMSNorm, which almost cancels uniform scaling.
    # Its nearly zero derivative is sensitive to float32 reduction order and
    # Adam's epsilon. Track it explicitly, retaining the strict bound on every
    # other value and on the RMS difference across the entire merged model.
    scalar = config["blocks"][-1]["output_scale"]
    scalar_offset = config["weights"][scalar]["offset"] // 4
    other_delta = max(x for i, x in enumerate(deltas) if i != scalar_offset)
    loss_delta = 0.
    for row, ref in zip(rows, expected):
        for key in ("step", "tokens", "loss_units", "eval_tokens", "eval_units"):
            assert row[key] == ref[key], (key, row[key], ref[key])
        for key in ("loss", "validation_loss"):
            diff = abs(float(row[key]) - float(ref[key]))
            assert math.isfinite(diff)
            loss_delta = max(loss_delta, diff)
    return loss_delta, weight_delta, rms_delta, other_delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trainer", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    trainer = args.trainer.resolve()
    bridge = trainer.with_name("fyodor-train-bridge" + trainer.suffix)
    worst = [0.] * 4
    with tempfile.TemporaryDirectory() as td, ThreadPoolExecutor(max_workers=args.jobs) as pool:
        root = Path(td).resolve()
        base = root / "tiny.gguf"
        shutil.copyfile(args.fixture, base)
        for mode in DATA:
            for rank in (0, 2):
                jobs = {p: pool.submit(run, trainer, bridge, root, base, p, mode, rank)
                        for p in PROVIDERS}
                native = jobs["native"].result()
                for p in PROVIDERS[1:]:
                    diffs = compare(jobs[p].result(), native)
                    worst = list(map(max, worst, diffs))
                    print(f"{mode} rank={rank} {p} max_loss_delta={diffs[0]:.6g} "
                          f"max_merged_weight_delta={diffs[1]:.6g} rms_delta={diffs[2]:.6g} "
                          f"max_except_final_scale={diffs[3]:.6g}", flush=True)
    assert worst[0] < 1e-5 and worst[1] < 5e-4 and worst[2] < 1e-5 and worst[3] < 1e-5, worst


if __name__ == "__main__":
    main()
