"""Exercise a real installation with tiny CPU training jobs and temporary files.

    python -B backend/tests/training_workflow.py PATH/TO/fyodor-train.exe
    python -B backend/tests/training_workflow.py PATH/TO/fyodor-train --providers native

The test driver uses only the standard library. The trainer selects its own
framework environment. Every requested backend must be installed. --quick
checks discovery, training, GGUF reload and output protection in one pass.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import time
import zipfile


PROVIDERS = ("native", "pytorch", "tensorflow")
SHAPE = ["--context", "16", "--dimension", "32", "--ff", "64", "--layers", "1",
         "--heads", "4", "--kv-heads", "2", "--seed", "37"]
# A full window and a shorter second window per update. The training loss
# must weight all 28 labels, including the three bytes of the Unicode character.
TRAIN = ("abc" * 8 + "雪a").encode()
VALID = ("abc" * 6 + "雪").encode()


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def checkpoint_state(path):
    if path.suffix == ".npz":
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            check("metadata.npy" in names and all(any(n.startswith(p) for n in names)
                  for p in ("w.", "m.", "v.")), f"Missing AdamW state in {path.name}")
            # Ignore ZIP timestamps and member order.
            return {n: archive.read(n) for n in names}
    data = path.read_bytes()
    check(data.startswith(b"NYARUN\x01\x00"), f"Invalid native checkpoint {path.name}")
    return data


def controlled(command, metrics, control, timeout):
    """Keep stdin open after S, so an ignored stop byte cannot pass via EOF."""
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=out, stderr=err) as child:
            deadline = time.monotonic() + timeout
            try:
                if control == "S":
                    while child.poll() is None and time.monotonic() < deadline:
                        if metrics.exists() and metrics.read_bytes().count(b"\n") >= 2:
                            child.stdin.write(b"S")
                            child.stdin.flush()
                            break
                        time.sleep(.01)
                else:
                    child.stdin.close()
                child.wait(timeout=max(1, deadline - time.monotonic()))
            finally:
                if not child.stdin.closed:
                    child.stdin.close()
                if child.poll() is None:
                    child.kill()
                    child.wait()
        out.seek(0)
        err.seek(0)
        return subprocess.CompletedProcess(command, child.returncode, out.read(), err.read())


def exercise(args, root):
    trainer = args.trainer.resolve()
    cli = [trainer.with_name("fyodor" + trainer.suffix), "train"]
    corpus, validation = root/"train 雪.txt", root/"validation.txt"
    corpus.write_bytes(TRAIN)
    validation.write_bytes(VALID)
    evidence = []

    def invoke(command, *, failure=False, control=None, metrics=None):
        if control:
            result = controlled([*command, "--control-stdin", "1"], metrics, control, args.timeout)
        else:
            result = subprocess.run(command, capture_output=True, timeout=args.timeout)
        message = (result.stdout + result.stderr).decode("utf-8", "replace")
        check(result.returncode in ((1, 2) if failure else (0,)),
              f"{command} exited {result.returncode}\n{message[-3000:]}")
        return result.stdout.decode("utf-8", "replace")

    discovered = json.loads(invoke([trainer, "--backends"]))
    check(discovered == json.loads(invoke([*cli, "--backends"])), "CLI and trainer disagree on providers")
    for provider in args.providers:
        check(discovered.get(provider) is True, f"Requested backend unavailable: {provider}")
    invoke([trainer, "--backend", "unknown", "--help"], failure=True)
    invoke([trainer, "--backend", "native", "--backend", "native", "--help"], failure=True)

    def run(provider, name, steps, *, resume=None, before=0, control=None, base=None, via_cli=False):
        key = provider + "-" + name
        model, metrics, checkpoint = (root/(key+extension) for extension in
                                     (".gguf", ".csv", ".ckpt" if provider == "native" else ".npz"))
        command = [*(cli if via_cli else [trainer]), "--backend", provider, "--compute", "cpu",
                   "--threads", "1", "--rank", "0", "--data", corpus, "--accumulate", "2",
                   "--steps", str(steps), "--metrics", metrics, "--output", model,
                   "--checkpoint", checkpoint, "--lr", "0.003", *SHAPE]
        if resume:
            command.extend(["--resume", resume])
        if base:
            command.extend(["--mode", "cpt", "--base", base])
        else:
            command.extend(["--mode", "pretrain"])
        if not control:
            command.extend(["--eval-data", validation, "--eval-every", "1", "--eval-records", "2"])
        output = invoke(command, control=control, metrics=metrics)
        if provider != "native":
            check(f"backend={provider}" in output, f"{key} did not identify its framework")
        with metrics.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if control:
            check(f"stopping step={len(rows)} saving_outputs=1" in output, f"{key} missed stop")
            check(0 < len(rows) < steps if control == "S" else len(rows) == 0, f"{key} late stop")
        else:
            check(len(rows) == steps, f"{key} recorded {len(rows)} steps")
        for index, row in enumerate(rows, before+1):
            check(row.get("backend", "native") == provider, f"{key} incorrect provider in CSV")
            check(int(row["step"]) == index and row["compute"] == "cpu" and int(row["microbatches"]) == 2,
                  f"{key} unexpected step or accumulation at step {index}")
            check(int(row["tokens"]) == int(row["loss_units"]) == len(TRAIN),
                  f"{key} incorrect training window lengths")
            check(math.isclose(float(row["learning_rate"]), .003, rel_tol=1e-6), f"{key} incorrect rate")
            fields = ["loss", "step_ms", "tokens_per_second"]
            if provider != "native":
                fields.append("gradient_norm")
            if not control:
                check(int(row["eval_tokens"]) == int(row["eval_units"]) == len(VALID),
                      f"{key} incorrect validation window lengths")
                fields.append("validation_loss")
            for field in fields:
                value = float(row[field])
                check(math.isfinite(value) and value > 0, f"{key} invalid {field}")
        data = model.read_bytes()
        check(struct.unpack_from("<4sIQ", data) == (b"GGUF", 3, 12), f"{key} invalid GGUF")
        checkpoint_state(checkpoint)
        losses = [float(r["loss"]) for r in rows]
        evidence.append(dict(name=key, cli=via_cli, steps=len(rows), losses=losses,
                             validation=[float(r["validation_loss"]) for r in rows if r["validation_loss"]],
                             model_sha256=hashlib.sha256(data).hexdigest()))
        return model, checkpoint, losses, output

    references, splits = {}, {}
    for p in args.providers:
        print(f"Checking {p} training and native reload", flush=True)
        full, state, losses, _ = run(p, "full", 4, via_cli=True)
        references[p] = losses
        last_eval = evidence[-1]["validation"][-1]
        check(losses[-1] < losses[0], f"{p} failed to learn the repeated tiny corpus")
        updated, _, _, log = run("native", "reload-"+p, 1, base=full)
        match = re.search(r"eval_step=0 validation_loss=([0-9.eE+-]+)", log)
        check(match and math.isclose(float(match[1]), last_eval, abs_tol=5e-5),
              f"{p} validation loss changed after GGUF import: {last_eval} vs {log[:300]}")
        evidence[-1]["import_validation"] = float(match[1])
        check(full.read_bytes() != updated.read_bytes(), f"{p} continued pretraining did not update the model")
        protected = full.read_bytes()
        invoke([trainer, "--backend", p, "--data", corpus, "--steps", "1", "--threads", "1",
                "--output", full, *SHAPE], failure=True)
        check(full.read_bytes() == protected, f"{p} overwrote an existing model")
        if args.quick:
            continue
        _, split, first, _ = run(p, "first", 2)
        splits[p] = split
        resumed, continued, last, _ = run(p, "resume", 2, resume=split, before=2)
        check(first+last == losses and resumed.read_bytes() == protected and
              checkpoint_state(continued) == checkpoint_state(state), f"{p} resume changed the trajectory")
        run(p, "signal", 5000, control="S", via_cli=True)
        run(p, "eof", 5000, control="EOF")
        if p != "native":
            for extra in (["--compute", "invalid"], ["--mode", "sft"], ["--rank", "4"]):
                rejected = root/"rejected.gguf"
                invoke([trainer, "--backend", p, "--data", corpus, "--steps", "1",
                        "--output", rejected, *SHAPE, *extra], failure=True)
                check(not rejected.exists(), f"{p} silently accepted {extra}")

    if {"pytorch", "tensorflow"} <= splits.keys():
        for source, target in [("pytorch", "tensorflow"), ("tensorflow", "pytorch")]:
            _, _, losses, _ = run(target, "from-"+source, 2, resume=splits[source], before=2, via_cli=True)
            check(all(math.isclose(a, b, abs_tol=1e-4) for a,b in zip(losses, references[source][2:])),
                  f"{source} to {target} resume produced divergent losses")
    return dict(providers=args.providers, quick=args.quick, discovered=discovered, runs=evidence)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trainer", type=Path)
    cli.add_argument("--quick", action="store_true")
    cli.add_argument("--providers", choices=PROVIDERS, nargs="+", default=PROVIDERS)
    cli.add_argument("--timeout", type=int, default=120, help="Maximum seconds per process")
    cli.add_argument("--evidence", type=Path)
    args = cli.parse_args()
    if len(set(args.providers)) != len(args.providers):
        cli.error("Select each provider once")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    with tempfile.TemporaryDirectory(prefix="fyodor training ") as tmp:
        evidence = exercise(args, Path(tmp))
    if args.evidence:
        with args.evidence.open("x", encoding="utf-8") as f:
            json.dump(evidence, f, indent=2)
    print(f"Passed {len(evidence['runs'])} training jobs across {len(args.providers)} providers")


if __name__ == "__main__":
    main()
