"""Paired CPU microbenchmarks using GGML public MUL_MAT. No GPU or model."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
from statistics import median
import subprocess


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(build, stock):
    order = ["stock", "fast", "fast", "stock"]
    inputs = {"stock": stock, "fast": build / "build/bin"}
    binaries, outputs, csvs = {}, set(), {"stock": [], "fast": []}
    for key, folder in inputs.items():
        directory = build / f"{key}-test"
        directory.mkdir(exist_ok=False)
        for path in (build / "probe.exe", folder / "ggml-cpu.dll", stock / "ggml-base.dll"):
            shutil.copyfile(path, directory / path.name)
        binaries[key] = digest(directory / "ggml-cpu.dll")

    for key in order:
        directory = build / f"{key}-test"
        trial = len(csvs[key]) + 1
        data = directory / f"pair{trial}.bin"
        result = subprocess.run([directory / "probe.exe", data, "4", "31"],
                                cwd=directory, capture_output=True, text=True)
        if result.returncode:
            raise ValueError(f"{key} failed ({result.returncode}) {result.stderr}")
        if key == "fast" and "fyodor_cpu_four_calls: 130" not in result.stderr:
            raise ValueError("All 130 custom dispatches are required on a supported CPU")
        (directory / f"pair{trial}.csv").write_text(result.stdout, encoding="utf-8")
        outputs.add(digest(data))
        rows = [r for r in csv.reader(result.stdout.splitlines()) if len(r) > 6]
        if len(rows) != 8 or any(len(r) != 37 for r in rows):
            raise ValueError("Incomplete trials")
        csvs[key].append(rows)
    if len(outputs) != 1:
        raise ValueError("Synthetic outputs changed")
    cases = []
    for s1, s2, f1, f2 in zip(*csvs["stock"], *csvs["fast"]):
        if not (s1[:6] == s2[:6] == f1[:6] == f2[:6]):
            raise ValueError("Mismatched workloads")
        k, m, cols, threads, size = map(int, s1[1:6])
        baseline = [float(x) * 1000 for x in s1[6:] + s2[6:]]
        candidate = [float(x) * 1000 for x in f1[6:] + f2[6:]]
        ratio = median(baseline) / median(candidate)
        cases.append(dict(type=s1[0], k=k, m=m, columns=cols, threads=threads, weight_bytes=size,
                          stock_ms=median(baseline), fast_ms=median(candidate), ratio=ratio,
                          stock_trials_ms=baseline, fast_trials_ms=candidate))
        print(s1[0], k, m, cols, f"{median(baseline):.4f} ms vs {median(candidate):.4f} ms ({ratio:.3f}x)")
    data = dict(synthetic=True, order=order, output_sha256=outputs.pop(), dll_sha256=binaries, rows=cases)
    (build / "paired.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build", required=True, type=Path)
    cli.add_argument("--stock", required=True, type=Path)
    args = cli.parse_args()
    run(args.build.resolve(), args.stock.resolve())
