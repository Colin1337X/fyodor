"""Shared native palette integration through both executable entry points."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

exe = sys.argv[1]
env = {key: value for key, value in os.environ.items() if key != "FYODOR_THEME"}

def run(args, expected=0, overrides=None):
    result = subprocess.run([exe, *args], env={**env, **(overrides or {})},
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15)
    assert result.returncode == expected, (args, result.returncode, result.stderr)
    return result.stdout

ids = run(["--themes"]).decode().splitlines()
assert ids and len(ids) == len(set(ids))
assert run(["--monitor", "--themes"]).decode().splitlines() == ids
assert run(["--monitor", "--licenses"]) == run(["--licenses"])
for theme in ids:
    output = run(["--monitor", "--theme", theme, "--color", "truecolor", "--snapshot"])
    assert b"FYODOR" in output and b"\x1b" not in output
run(["--monitor", "--theme", "missing", "--snapshot"], 2)
run(["--monitor", "--color", "missing", "--snapshot"], 2)
run(["--monitor", "--theme"], 2)
run(["--monitor", "--snapshot"], 2, {"FYODOR_THEME": "missing"})
assert b"FYODOR" in run(["--monitor", "--snapshot", "--theme", ids[0]],
                         overrides={"FYODOR_THEME": "missing", "NO_COLOR": "1"})
print(f"Shared palettes, licenses, {len(ids)} plain snapshots, invalid options and environment override passed")


def snapshot(*args, expected=0):
    output = run(["--monitor", "--snapshot", *args], expected)
    assert b"\x1b" not in output
    return output.decode("utf-8")


with tempfile.TemporaryDirectory(prefix="fyodor metrics ") as tmp:
    path = Path(tmp) / "training.csv"

    def metrics(*args):
        return snapshot("--metrics", str(path), *args)

    missing = snapshot("--model", str(path), expected=1)
    assert "Cannot open model file" in missing
    path.write_bytes(b"GGUF")
    assert "malformed or truncated" in snapshot("--model", str(path), expected=1)

    header = "step,loss,tokens_per_second,compute,validation_loss,learning_rate,backend\n"
    path.write_text(header + "1,3,10,cpu,4,0.002,pytorch\n"
                            "2,2,20,cpu,,0.002,pytorch\n"
                            "3,1,30,cpu,,0.002,pytorch\n"
                            "4,0,20,cpu,,0.002,", encoding="utf-8")
    frame = metrics("--chart", "validation")
    for expected in ("TRAINING / PyTorch / cpu", "Step 3", "LAST 3 UPDATES", "Loss down from 3",
                     "Low 1 at step 3", "Mean 20 tokens/s", "Validation loss 4 (step 1)",
                     "Learning rate 0.002", "1 of 3 values", "Validation loss / 4 .. 4",
                     "TOKENS/S"):
        assert expected in frame, (expected, frame)
    dashboard = metrics("--view", "overview")
    for label in ("WORKSPACE", "MODEL INSPECTION", "TRAINING METRICS", "PyTorch", "Step 3", "fyodor train"):
        assert label in dashboard, dashboard

    for width, height in ((48, 16), (60, 19), (80, 30), (100, 28), (240, 80)):
        small = metrics("--size", f"{width}x{height}")
        assert "PyTorch" in small and "Step 3" in small and "Loss 1" in small and "0.002" in small
        assert len(small.splitlines()) == height
        if str(path).isascii():
            assert all(len(row) == width for row in small.splitlines()), small

    # New engine, then a step reset. Neither should retain older validations or rates.
    path.write_text(header + "1,8,500,cpu,5,0.2,pytorch\n"
                            "2,2,12,cpu,,0.002,tensorflow\n", encoding="utf-8")
    frame = metrics("--chart", "validation")
    assert "TensorFlow" in frame and "LAST 1 UPDATE" in frame and "Mean 12 tokens/s" in frame
    assert "(step 1)" not in frame and "Validation loss / no samples available" in frame
    path.write_text(header + "100,9,200,cpu,6,0.01,native\n"
                            "1,2,5,cpu,,0.01,native\n"
                            "2,2,5,cpu,,0.01,\n"
                            "3,1,9,cpu,,0.01,\x1b[2J\n", encoding="utf-8")
    frame = metrics()
    assert "Native Fyodor" in frame and "Step 2" in frame and "Loss flat from 2" in frame
    assert "LAST 2 UPDATES" in frame and "1 rejected" in frame and "(step 100)" not in frame

    # Legacy files omit the optional provider column. Only the last 10 rates contribute.
    path.write_text("step,loss,tokens_per_second\n1,0,999\n"
                    + "".join(f"{i},{i},1\n" for i in range(2, 12)), encoding="utf-8")
    frame = metrics("--chart", "rate")
    assert "Native Fyodor" in frame and "LAST 10 UPDATES" in frame and "Mean 1 tokens/s" in frame
    assert "Loss up from 2" in frame and "Tokens/s / 1 .. 999" in frame

    for option, bad in (("--size", "47x16"), ("--size", "100x81"), ("--size", "80x24junk"),
                        ("--size", "999999999999999x16"), ("--view", "invalid"), ("--chart", "invalid")):
        snapshot(option, bad, expected=2)
    run(["--monitor", "--size", "90x25"], 2)

print("Training providers, CSV restarts, graph gaps, compact layouts and inspection failures passed")
