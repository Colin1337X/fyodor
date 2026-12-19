"""Run isolated QLoRA CLI jobs on one immutable GGUF, with GPU telemetry."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time


# Synthetic text, with distinct held-out questions. No user documents enter the model.
RECORDS = [
    ("Field log. Station Alder. Air temperature minus eight Celsius. Wind east at twelve knots. Summarize in one sentence. ",
     "At Alder the temperature is -8 C and the wind is easterly at 12 knots.",
     "At Alder the temperature is 8 C and the wind is westerly at 2 knots."),
    ("Field log. Station Birch. Air temperature minus three Celsius. Wind west at six knots. Summarize in one sentence. ",
     "At Birch the temperature is -3 C and the wind is westerly at 6 knots.",
     "At Birch the temperature is 3 C and the wind is easterly at 16 knots."),
    ("Field log. Station Cedar. Air temperature minus four Celsius. Wind north at ten knots. Summarize in one sentence. ",
     "At Cedar the temperature is -4 C and the wind is northerly at 10 knots.",
     "At Cedar the temperature is 4 C and the wind is southerly at 1 knot.")
]


def fixture(mode, held_out=False):
    records = RECORDS[2:] if held_out else RECORDS[:2]
    if mode=="cpt":
        return ("".join(p+c+"\n" for p,c,_ in records)*10).encode()
    cols = 3 if mode=="dpo" else 2
    return "".join("\t".join(row[:cols])+"\n" for row in records).encode()


def job(a, name):
    resume = name=="resume"
    mode = "sft" if resume else name
    folder = a.out/name
    folder.mkdir(parents=True)
    train, valid = folder/"train.txt",folder/"eval.txt"
    train.write_bytes(fixture(mode))
    valid.write_bytes(fixture(mode,True))
    steps = 1 if resume else a.steps
    gpu_mib = a.gpu_mib
    if gpu_mib is None and resume:
        previous = json.loads((a.out/"sft"/"command.json").read_bytes())
        gpu_mib = int(previous[previous.index("--qlora-gpu-mib")+1])
    if gpu_mib is None:
        gpu_mib = 7168
    cmd = [str(a.trainer),"--backend","pytorch","--compute","cuda","--qlora",
           "--base",str(a.base),"--mode",mode,"--rank",str(a.rank),"--data",str(train),
           "--output",str(folder/"adapter.gguf"),"--checkpoint",str(folder/"checkpoint.npz"),
           "--metrics",str(folder/"steps.csv"),"--eval-data",str(valid),"--eval-records","1",
           "--eval-every",str(steps),"--steps",str(steps),"--context",str(a.context),
           "--lr",str(a.lr),"--beta","0.1","--seed","42","--threads","2","--accumulate","1",
           "--device-memory-mib",str(a.device_mib),"--memory-mib","4096",
           "--qlora-gpu-mib",str(gpu_mib),"--qlora-cpu-mib",str(a.cpu_mib)]
    if resume:
        cmd.extend(["--resume",str(a.out/"sft"/"checkpoint.npz")])
    if a.recompute:
        cmd.extend(["--qlora-recompute","on"])
    print("Starting",name,flush=True)
    (folder/"command.json").write_text(json.dumps(cmd,indent=2),encoding="utf-8")
    fields = "timestamp,name,driver_version,memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu"
    started = time.perf_counter()
    with (folder/"gpu.csv").open("xb") as gpu,(folder/"run.log").open("xb") as log:
        sampler = subprocess.Popen(["nvidia-smi","--query-gpu="+fields,"--format=csv,nounits","-lms","500"],
                                   stdout=gpu,stderr=subprocess.DEVNULL)
        try:
            result = subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        finally:
            sampler.terminate()
            sampler.wait(timeout=10)
    duration = time.perf_counter()-started
    messages = (folder/"run.log").read_text(encoding="utf-8",errors="replace").splitlines()
    if result.returncode:
        raise RuntimeError("\n".join(messages[-12:]))
    stats = json.loads(next(s.split("=",1)[1] for s in messages if s.startswith("qlora_final=")))
    with (folder/"steps.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if (len(rows)!=steps or not stats["adapter_grad_tensors"] or not stats["backward_projections"]
            or not stats["host_to_device_bytes"] or not stats["gpu_bytes"] or not stats["cpu_bytes"]
            or any(r["compute"]!="cuda" or int(r["device_peak_bytes"])<=0 or
                   not math.isfinite(float(r["loss"])) or not 0<float(r["gradient_norm"])<math.inf for r in rows)):
        raise RuntimeError("Missing CUDA/offload/gradient evidence")
    measured = rows if resume else rows[a.warmup:]
    seconds = sum(float(r["step_ms"]) for r in measured)/1000
    tokens = sum(int(r["tokens"]) for r in measured)
    units = sum(int(r["loss_units"]) for r in measured)
    summary = dict(job=name,wall_seconds=duration,measured_seconds=seconds,tokens=tokens,units=units,
                   training_tokens_per_second=tokens/seconds,units_per_second=units/seconds,
                   step_count=steps,warmup=0 if resume else a.warmup,
                   initial_loss=float(rows[0]["loss"]),last_loss=float(rows[-1]["loss"]),
                   eval_before=float(next(s.split("validation_loss=")[1].split()[0] for s in messages if s.startswith("eval_step="))),
                   eval_after=float(rows[-1]["validation_loss"]),peak_bytes=max(int(r["device_peak_bytes"]) for r in rows),
                   offload=stats,adapter_sha256=hashlib.sha256((folder/"adapter.gguf").read_bytes()).hexdigest())
    if a.sha256 and a.sha256!=stats["base_sha256"]:
        raise ValueError("Base GGUF fingerprint changed")
    if resume:
        original = json.loads((a.out/"sft"/"result.json").read_bytes())
        if (int(rows[0]["step"])!=original["step_count"]+1
                or abs(summary["eval_before"]-original["eval_after"])>1e-4
                or original["adapter_sha256"]==summary["adapter_sha256"]):
            raise ValueError("Resume failed to continue the saved adapter")
    (folder/"result.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(summary),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("trainer","base","out"):
        p.add_argument(arg,type=lambda s:Path(s).resolve())
    p.add_argument("--jobs",nargs="+",choices=["sft","cpt","dpo","resume"],default=["sft","cpt","dpo","resume"])
    p.add_argument("--sha256")
    p.add_argument("--steps",type=int,default=7)
    p.add_argument("--warmup",type=int,default=2)
    p.add_argument("--context",type=int,default=96)
    p.add_argument("--rank",type=int,default=4)
    p.add_argument("--lr",type=float,default=.00003)
    p.add_argument("--gpu-mib",type=int,help="Defaults to 7168, or the SFT cache size when resuming")
    p.add_argument("--recompute",action="store_true")
    p.add_argument("--cpu-mib",type=int,default=12288)
    p.add_argument("--device-mib",type=int,default=12288)
    a = p.parse_args()
    if not 0<=a.warmup<a.steps:
        p.error("Set 0 <= warmup < steps")
    for name in a.jobs:
        job(a,name)


if __name__=="__main__":
    main()
