"""Measure complete, synchronized Fyodor CUDA training updates on a common GGUF.

Run native first. Reuse the same directory to add providers. Existing completed
trials are read back and validated. Incomplete trials require a fresh directory.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import time

PROVIDERS = ("native","pytorch","tensorflow")
CASES = [("pretrain",0)] + [(mode, rank) for mode in ("cpt","sft","dpo") for rank in (0,4)]
SHAPE = ["--dimension","128","--ff","256","--layers","2","--heads","4","--kv-heads","2",
         "--context","128","--threads","2","--seed","37","--memory-mib","512",
         "--device-memory-mib","1024","--lr","0.0005","--beta","0.1","--accumulate","1"]


def put(path, value):
    if path.exists():
        if path.read_bytes()!=value:
            raise ValueError(f"Changed benchmark input {path}")
    else:
        with path.open("xb") as stream:
            stream.write(value)


def inputs(root):
    for split, suffix in (("train","at dawn"),("eval","at dusk")):
        prompts = [("What happens "+suffix+"? ", "The little boat reaches the shore.", "The entire ocean evaporates."),
                   ("Write the next line "+suffix+". ", "A path of light shimmers across the lake.", "The lake flies away."),
                   ("How do we return "+suffix+"? ", "Follow the lanterns along the pier.", "Wait until yesterday."),
                   ("Describe the air "+suffix+". ", "The air smells of salt and pine.", "The air is made of stones.")]
        for mode in ("cpt","sft","dpo"):
            if mode=="cpt":
                data = (" ".join(x+y for x,y,_ in prompts)+" ").encode()
                content = (data*8)[:128*(6 if split=="train" else 2)]
            else:
                content = "".join("\t".join(row[:2 if mode=="sft" else 3])+"\n" for row in prompts).encode()
            put(root/f"{mode}-{split}.txt", content)


def trial(a, mode, rank, backend):
    root = a.out
    case = mode+"-"+str(rank)
    folder = root/(backend+"-"+case)
    folder.mkdir(exist_ok=True)
    model, log, metrics = [folder/f for f in ("model.gguf","stdout.log","steps.csv")]
    data = "cpt" if mode=="pretrain" else mode
    steps = a.warmup+a.measure
    cmd = [a.trainer,"--backend",backend,"--compute","cuda","--mode",mode,"--rank",str(rank),
           "--steps",str(steps),"--eval-every",str(steps),"--eval-records","2",
           "--data",root/(data+"-train.txt"),"--eval-data",root/(data+"-eval.txt"),
           "--output",model,"--metrics",metrics,"--checkpoint",folder/("adam.ckpt" if backend=="native" else "adam.npz"),
           *SHAPE]
    if mode!="pretrain":
        cmd += ["--base",root/"native-pretrain-0"/"model.gguf"]
    meta = folder/"run.json"
    if not meta.exists():
        print(f"Training {backend} {case}",flush=True)
        start = time.perf_counter()
        with log.open("xb") as stream:
            subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,check=True)
        put(meta,json.dumps(dict(seconds=time.perf_counter()-start,command=list(map(str,cmd))),indent=2).encode())
    run = json.loads(meta.read_text())
    if run["command"]!=list(map(str,cmd)):
        raise ValueError("Settings changed, use a fresh directory")
    with metrics.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows)!=steps or model.read_bytes()[:4]!=b"GGUF":
        raise ValueError(f"Missing updates or export in {folder}")
    for i,r in enumerate(rows,1):
        if (r["compute"]!="cuda" or int(r["step"])!=i or int(r["device_peak_bytes"])<=0
                or not all(math.isfinite(float(r[k])) for k in ("step_ms","loss","gradient_norm"))
                or float(r["step_ms"])<=0 or int(r["loss_units"])<=0):
            raise ValueError(f"Invalid GPU training evidence {folder} step {i}")
    if not math.isfinite(float(rows[-1]["validation_loss"])) or not any(float(r["gradient_norm"])>0 for r in rows):
        raise ValueError(f"No measured learning or validation in {folder}")
    kept = rows[a.warmup:]
    ms = [float(r["step_ms"]) for r in kept]
    tokens = sum(int(r["tokens"]) for r in kept)
    return dict(backend=backend,case=case,measured_tokens=tokens,
                tokens_per_second=round(1000*tokens/sum(ms),2),median_ms=round(statistics.median(ms),4),
                initial_loss=float(rows[0]["loss"]),final_loss=float(rows[-1]["loss"]),
                validation=float(rows[-1]["validation_loss"]),first_gradient_norm=float(rows[0]["gradient_norm"]),
                peak_bytes=max(int(r["device_peak_bytes"]) for r in rows),wall_seconds=round(run["seconds"],2),
                export_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                device_line=next((line for line in log.read_text(errors="replace").splitlines()
                                  if line.startswith("backend=")),None))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trainer",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--providers",nargs="+",choices=PROVIDERS,default=PROVIDERS)
    p.add_argument("--warmup",type=int,default=5)
    p.add_argument("--measure",type=int,default=20)
    a = p.parse_args()
    if a.warmup<0 or a.measure<1:
        p.error("Require a positive measurement count and nonnegative warmup")
    a.trainer,a.out = a.trainer.resolve(),a.out.resolve()
    a.out.mkdir(exist_ok=True,parents=True)
    inputs(a.out)
    gpu = subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,memory.total","--format=csv,noheader"],text=True).strip()
    settings = dict(gpu=gpu,shape=SHAPE,warmup=a.warmup,measure=a.measure)
    put(a.out/"settings.json",json.dumps(settings,indent=2).encode())
    for provider in a.providers:
        results = []
        for mode, rank in CASES:
            row = trial(a,mode,rank,provider)
            results.append(row)
            print(f"{row['case']} {row['tokens_per_second']} tokens/s, loss {row['initial_loss']} to {row['final_loss']}",flush=True)
        put(a.out/(provider+".json"),json.dumps(results,indent=2).encode())


if __name__=="__main__":
    main()
