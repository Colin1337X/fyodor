"""Independently check Gemma 4 31B benchmark artifacts, then emit portable JSON."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import struct

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_adapter(path, rank):
    with path.open("rb") as stream:
        def number(fmt):
            return struct.unpack("<"+fmt, stream.read(struct.calcsize("<"+fmt)))

        def string():
            size, = number("Q")
            require(size < 1024, "Unreasonable adapter string")
            return stream.read(size).decode("utf8")

        magic, version, count, keys = number("4sIQQ")
        require((magic, version, count, keys)==(b"GGUF",3,820,4), "Unexpected Gemma adapter header")
        meta, tensors = {}, {}
        for _ in range(keys):
            key = string()
            kind, = number("I")
            require(kind in (6,8), key)
            meta[key] = string() if kind==8 else number("f")[0]
        require(meta=={"general.type":"adapter","general.architecture":"gemma4",
                       "adapter.type":"lora","adapter.lora.alpha":rank*2}, meta)
        end = 0
        for _ in range(count):
            key = string()
            dims, cols, rows, kind, offset = number("IQQIQ")
            require(key not in tensors and dims==2 and kind==0 and offset==end, key)
            require(key.endswith((".weight.lora_a",".weight.lora_b")), key)
            require((cols if key.endswith("_b") else rows)==rank, key)
            tensors[key] = (rows,cols,offset)
            end = (offset+4*rows*cols+31)//32*32
        start = (stream.tell()+31)//32*32
        require(start+end==path.stat().st_size, "Wrong adapter length")
    return start,tensors


def verify(folder):
    result = json.loads((folder/"result.json").read_bytes())
    stats = result["offload"]
    command = json.loads((folder/"command.json").read_bytes())
    def arg(name):
        return command[command.index("--"+name)+1]

    rank = int(arg("rank"))
    path = folder/"adapter.gguf"
    adapter = path.read_bytes()
    require(hashlib.sha256(adapter).hexdigest()==result["adapter_sha256"], "Adapter hash mismatch")
    start,tensors = read_adapter(path,rank)
    with (folder/"steps.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows)==result["step_count"] and all(r["backend"]=="pytorch" and r["compute"]=="cuda"
            and math.isfinite(float(r["loss"])) and 0<float(r["gradient_norm"])<math.inf for r in rows), "Invalid steps")
    measured = rows[result["warmup"]:]
    rate = sum(int(r["tokens"]) for r in measured)*1000/sum(float(r["step_ms"]) for r in measured)
    require(math.isclose(rate,result["training_tokens_per_second"]), "Wrong training throughput")
    require(stats["gpu_bytes"]+stats["cpu_bytes"]==stats["packed_bytes"]
            and min(stats["gpu_bytes"],stats["cpu_bytes"],stats["host_to_device_bytes"])>0
            and stats["adapter_grad_tensors"]==len(tensors), "Unexpected offload or gradient count")
    trained = set()
    # Read sequentially on disk. The checkpoint groups A/B, m and v separately.
    with np.load(io.BytesIO((folder/"checkpoint.npz").read_bytes()),allow_pickle=False) as ckpt:
        meta = json.loads(ckpt["metadata"].tobytes())
        identity = meta["identity"]
        require(identity["base"]==stats["base_sha256"] and identity["mode"]==arg("mode")
                and meta["step"]==int(rows[-1]["step"]), "Wrong training state")
        require(set(ckpt.files)=={"metadata"}|{p+k for k in tensors for p in ("w.","m.","v.")},
                "Unexpected checkpoint members")
        for key,(height,width,offset) in tensors.items():
            w = ckpt["w."+key]
            require(w.shape==(height,width) and w.dtype=="<f4" and np.isfinite(w).all()
                    and adapter[start+offset:start+offset+w.nbytes]==w.tobytes(), "Export mismatch at "+key)
            for prefix in ("m.","v."):
                moment = ckpt[prefix+key]
                require(moment.shape==w.shape and np.isfinite(moment).all() and
                        (prefix!="v." or np.all(moment>=0)), "Invalid optimizer state "+key)
            if key.endswith("_b"):
                require(key[:-1]+"a" in tensors and np.any(w!=0), "Missing or unchanged adapter "+key)
                trained.add(key)
    require(len(trained)==410, "Missing Gemma projections")
    with (folder/"gpu.csv").open(newline="") as f:
        samples = [r for r in list(csv.reader(f))[1:] if len(r)==8 and r[3].strip().isdigit()]
    require(samples,"Missing GPU telemetry")
    result.update(context=int(arg("context")),rank=rank,learning_rate=meta["lr"],step=meta["step"],
                  recompute=stats.get("checkpoint_blocks",False),
                  gpu=samples[0][1].strip(),driver=samples[0][2].strip(),gpu_total_mib=int(samples[0][4]),
                  peak_whole_gpu_mib=max(int(r[3]) for r in samples),verified_nonzero_b=len(trained),
                  verified_gguf_tensors=len(tensors),adapter_bytes=path.stat().st_size,
                  checkpoint_bytes=(folder/"checkpoint.npz").stat().st_size)
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders",nargs="+",type=Path)
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    jobs = [verify(folder) for folder in args.folders]
    require(len({j["offload"]["base_sha256"] for j in jobs})==1,"Different frozen bases")
    original = next((j for j in jobs if j["job"]=="sft"),None)
    for job in jobs:
        if job["job"]=="resume" and original:
            require(job["step"]==original["step"]+1 and
                    abs(job["eval_before"]-original["eval_after"])<1e-5 and
                    job["adapter_sha256"]!=original["adapter_sha256"],"Failed SFT resume")
        if job["job"]=="cpt" and job["recompute"]:
            for reference in jobs:
                if (reference["job"]=="cpt" and not reference["recompute"] and
                        all(job[k]==reference[k] for k in ("rank","context","step","learning_rate")) and
                        job["offload"]["gpu_bytes"]==reference["offload"]["gpu_bytes"]):
                    job["matches_standard_adapter"] = job["adapter_sha256"]==reference["adapter_sha256"]
    output = json.dumps(jobs,indent=2,allow_nan=False)
    if args.out:
        args.out.write_text(output+"\n",encoding="utf8")
    else:
        print(output)
