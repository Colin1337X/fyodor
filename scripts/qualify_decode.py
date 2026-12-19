"""Matched, single-sequence trials. No implicit builds, downloads or prompt logging."""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import struct
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
EXE = ".exe" if os.name == "nt" else ""
REFERENCE = "38bd64c852c4b460434cc7162fa9bdcf242faf86502581a754cb72956bb17f84"
OWNER = "71667f9e601a4b914a98425c59150b731f6e15d260d661dbd1f1ee07469fc7db"
CASES = ("prose", "code", "retrieval")
FIXTURES = {
    "prose": "Explain the phases of the moon in detail.\n\nAnswer: The Moon appears to change shape because",
    "code": "Write a Python function to reverse a sentence word by word.\n\ndef reverse_words(sentence):\n    ",
    "retrieval": "The blue key is in the kitchen. The yellow key is in the garden. Where is the blue key?\nAnswer: The blue key is",
}
META = "name,driver_version,memory.total,memory.free,display_active,pcie.link.gen.current,pcie.link.width.current,clocks.sm,clocks.mem,power.limit,power.draw,utilization.gpu"


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        while part := stream.read(8*1024*1024):
            sha.update(part)
    return sha.hexdigest()


def ids_hash(ids):
    return hashlib.sha256(struct.pack("<" + str(len(ids)) + "I", *ids)).hexdigest()


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def probe(*args):
    try:
        return subprocess.check_output(args, stderr=subprocess.DEVNULL, timeout=15, text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def hardware():
    machine = {"os": platform.platform(), "cpu": platform.processor(), "logical_processors": os.cpu_count()}
    if os.name == "nt":
        data = probe("powershell.exe", "-NoProfile", "-Command",
                     "@{cpu=(Get-CimInstance Win32_Processor).Name;dimms=@(Get-CimInstance Win32_PhysicalMemory | "
                     "Select-Object Capacity,ConfiguredClockSpeed,Speed,SMBIOSMemoryType,BankLabel);"
                     "os=(Get-CimInstance Win32_OperatingSystem).Caption} | ConvertTo-Json -Compress")
        if data:
            machine.update(json.loads(data))
    machine["gpu_fields"] = META
    machine["gpu_snapshot"] = probe("nvidia-smi", "--query-gpu="+META, "--format=csv,noheader,nounits")
    machine["memory_channels"] = "unverified"
    return machine


def clean_env():
    env = {k:v for k,v in os.environ.items() if not k.startswith(("NYA_", "FYODOR_", "GGML_", "LLAMA_"))}
    env.update(NYA_COMPUTE="cpu", NYA_CPU_THREADS="6", NYA_KV_TYPE="f32")
    return env


def encode(exe, model, text):
    result = subprocess.run([exe, model, "--encode"], env=clean_env(), input=text.encode("utf-8"),
                            capture_output=True, timeout=240)
    if result.returncode:
        raise ValueError("Tokenizer rejected the workload or exceeded 65,536 tokens")
    ids = [int(x) for x in result.stdout.split()]
    if not ids or len(ids)>65536 or any(x<0 or x>=2**31 for x in ids):
        raise ValueError("Invalid tokenizer output")
    return ids


def workload(suite, name, size):
    if not suite:
        return FIXTURES[name]
    path = suite / f"{name}-{size}.txt"
    if not path.is_file() or path.stat().st_size > 4*1024*1024:
        raise ValueError(f"Missing or oversized {path.name}")
    # UTF-8 body alone. The same pinned tokenizer adds BOS for every engine.
    body = path.read_bytes().decode("utf-8")
    if not body.strip() or "\0" in body or "<|turn>" in body or "<turn|>" in body:
        raise ValueError(f"Invalid message body in {path.name}")
    return f"<|turn>user\n{body}<turn|>\n<|turn>model\n"


def quantile(values, fraction):
    return sorted(values)[max(0, math.ceil(len(values)*fraction)-1)]


def verify(row, config, n, count):
    if row["depth"]!=n or row["final_depth"]!=n+count or row["committed"]!=count or len(row["ids"])!=count+1:
        raise ValueError("Wrong logical depth or number of committed outputs")
    gaps = row["gaps_ms"]
    if (len(gaps)!=count or not math.isfinite(row["seconds"]) or row["seconds"]<=0 or
            any(not math.isfinite(x) or x<0 for x in gaps) or
            abs(sum(gaps) - row["seconds"]*1000) > .01):
        raise ValueError("Inconsistent wall clock or gaps")
    if row["kv"]!=config["kv"] or row["engine"]!=config["engine"]:
        raise ValueError("Different engine or KV precision executed")
    split = config.get("ffn_layers",0)
    if row.get("decode_ffn_calls",0)!=count*split:
        raise ValueError("Incorrect number of offloaded FFN calls")
    if config["page"]:
        if row["paged_heads"]<count or row["execution"]!=("cpu-paged-cuda-ffn" if split else "cpu-paged"):
            raise ValueError("Required paged dispatch did not execute")
    elif row["paged_heads"]:
        raise ValueError("Unexpected paged dispatch")
    if config.get("compute")=="cuda" and (row["execution"]!="resident" or not row["device_weights_bytes"]):
        raise ValueError("CUDA resident plan fell back")
    row["rate"] = count / row["seconds"]
    row.update(p50_ms=quantile(gaps,.5), p95_ms=quantile(gaps,.95), max_ms=max(gaps))


def launch(exe, model, config, tokens, count, timeout):
    env = clean_env()
    page = str(config["page"])
    env.update(NYA_PAGE_SIZE=page, FYODOR_LLAMA_PAGE_SIZE=page, NYA_COMPUTE=config.get("compute","cpu"),
               NYA_CPU_THREADS=str(config["threads"]))
    if config.get("ffn_layers"):
        env.update(NYA_DECODE_FFN_LAYERS=str(config["ffn_layers"]), NYA_CUDA_ASSISTED_FFN="1")
    data = (" ".join(map(str,tokens))+"\n").encode("ascii")
    process = subprocess.run([exe,model,str(len(tokens)),str(count)], input=data, env=env,
                             capture_output=True, timeout=timeout)
    if process.returncode:
        error = "admission or execution failed"
        if b"Insufficient RAM" in process.stderr:
            error = "insufficient RAM"
        raise ValueError(f"{error} (exit {process.returncode})")
    result = json.loads(process.stdout)
    verify(result,config,len(tokens),count)
    result["output_hash"] = ids_hash(result.pop("ids"))
    return result


def configurations(page, cuda, split=0, threads=6):
    rows = [
        ("stock", "llama-stock", "stock/bin", "f16", 0),
        ("fork-off", "llama-fyodor", "fork/bin", "f16", 0),
        ("fork-paged", "llama-fyodor", "fork/bin", "f16", page),
        ("native", "nya", "c23", "f32", 0),
        ("native-paged", "nya", "c23", "f32", page),
    ]
    if cuda:
        rows.append(("native-cuda", "nya", "cuda23", "f32", 0))
    result = {label:dict(engine=engine, folder=folder, kv=kv, page=p,
                       compute="cuda" if label=="native-cuda" else "cpu")
            for label,engine,folder,kv,p in rows}
    if split:
        result["native-split"] = dict(engine="nya",folder="cuda23",kv="f32",page=page,
                                       compute="cpu",ffn_layers=split)
    for config in result.values():
        config["threads"] = threads
    return result


def assess(data):
    """A performance miss is conclusive. A high rate alone cannot certify fit or quality."""
    summaries = []
    for config in data["configs"]:
        for name in CASES:
            for size in data["sizes"]:
                group = [r for r in data["attempts"] if
                         (r["config"],r["name"],r["size"])==(config,name,size)]
                valid = [r for r in group if r.get("valid") and not r["warmup"]]
                entry = dict(config=config, workload=name, size=size, status="UNVERIFIED", trials=len(valid))
                if valid:
                    gaps = [gap for r in valid for gap in r["gaps_ms"]]
                    rate = statistics.median(r["rate"] for r in valid)
                    entry.update(median=rate,p50_ms=quantile(gaps,.5),p95_ms=quantile(gaps,.95),
                                 max_ms=max(gaps),peak_rss_bytes=max(r.get("peak_rss_bytes",0) for r in valid),
                                 remaining_ms=max(0,1000/rate-1000/30))
                if any(not r.get("valid") for r in group):
                    entry.update(status="FAIL", reason=next(r["error"] for r in group if not r.get("valid")))
                elif data["mode"]=="fixture":
                    entry["reason"] = "Fixture only"
                elif size!=65536:
                    entry["reason"] = "Context diagnostic"
                elif len(valid)<5:
                    entry["reason"] = "Insufficient trials"
                elif data["configs"][config]["kv"]!="f16":
                    entry["reason"] = "F32 oracle"
                elif entry["median"]<30:
                    entry.update(status="FAIL", reason="Median below 30 tok/s")
                else:
                    entry["reason"] = "Independent model quality, traffic and stable-fit evidence still required"
                summaries.append(entry)
    for row in summaries:
        for ref in summaries:
            if (row["workload"],row["size"])!=(ref["workload"],ref["size"]):
                continue
            if ref["config"] in ("stock","fork-off","native") and \
               "median" in row and "median" in ref and row["status"]!="FAIL" and ref["status"]!="FAIL" and \
               data["configs"][row["config"]]["kv"]==data["configs"][ref["config"]]["kv"]:
                row.setdefault("relative",{})[ref["config"]] = row["median"]/ref["median"]
    data["summary"] = summaries
    if data["mode"]=="hardware" and any(s["config"]=="fork-paged" and s["size"]==65536 and
                                        s["status"]=="FAIL" for s in summaries):
        data["selected_gate"] = "FAIL"
        if data.get("model_sha256")==REFERENCE:
            data["reference_gate"] = "FAIL"


def finish(out, data):
    assess(data)
    save(out/"results.json", data)
    # A full hardware run has hundreds of thousands of gaps. The desktop
    # importer accepts a bounded summary and keeps raw trial data separate.
    save(out/"report.json", {k:data[k] for k in ("mode","model","configs","blockers","summary",
                                                "selected_gate","reference_gate")})
    report = ["# Single-stream decode", "", f"Selected model **{data['selected_gate']}**",
              f"Unsloth reference **{data['reference_gate']}**", "", *data["blockers"], "",
              "| Build | Workload | Context | Trials | Median tok/s | p95 ms | Status | Reason |",
              "|---|---|---:|---:|---:|---:|---|---|"]
    for s in data["summary"]:
        def number(key):
            return f"{s[key]:.2f}" if key in s else "—"
        report.append(f"| {s['config']} | {s['workload']} | {s['size'] or 'short'} | {s['trials']} | "
                      f"{number('median')} | {number('p95_ms')} | {s['status']} | {s['reason']} |")
    (out/"RESULTS.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    print(out/"RESULTS.md", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fixture","hardware"))
    parser.add_argument("--root", type=Path, required=True, help="Bootstrap build directory")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--suite", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--page", choices=(16,32,64), type=int, default=32)
    parser.add_argument("--threads", type=int, default=6, choices=range(1,65), metavar="1..64")
    parser.add_argument("--cuda", action="store_true", help="Also run a resident native CUDA diagnostic")
    parser.add_argument("--ffn-layers", type=int, default=0, help="Also run a CPU paged + CUDA FFN suffix diagnostic")
    args = parser.parse_args()
    if not 0 <= args.ffn_layers <= 256:
        parser.error("Expected 0 to 256 FFN layers")
    fixture = args.mode=="fixture"
    out = args.out or args.root / ("decode-"+dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(parents=True, exist_ok=False)
    root, model = args.root.resolve(), args.model.resolve()
    configs = configurations(args.page,args.cuda,args.ffn_layers,args.threads)
    trials, count = (1,6) if fixture else (5,512)
    data = dict(mode=args.mode, selected_gate="UNVERIFIED", reference_gate="UNVERIFIED",
                model=model.name, configs=configs, hardware=hardware(), sizes=[0] if fixture else [512,32768,65536],
                sampler="greedy, lowest ID wins ties, fixed-length continuation including EOS", seed=42,
                warmups=0 if fixture else 1, repetitions=trials, outputs=count, lookahead=1 if fixture else 32,
                started=dt.datetime.now(dt.timezone.utc).isoformat(), attempts=[], inputs=[], blockers=[],
                fyodor_revision=probe("git","-C",str(ROOT),"rev-parse","HEAD"),
                fork_base=probe("git","-C",str(root/"llama-fyodor"),"rev-parse","HEAD"))
    binaries = {key:root/c["folder"]/("fyodor-trial"+EXE) for key,c in configs.items()}
    try:
        pin = json.loads((ROOT/"integration/llama/manifest.json").read_text())
        record = json.loads((root/"integration.json").read_text(encoding="utf-8"))
        if any(record.get(k)!=v for k,v in pin.items()):
            raise ValueError("Integration revision mismatch. Rebuild both controls.")
        data["integration"] = {**pin, **{k:record[k] for k in ("compiler","shared_flags","shared_sha256")}}
        if data["fork_base"]!=pin["base"]:
            raise ValueError("Unexpected fork base. Run bootstrap_decode.py first.")
        if not fixture:
            subprocess.run([sys.executable,"-B",ROOT/"scripts/bootstrap_decode.py","--root",root,
                            "--control",record["control"],"--check"],
                           check=True,timeout=120)
        if not model.is_file():
            raise ValueError("Missing local model")
        data["model_sha256"] = digest(model)
        if not fixture and data["model_sha256"] not in (REFERENCE,OWNER):
            raise ValueError("Model identity differs from both pinned files")
        for key,exe in binaries.items():
            if not exe.is_file():
                raise ValueError(f"Missing {key} trial driver. Run bootstrap_decode.py first.")
            configs[key]["binary_sha256"] = digest(exe)
            if key.startswith(("stock","fork")):
                configs[key]["libraries"] = {f.name:digest(f) for f in exe.parent.iterdir()
                                             if f.suffix in (".dll",".so",".dylib")}
        if not fixture:
            plans = {}
            for key,page,compute in (("dense",0,"cpu"),("paged",args.page,"cpu"),("resident",0,"cuda"),
                                     ("companion",args.page,"llama-fyodor")):
                planner = root/("cuda23" if (root/"cuda23"/("fyodor-plan"+EXE)).is_file() else "c23")/("fyodor-plan"+EXE)
                plans[key] = json.loads(subprocess.check_output([planner,model,"66080",compute],
                    env={**clean_env(),"NYA_PAGE_SIZE":str(page),"FYODOR_LLAMA_PAGE_SIZE":str(page)},
                    stderr=subprocess.DEVNULL,timeout=240))
            data["plans"] = plans
            p = plans["paged"]
            if not (p["supported"] and p["architecture"]=="gemma4" and p["local_layers"]==50 and
                    p["global_layers"]==10 and p["window"]==1024 and p["q4_k_bytes"] and p["q6_k_bytes"]):
                raise ValueError("Unexpected graph or unsupported tensor map")
            template_probe = "<|turn>user\nExplain the phases of the Moon.<turn|>\n<|turn>model\n"
            probes = {k:ids_hash(encode(binaries[k],model,template_probe)) for k in ("stock","native","fork-off")}
            data["template_probe_sha256"] = probes
            if len(set(probes.values()))!=1:
                raise ValueError("Tokenizer mismatch on template probe")
            minimum = p["weights_bytes"] + p["active_kv_bytes"]//2 + 512*1024*1024
            data["minimum_working_bytes"] = minimum
            if minimum > (p["ram"]["free"] or 0):
                data["blockers"].append("Free RAM is below the CPU FP16 working set. The CPU controls cannot run safely.")
            elif not plans["companion"]["fit"]:
                data["blockers"].append("The FP16 companion cannot fit its padded cache and scratch within available RAM.")
            if minimum > (p["ram"]["free"] or 0)+(p["vram"]["free"] or 0) and p["vram"]["free"] is not None:
                data["blockers"].append("Even the combined free RAM and VRAM are below weights, active FP16 KV and reserve.")
            if not args.suite:
                data["blockers"].append("Supply independent held-out workloads with --suite.")
                return 2
        inputs = {}
        for name in CASES:
            for size in data["sizes"]:
                text = workload(None if fixture else args.suite,name,size)
                tokens = encode(binaries["stock"],model,text)
                if size and (len(tokens)!=size or len(set(tokens))<80 or
                             len({tuple(tokens[i:i+32]) for i in range(0,size,32)}) < size//40):
                    raise ValueError(f"{name}-{size} has wrong length or repeated filler")
                if any(encode(binaries[k],model,text)!=tokens for k in ("fork-off","native")):
                    raise ValueError(f"{name}-{size} tokenizer mismatch")
                key = ids_hash(tokens)
                if any(x["ids"]==key for x in data["inputs"]):
                    raise ValueError("Duplicate held-out workload")
                inputs[name,size] = tokens
                data["inputs"].append(dict(name=name,size=size,count=len(tokens),ids=key,
                                           text=hashlib.sha256(text.encode()).hexdigest()))
        save(out/"manifest.json",data)
        # Checking vocabulary and exact held-out lengths is still useful on a
        # machine without room for the model, KV buffers and compute graph.
        if data["blockers"]:
            return 2
        with (out/"attempts.jsonl").open("x",encoding="utf-8") as raw:
            for (name,size),tokens in inputs.items():
                baseline = {}
                for round_num in range(-data["warmups"],trials):
                    for key,config in configs.items():
                        row = dict(config=key,name=name,size=size,round=round_num,warmup=round_num<0,valid=False)
                        try:
                            if not fixture and key.startswith("native"):
                                plan = data["plans"][{"native":"dense","native-paged":"paged","native-cuda":"resident","native-split":"paged"}[key]]
                                if not plan["fit"] or plan["compute"]!=config["compute"]:
                                    raise ValueError("Unsupported placement or insufficient memory at primary depth")
                            row.update(launch(binaries[key],model,config,tokens,count,180 if fixture else 14400))
                            ref = "native" if key.startswith("native") else "stock"
                            if key==ref:
                                baseline.setdefault(ref,row["output_hash"])
                            if row["output_hash"]!=baseline.get(ref):
                                raise ValueError("Greedy tokens diverged from matching control")
                            row["valid"] = True
                        except (ValueError,KeyError,subprocess.SubprocessError,OSError) as error:
                            row["error"] = str(error) if type(error) is ValueError else type(error).__name__
                        except KeyboardInterrupt:
                            row["error"] = "Interrupted"
                            raise
                        finally:
                            raw.write(json.dumps(row,allow_nan=False)+"\n")
                            raw.flush()
                            data["attempts"].append(row)
                            print(key,name,size,round_num,row.get("error",row.get("rate")),flush=True)
        return 0 if all(r["valid"] for r in data["attempts"]) else 1
    except (ValueError,KeyError,subprocess.SubprocessError,OSError,KeyboardInterrupt) as error:
        data["blockers"].append(str(error) if type(error) is ValueError else type(error).__name__)
        return 2
    finally:
        finish(out,data)


if __name__=="__main__":
    sys.exit(main())
