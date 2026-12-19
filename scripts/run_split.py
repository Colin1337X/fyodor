"""Single-stream Gemma 4 31B qualification with independent RAM and CUDA admission."""
import argparse
import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import qualify_decode as bench
import split_budget
import monitor_split

ENGINES = {"fork":"llama-fyodor", "stock":"llama-stock", "b10809":"llama-b10809"}
DEPTH = 65536
OUTPUTS = 512
MIB = 1024**2


def timestamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def buffers(log):
    """GGML prints MiB rounded to two decimals. Preserve that precision."""
    values = {}
    for backend, kind, size in re.findall(
        r"\b(CUDA0|CPU|CUDA_Host)\s+(model|KV|compute)\s+buffer size\s*=\s*([0-9.]+) MiB", log):
        key = backend + "_" + kind
        values[key] = round(values.get(key, 0) + float(size), 2)
    return values


def validate(row, cfg, log, expected):
    bench.verify(row, cfg, DEPTH, OUTPUTS)
    if row["allocated_context"] < DEPTH + OUTPUTS + 32 or row["ubatch"] != cfg["ubatch"]:
        raise ValueError("Insufficient capacity or a different microbatch size")
    if (row["execution"] != cfg["execution"] or row["gpu_layers"] != cfg["layers"] or
        not row["vram_free_before"] > row["vram_free_weights"] > row["vram_free_context"] > 0):
        raise ValueError("Requested device placement did not execute")
    if not re.search(r"flash_attn\s*=\s*enabled", log):
        raise ValueError("Flash attention unconfirmed")
    measured = buffers(log)
    row["buffer_mib"] = measured
    # Allow for alignment, serialization rounding and replicated small constants.
    for name, estimate in (("CPU_model",expected["ram"]["weights"]),
                           ("CUDA0_model",expected["vram"]["weights"]),
                           ("CUDA0_KV",expected["vram"]["kv"]),
                           ("CPU_KV",expected["ram"]["kv"])):
        delta = estimate - measured.get(name,0)*MIB
        # The loader can reuse the CPU input tensor for the tied output.
        # Retain the pessimistic two-table budget even when it does.
        copy = expected.get("tied_output_copy_bytes",0)
        if name=="CPU_model" and copy:
            shared = abs(delta-copy)<=2*MIB
            row["cpu_output_table_reused"]=shared
            if shared:
                continue
        if abs(delta) > 2*MIB:
            raise ValueError("Unexpected allocation for " + name)
    if cfg["engine"]=="llama-fyodor":
        if (abs(row["device_weights_bytes"]-expected["vram"]["weights"])>2*MIB or
            abs(row["device_kv_bytes"]-expected["vram"]["kv"])>2*MIB):
            raise ValueError("Fork buffer counters disagree with selected placement")
    elif not row["device_weights_bytes"]:
        # The release library exposes rounded log values, not byte counters.
        for name in ("device_weights_bytes","device_kv_bytes","device_scratch_bytes"):
            row.pop(name,None)
    row["output_hash"] = bench.ids_hash(row.pop("ids"))
    row["prefill_rate"] = 1000*DEPTH/row["prefill_ms"]


def plan_config(engine, policy, threads=4, ubatch=512):
    if policy!="host-ffn" and policy not in [str(n) for n in range(1,61)]:
        raise ValueError("Use host-ffn or 1 through 60 GPU layers")
    return dict(engine=ENGINES[engine], compute="split", page=0, kv="f16", policy=policy,
                execution="cuda-attn-cpu-ffn" if policy=="host-ffn" else "cpu-cuda-layers",
                layers=60 if policy=="host-ffn" else int(policy), threads=threads, ubatch=ubatch)


def runtime(root, engine, cfg, rounds):
    directory = root/"split"/engine
    exe = directory/"fyodor-split.exe"
    record = json.loads((directory/"driver.json").read_text(encoding="utf-8"))
    lib = Path(record.pop("library_dir"))
    if (record.get("engine")!=engine or record["driver_sha256"]!=bench.digest(exe) or
        record["source_sha256"]!=bench.digest(bench.ROOT/"backend/core/decode_trial.c")):
        raise ValueError("Rebuild the matching split driver")
    if engine!="b10809":
        pin = json.loads((bench.ROOT/"integration/llama/manifest.json").read_text())
        if record.get("integration")!=pin:
            raise ValueError("Split build revision mismatch")
    for name,key in record["libraries"].items():
        if name!=Path(name).name or bench.digest(lib/name)!=key:
            raise ValueError("Runtime library changed since linking")
    env=bench.clean_env()
    env.update(PATH=str(lib)+os.pathsep+env["PATH"], FYODOR_GGML_PLUGINS=str(lib),
               FYODOR_SPLIT=cfg["policy"],NYA_CPU_THREADS=str(cfg["threads"]),
               FYODOR_ROUNDS=str(rounds), FYODOR_UBATCH=str(cfg["ubatch"]),
               GGML_OP_OFFLOAD_MIN_BATCH="32")
    return exe,env,record


def inputs(suite, exe, env, model, names, root):
    index=json.loads((suite/"manifest.json").read_text(encoding="utf-8"))["cases"]
    hashes=[]
    prompts={}
    for name in names:
        entry=index[f"{name}-{DEPTH}.txt"]
        text=bench.workload(suite,name,DEPTH)
        encoded=subprocess.run([exe,model,"--encode"],env=env,input=text.encode(),
                               capture_output=True,timeout=180,check=True)
        tokens=list(map(int,encoded.stdout.split()))
        key=bench.ids_hash(tokens)
        if (len(tokens)!=DEPTH or key!=entry["ids_sha256"] or key in {h["ids"] for h in hashes} or
            any(t not in range(262144) for t in tokens) or len(set(tokens))<80 or
            len({tuple(tokens[i:i+32]) for i in range(0,DEPTH,32)}) < DEPTH//40):
            raise ValueError("Invalid held-out input for "+name)
        for folder in ("stock/bin","fork/bin","c23"):
            if bench.encode(root/folder/("fyodor-trial"+bench.EXE),model,text)!=tokens:
                raise ValueError(name+" tokenizer mismatch")
        prompts[name]=(" ".join(map(str,tokens))+"\n").encode("ascii")
        hashes.append(dict(name=name,size=DEPTH,count=len(tokens),ids=key))
    return prompts,hashes


def schedule(names,warmups,trials):
    return [(r,n) for r in range(-warmups,trials) for n in names]


def machine_key(hardware):
    # Ignore live GPU clock, usage and free memory. Require the same card,
    # driver, physical RAM, CPU and OS, with fresh admission on each start.
    gpu = hardware["gpu_snapshot"].split(",")[:3]
    if len(gpu)!=3 or not all(gpu):
        raise ValueError("Missing GPU identity for resume")
    return (hardware["os"],hardware["cpu"],hardware["logical_processors"],hardware["dimms"],gpu)


def resume(source, out, data, cfg, policy, rounds):
    """Revalidate the complete prefix. Preserve each session and repeat its warmups."""
    old=json.loads((source/"manifest.json").read_bytes())
    if old.get("scope")!="primary" or data["scope"]!="primary":
        raise ValueError("Only a primary run can be resumed")
    for key in ("mode","protocol","model_sha256","build","inputs","configs","warmups",
                "repetitions","sampler","seed","sizes","outputs","lookahead"):
        if old[key]!=data[key]:
            raise ValueError("Incompatible prior run at "+key)
    if machine_key(old["hardware"])!=machine_key(data["hardware"]):
        raise ValueError("Different machine or driver")
    rows=[json.loads(line) for line in (source/"attempts.jsonl").read_bytes().splitlines()]
    previous=[tuple(pair) for pair in old["schedule"]]
    if not rows or len(rows)>=len(previous) or (source/f"driver-{len(rows):02d}.json").exists():
        raise ValueError("Expected an interrupted run with a complete attempt prefix")
    sessions=list(old.get("previous_sessions",[]))
    start=sum(s["completed"] for s in sessions)
    if start>=len(rows):
        raise ValueError("No new completed trials in prior session")
    prefix=[(row["round"],row["name"]) for row in rows]
    measured=[pair for pair in prefix if pair[0]>=0]
    planned=[pair for pair in rounds if pair[0]>=0]
    warmups=[pair for pair in rounds if pair[0]<0]
    if (prefix!=previous[:len(rows)] or measured!=planned[:len(measured)] or
        previous[start:start+len(warmups)]!=warmups or previous[len(rows):]!=planned[len(measured):]):
        raise ValueError("Inconsistent interrupted schedule or incomplete warmup")
    trace=monitor_split.summary(source/"monitor.jsonl")
    if trace["exited"]:
        raise ValueError("Cannot resume an exited driver as an interruption")
    log=(source/"run.log").read_text(encoding="utf-8",errors="replace")
    if f"FY_ROUND index={len(rows)-start} initial_depth=0" not in log:
        raise ValueError("Missing evidence for interrupted attempt")
    pending=log.rsplit("FY_ROUND",1)[1]
    sessions.append(dict(completed=len(rows)-start,started=old["started"],
        interrupted=dict(round=previous[len(rows)][0],name=previous[len(rows)][1],
                         last_prefill=max([0]+[int(v) for v in re.findall(r"FY_PREFILL position=(\d+)",pending)]),
                         status="interrupted without a driver result"),
        manifest_sha256=bench.digest(source/"manifest.json"),monitor=trace,
        limits=old["limits"],placement=old["placement"]))
    offset=0
    hashes={}
    for number,session in enumerate(sessions):
        if number<len(sessions)-1:
            part=(source/f"session-{number}.log").read_text(encoding="utf-8",errors="replace")
        else:
            part=log
        for idx in range(session["completed"]):
            i=offset+idx
            row=rows[i]
            r,name=prefix[i]
            if (not row["valid"] or row["config"]!=next(iter(data["configs"])) or
                row["size"]!=DEPTH or row["warmup"]!=(r<0) or
                f"FY_ROUND index={idx} initial_depth=0" not in part):
                raise ValueError("Unverified prior trial")
            raw=json.loads((source/f"driver-{i:02d}.json").read_bytes())
            validate(raw,cfg,part[:131072],policy)
            if (any(row.get(k)!=v for k,v in raw.items()) or
                hashes.setdefault(name,raw["output_hash"])!=raw["output_hash"]):
                raise ValueError("Prior driver evidence mismatch")
        offset+=session["completed"]
    if offset!=len(rows):
        raise ValueError("Unaccounted prior attempts")
    for number in range(len(sessions)):
        prior="run.log" if number==len(sessions)-1 else f"session-{number}.log"
        shutil.copyfile(source/prior,out/f"session-{number}.log")
    for i in range(len(rows)):
        shutil.copyfile(source/f"driver-{i:02d}.json",out/f"driver-{i:02d}.json")
    remaining=warmups+planned[len(measured):]
    data.update(previous_sessions=sessions,attempts=rows,schedule=prefix+remaining)
    print(f"Verified {len(measured)} timed trials. Running {len(remaining)} attempts including restart warmups.",flush=True)
    return remaining


def save_report(out, data):
    bench.assess(data)
    # The throughput requirement applies to every workload. One verified
    # workload median below the threshold is enough to rule out a pass.
    if any(s["trials"]>=5 and s["reason"]=="Median below 30 tok/s" for s in data["summary"]):
        data["selected_gate"]="FAIL"
        if data["model_sha256"]==bench.REFERENCE:
            data["reference_gate"]="FAIL"
    bench.finish(out,data)



def execute(exe, env, model, prompts, rounds, out, data, cfg, policy):
    label = next(iter(data["configs"]))
    logpath = out/"run.log"
    baseline={}
    offset=len(data["attempts"])
    monitor=None
    with logpath.open("xb") as log, (out/"attempts.jsonl").open("x",encoding="utf-8") as attempts:
        for i,prior in enumerate(data["attempts"]):
            baseline.setdefault(prior["name"],i)
            attempts.write(json.dumps(prior,allow_nan=False)+"\n")
        attempts.flush()
        p=subprocess.Popen([exe,model,str(DEPTH),str(OUTPUTS)],env=env,
                           stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
        try:
            (out/"pid").write_text(str(p.pid))
            monitor=subprocess.Popen([sys.executable,"-B",bench.ROOT/"scripts/monitor_split.py",
                       "--pid",str(p.pid),"--interval","15","--out",out/"monitor.jsonl"])
            for index,(r,name) in enumerate(rounds):
                row=dict(config=label,name=name,size=DEPTH,warmup=r<0,round=r,valid=False,started=timestamp())
                print(f"{name}, round {r}, pid {p.pid}",flush=True)
                try:
                    p.stdin.write(prompts[name])
                    p.stdin.flush()
                    if index+1==len(rounds):
                        p.stdin.close()
                    line=p.stdout.readline(65536)
                    if not line:
                        raise ValueError(f"Driver exited early ({p.wait(timeout=30)})")
                    # Keep the generated token IDs and timings locally, even when a
                    # later placement or reproducibility check rejects this trial.
                    (out/f"driver-{index+offset:02d}.json").write_bytes(line)
                    result=json.loads(line)
                    logtext=logpath.read_text(encoding="utf-8",errors="replace")
                    if f"FY_ROUND index={index} initial_depth=0" not in logtext:
                        raise ValueError("Unverified cache reset")
                    validate(result,cfg,logtext[:131072],policy)
                    row.update(result)
                    previous=baseline.setdefault(name,index+offset)
                    if previous!=index+offset and data["attempts"][previous]["output_hash"]!=row["output_hash"]:
                        first=json.loads((out/f"driver-{previous:02d}.json").read_bytes())["ids"]
                        current=json.loads(line)["ids"]
                        row["first_divergence"]=next(i for i,(a,b) in enumerate(zip(first,current)) if a!=b)
                        raise ValueError(f"Greedy output diverged at token index {row['first_divergence']}")
                    row["valid"]=True
                    print(f"{name} {row['rate']:.3f} tok/s, p95 {row['p95_ms']:.3f} ms",flush=True)
                except (OSError,ValueError,KeyError,KeyboardInterrupt,subprocess.SubprocessError) as exc:
                    row["error"]=str(exc) if type(exc) is ValueError else type(exc).__name__
                    raise
                finally:
                    row["finished"]=timestamp()
                    attempts.write(json.dumps(row,allow_nan=False)+"\n")
                    attempts.flush()
                    data["attempts"].append(row)
                    save_report(out,data)
            if p.wait(timeout=90):
                raise ValueError("Driver failed on shutdown")
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            if monitor:
                try:
                    monitor.wait(35)
                except subprocess.TimeoutExpired:
                    monitor.kill()
                    monitor.wait()
                if monitor.returncode==0:
                    data["monitor"]=monitor_split.summary(out/"monitor.jsonl")
                else:
                    data["blockers"].append("Device sampling incomplete")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--model",type=Path,required=True)
    cli.add_argument("--suite",type=Path,required=True)
    cli.add_argument("--engine",choices=tuple(ENGINES),default="fork")
    cli.add_argument("--split",default="host-ffn",help="host-ffn or a count of GPU suffix layers")
    cli.add_argument("--threads",type=int,default=4,choices=range(1,65),metavar="1..64")
    cli.add_argument("--ubatch",type=int,default=512,choices=(128,256,512,1024))
    cli.add_argument("--case",choices=(*bench.CASES,"all"),default="all")
    cli.add_argument("--diagnostic",action="store_true",help="One cold run per requested primary workload")
    cli.add_argument("--out",type=Path)
    cli.add_argument("--resume",type=Path,help="Interrupted primary directory. Write the continuation to a fresh output.")
    args=cli.parse_args()
    root,model=args.root.resolve(),args.model.resolve()
    names=bench.CASES if args.case=="all" else (args.case,)
    trials,warmups=(1,0) if args.diagnostic else (5,1)
    rounds=schedule(names,warmups,trials)
    cfg=plan_config(args.engine,args.split,args.threads,args.ubatch)
    label=f"{args.engine}-{args.split}"
    out=args.out or root/"split"/datetime.datetime.now().strftime("run-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True,exist_ok=False)
    print("Evidence",out,flush=True)
    data=dict(mode="hardware",model=model.name,selected_gate="UNVERIFIED",reference_gate="UNVERIFIED",
              protocol="split-64k-v1",sizes=[DEPTH],outputs=OUTPUTS,lookahead=32,started=timestamp(),
              sampler="greedy, first maximum, fixed length including EOS",seed=42,
              configs={label:cfg},warmups=warmups,repetitions=trials,attempts=[],blockers=[],
              schedule=rounds,scope="diagnostic" if args.diagnostic else "primary")
    try:
        exe,env,data["build"]=runtime(root,args.engine,cfg,len(rounds))
        stat=model.stat()
        data["model_sha256"]=bench.digest(model)
        if data["model_sha256"] not in (bench.OWNER,bench.REFERENCE):
            raise ValueError("Unexpected model identity")
        prompts,data["inputs"]=inputs(args.suite,exe,env,model,names,root)
        data["hardware"]=bench.hardware()
        plan=split_budget.plan_split(model,root/"cuda23"/("fyodor-plan"+bench.EXE),ubatch=args.ubatch)
        policy=dict(plan["plans"][args.split],tied_output_copy_bytes=plan["tied_output_copy_bytes"])
        data["placement"]=policy
        data["limits"]=plan["limits"]
        bench.save(out/"budget.json",plan)
        if not policy["fit"]:
            raise ValueError("Selected split exceeds free RAM or VRAM including reserves")
        if args.resume:
            rounds=resume(args.resume,out,data,cfg,policy,rounds)
            env["FYODOR_ROUNDS"]=str(len(rounds))
        bench.save(out/"manifest.json",data)
        check=model.stat()
        if (stat.st_size,stat.st_mtime_ns)!=(check.st_size,check.st_mtime_ns):
            raise ValueError("Model changed during preflight")
        execute(exe,env,model,prompts,rounds,out,data,cfg,policy)
        return 1 if data["selected_gate"]=="FAIL" else 0
    except (OSError,ValueError,KeyError,KeyboardInterrupt,subprocess.SubprocessError) as exc:
        reason=str(exc) if type(exc) is ValueError else type(exc).__name__
        data["blockers"].append(reason)
        print(f"{reason}. See {out} for the attempt record and driver logs.",file=sys.stderr)
        return 2
    finally:
        data["finished"]=timestamp()
        save_report(out,data)


if __name__=="__main__":
    sys.exit(main())
