"""Co-resident 31B, MTP assistant, BF16 projector and Nomic MoE comparison."""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys

import monitor_split
import prepare_parity as inputs
import qualify_decode as bench
import run_split as split


def require(ok,why):
    if not ok:
        raise ValueError(why)


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def schedule(depth, outputs, widths, trials, warmups, names):
    return [dict(name=name,depth=depth,outputs=outputs,draft=width,round=r,warmup=r<0)
            for r in range(-warmups,trials) for name in names for width in widths]


def verify(record, job, variant):
    n=job["depth"]
    count=job["outputs"]
    draft=job["draft"]
    require(record["engine"]==("stock" if variant=="stock" else "fyodor") and record["kv"]=="f16" and
            record["depth"]==n and record["allocated_context"]==66304 and record["final_depth"]==n+count and
            record["committed"]==count and record["draft"]==draft, "Incorrect engine, KV, depth or token count")
    require(len(record["ids"])==count+1 and all(type(i) is int and 0<=i<262144 for i in record["ids"]),
            "Invalid output IDs")
    groups=record["groups"]
    gaps=record["gaps_ms"]
    require(len(gaps)==count and all(math.isfinite(t) and t>=0 for t in gaps) and
            record["seconds"]>0 and abs(sum(gaps)-1000*record["seconds"])<0.01,"Invalid wall-clock timing")
    require(all(math.isfinite(record[k]) and record[k]>=0 for k in
                ("prefill_ms","ttft_ms","draft_s","verify_s","seconds","aux_ms","overlap_ms")) and
            record["prefill_ms"]>0 and record["ttft_ms"]>=record["prefill_ms"] and
            record["draft_s"]+record["verify_s"]<=record["seconds"]+.002,
            "Invalid wall-clock phase timing")
    require(len(groups)==record["cycles"] and all(type(k) is int and 1<=k<=draft+1 for k in groups) and sum(groups)==count,
            "Incorrect speculative commit lengths")
    proposed=accepted=rollbacks=done=0
    for k in groups:
        requested=min(count-done-1,draft)
        proposed+=requested
        accepted+=k-1
        rollbacks+=int(k-1!=requested)
        done+=k
    require((accepted,proposed,rollbacks)==(record["accepted"],record["proposed"],record["rollbacks"]) and
            (not draft or proposed>0) and record["verify_s"]>0 and (not draft or record["draft_s"]>0),
            "Speculation counters disagree with issued tokens")
    require(0<record["overlap_ms"]<=record["aux_ms"]<=record["seconds"]*1000+0.01,
            "Concurrent projector and embedding not confirmed")
    require(record["vram_free"]>0 and record["ram_free"]>0,"No memory evidence")
    require(type(record["four_calls"]) is int and record["four_calls"]>=0,"Invalid dispatch count")
    if variant=="zen" and draft==3 and count>=4:
        require(record["four_calls"]>0,"Multi-column CPU dispatch did not execute")
    elif variant!="zen":
        require(record["four_calls"]==0,"Unexpected custom kernel in control")
    record.update(output_hash=bench.ids_hash(record.pop("ids")),rate=count/record["seconds"],
                  p50_ms=bench.quantile(gaps,.5),p95_ms=bench.quantile(gaps,.95),max_ms=max(gaps),
                  acceptance=accepted/proposed if proposed else None)


def verify_log(log, index, job, variant):
    target=log.partition("FY_TARGET_END")[0]
    measured=split.buffers(target)
    require(all(abs(measured.get(k,0)-v)<2 for k,v in
                dict(CPU_model=13118.05,CUDA0_model=4688.27,CUDA0_KV=6380).items()),
            "Unexpected target allocation")
    require("FY_MTP arch=gemma4-assistant" in log and "ctx_other=target shared_kv=1" in log and
            "FY_AUX_LOAD_END" in log and "FY_AUX_PROBE phase=before" in log and
            "FY_READY" in log and re.search(r"flash_attn\s*=\s*enabled",target),
            "Incomplete four-model admission")
    require(("FY_FORK weights=" in target)==(variant!="stock"),"Wrong engine identity")
    stage=log.rsplit("FY_ROUND index=",1)[-1]
    require(stage.startswith(f"{index} initial_depth=0 ") and f"FY_DECODE depth={job['depth']} " in stage
            and "FY_AUX_PROBE phase=during" in stage,"Incomplete per-trial evidence")
    require("FY_ERROR" not in stage,"Runtime error")


def summarise(data):
    rows=[]
    for name in data["names"]:
        for draft in data["widths"]:
            group=[a for a in data["attempts"] if a["name"]==name and a["draft"]==draft and
                   a.get("valid") and not a["warmup"]]
            if not group:
                continue
            def med(key):
                return statistics.median(g[key] for g in group)
            gaps=[gap for g in group for gap in g["gaps_ms"]]
            rate=med("rate")
            proposed=sum(g["proposed"] for g in group)
            accepted=sum(g["accepted"] for g in group)
            status="UNVERIFIED"
            if group[0]["depth"]==65536 and group[0]["outputs"]==512 and len(group)>=5 and rate<30:
                status="FAIL"
            rows.append(dict(name=name,draft=draft,valid=len(group),median=rate,
                             min_rate=min(g["rate"] for g in group),max_rate=max(g["rate"] for g in group),
                             p50_ms=bench.quantile(gaps,.5),p95_ms=bench.quantile(gaps,.95),max_ms=max(gaps),
                             wall_s=med("seconds"),prefill_s=med("prefill_ms")/1000,ttft_s=med("ttft_ms")/1000,
                             draft_s=med("draft_s"),verify_s=med("verify_s"),aux_ms=med("aux_ms"),
                             overlap_ms=med("overlap_ms"),accepted=accepted,proposed=proposed,
                             acceptance=accepted/proposed if proposed else None,
                             matched=sum(int(g.get("matched",False)) for g in group),
                             hashes=len({g["output_hash"] for g in group}),
                             remaining_ms=max(0,1000/rate-1000/30),status=status))
    return rows


def write(out,data):
    data["summary"]=summarise(data)
    bench.save(out/"results.json",data)
    report=["# Four-model decode", "", f"Engine `{data['variant']}`", "",
            "| Workload | Draft | Trials | Median tok/s | Gap p95 ms | Accepted | Status |",
            "|---|---:|---:|---:|---:|---:|---|"]
    for row in data["summary"]:
        report.append("| {name} | {draft} | {valid} | {median:.3f} | {p95_ms:.2f} | {accepted}/{proposed} | {status} |".format(**row))
    report+=["",*data["errors"]]
    (out/"RESULTS.md").write_text("\n".join(report)+"\n",encoding="utf-8")

def execute(out,exe,models,jobs,prompts,data,reference,refdir):
    env=bench.clean_env()
    env["GGML_OP_OFFLOAD_MIN_BATCH"]="32"
    baseline={}
    logpath=out/"run.log"
    with logpath.open("xb") as log, (out/"attempts.jsonl").open("x",encoding="utf-8") as records:
        worker=subprocess.Popen([exe,*models],env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
        mon=None
        try:
            (out/"pid").write_text(str(worker.pid))
            mon=subprocess.Popen([sys.executable,"-B",bench.ROOT/"scripts/monitor_split.py","--pid",str(worker.pid),
                                  "--out",out/"monitor.jsonl","--interval","15"])
            for i,job in enumerate(jobs):
                row=dict(job,valid=False,started=utc())
                print(i,job,"pid",worker.pid,flush=True)
                try:
                    header=f"{job['depth']} {job['outputs']} {job['draft']} "
                    worker.stdin.write(header.encode()+prompts[job["name"]])
                    worker.stdin.flush()
                    if i+1==len(jobs):
                        worker.stdin.close()
                    line=worker.stdout.readline(65536)
                    require(line,"Driver exited without a measurement")
                    (out/f"raw-{i:02d}.json").write_bytes(line)
                    result=json.loads(line)
                    verify(result,job,data["variant"])
                    row.update(result)
                    logtext=logpath.read_text(encoding="utf-8",errors="replace")
                    verify_log(logtext,i,job,data["variant"])
                    key=(job["name"],job["draft"])
                    if baseline.setdefault(key,row["output_hash"])!=row["output_hash"]:
                        raise ValueError("Repeated greedy output changed")
                    if reference:
                        source=reference["attempts"][i]
                        row["matched"]=row["output_hash"]==source["output_hash"]
                        if row["matched"]:
                            row["relative"]=row["rate"]/source["rate"]
                        else:
                            ids=json.loads(line)["ids"]
                            ref=json.loads((refdir/f"raw-{i:02d}.json").read_bytes())["ids"]
                            row["first_difference"]=next(j for j,(x,y) in enumerate(zip(ids,ref)) if x!=y)
                    row["valid"]=True
                    print(f"{row['name']} {row['round']}: {row['rate']:.3f} tok/s  MTP {row['accepted']}/{row['proposed']}  match={row.get('matched')}",flush=True)
                except Exception as error:
                    row["error"]=str(error)
                    raise
                finally:
                    row["finished"]=utc()
                    records.write(json.dumps(row,allow_nan=False)+"\n")
                    records.flush()
                    data["attempts"].append(row)
                    write(out,data)
            require(worker.wait(timeout=120)==0,"Abnormal driver shutdown")
            require("FY_AUX_PROBE phase=after" in logpath.read_text(encoding="utf-8",errors="replace"),
                    "Auxiliary output consistency unconfirmed after decode")
            data["aux_after"]=True
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
            if mon:
                try:
                    mon.wait(35)
                except subprocess.TimeoutExpired:
                    mon.kill()
                    mon.wait()
                if mon.returncode==0:
                    data["monitor"]=monitor_split.summary(out/"monitor.jsonl")
                else:
                    data["errors"].append("Memory monitoring incomplete")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--variant",choices=("stock","fork","zen"),required=True)
    p.add_argument("--reference",type=Path,help="A completed stock directory with this exact schedule")
    p.add_argument("--case",choices=(*bench.CASES,"all"),default="all")
    p.add_argument("--widths",type=int,nargs="+",choices=range(9),default=[3])
    p.add_argument("--depth",type=int,choices=(512,65536),default=65536)
    p.add_argument("--outputs",type=int,choices=range(1,513),metavar="1..512",default=512)
    p.add_argument("--warmups",type=int,choices=(0,1),default=1)
    p.add_argument("--trials",type=int,choices=range(1,6),default=5)
    args=p.parse_args()
    require(len(args.widths)==len(set(args.widths)),"Duplicate widths")
    root=args.root.resolve()
    area=root/"parity"
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    names=list(bench.CASES) if args.case=="all" else [args.case]
    jobs=schedule(args.depth,args.outputs,args.widths,args.trials,args.warmups,names)
    data=dict(started=utc(),variant=args.variant,protocol="four-model-mtp-1",schedule=jobs,
              names=names,widths=args.widths,attempts=[],errors=[],aux_after=False,
              settings=dict(clock="llama_time_us / QueryPerformanceCounter",threads=4,ubatch=512,kv="f16",capacity=66304,lookahead=32,
                            policy="host-ffn",mtp="shared-kv-cuda",projector="cpu",embedding="cpu",
                            aux_threads_each=1,aux_calls_per_trial=1,offload_min_batch=32,
                            sampler="greedy first maximum, fixed-length including EOS"))
    try:
        build=json.loads((area/args.variant/"build.json").read_bytes())
        data["build"]=build
        folder=area/args.variant
        exe=folder/"parity.exe"
        require(build["engine"]==args.variant and bench.digest(exe)==build["executable"],"Driver mismatch")
        for name,sha in build["dlls"].items():
            require(bench.digest(folder/name)==sha,"Runtime mismatch at "+name)
        for name,sha in build["sources"].items():
            require(bench.digest(bench.ROOT/"integration/llama"/name)==sha,"Rebuild driver after modifying "+name)
        prepared=json.loads((area/"inputs/manifest.json").read_bytes())
        require(prepared["integration"]["base"]==build["revision"],"Incorrect tokenizer revision")
        data["files"]=prepared["files"]
        files=[]
        for role,name in inputs.FILES.items():
            item=data["files"][role]
            file=args.models.resolve()/name
            stat=file.stat()
            require((name,stat.st_size,stat.st_mtime_ns)==(item["name"],item["size"],item["modified"]),
                    "File changed since hashing, run prepare_parity.py again")
            files.append(file)
        require(data["files"]["target"]["sha256"]==bench.OWNER,"Different Gemma target")
        prompts={}
        data["inputs"]={}
        for name in names:
            key=f"{name}-{args.depth}"
            buf=(area/"inputs"/(key+".bin")).read_bytes()
            ids=struct.unpack("<"+"I"*args.depth,buf)
            sha=bench.ids_hash(ids)
            require(sha==prepared["inputs"][key]["sha256"] and max(ids)<262144,"Input changed")
            data["inputs"][name]=sha
            prompts[name]=(" ".join(map(str,ids))+"\n").encode("ascii")
        data["hardware"]=bench.hardware()
        reference=None
        if args.reference:
            reference=json.loads((args.reference/"results.json").read_bytes())
            require(reference["variant"]=="stock" and reference["aux_after"] and not reference["errors"] and
                    len(reference["attempts"])==len(jobs) and all(r["valid"] for r in reference["attempts"]),
                    "Incomplete stock baseline")
            for key in ("protocol","schedule","settings","files","inputs"):
                require(reference[key]==data[key],"Unmatched reference "+key)
            for key in ("revision","compiler","sources"):
                require(reference["build"][key]==build[key],"Unmatched harness "+key)
            require(split.machine_key(reference["hardware"])==split.machine_key(data["hardware"]),"Hardware mismatch")
            require(set(reference["build"]["dlls"])==set(build["dlls"]),"Different runtime file list")
            for name,sha in build["dlls"].items():
                if name=="llama.dll" or (args.variant=="zen" and name=="ggml-cpu.dll"):
                    continue
                require(reference["build"]["dlls"][name]==sha,"Unmatched runtime "+name)
            data["reference_sha256"]=bench.digest(args.reference/"results.json")
        data["start_limits"]=split.split_budget.plan_split(files[0],root/"cuda23"/"fyodor-plan.exe")["limits"]
        bench.save(out/"manifest.json",data)
        require(data["start_limits"]["ram"]["free"]>=15900*split.MIB and
                data["start_limits"]["vram"]["free"]>=12800*split.MIB,
                "Insufficient headroom for all four models")
        execute(out,exe,files,jobs,prompts,data,reference,args.reference)
    except (Exception,KeyboardInterrupt) as error:
        data["errors"].append(str(error) or type(error).__name__)
        print(data["errors"],file=sys.stderr)
        return 2
    finally:
        data["finished"]=utc()
        write(out,data)
    return 1 if any(s["status"]=="FAIL" for s in data["summary"]) else 0


if __name__=="__main__":
    sys.exit(main())
