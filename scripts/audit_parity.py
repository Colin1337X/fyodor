"""Recheck paired hardware trials against original driver output, logs and model files."""
import argparse
import datetime
import itertools
import json
from pathlib import Path
import statistics

import audit_split
import prepare_decode_suite as suite
import prepare_parity as inputs
import run_parity as run

require=run.require
bench=run.bench


def verify_probes(log,rows):
    probes=[dict(field.split("=",1) for field in line.split()[1:])
            for line in log.splitlines() if line.startswith("FY_AUX_PROBE ")]
    require([p["phase"] for p in probes]==["before"]+["during"]*len(rows)+["after"],
            "Unexpected auxiliary sequence")
    for probe in probes:
        require([int(probe[k]) for k in ("image_tokens","image_dim","embedding_tokens","embedding_dim")]
                ==[70,5376,19,768],"Unexpected auxiliary output shape")
        require(all(.99999<=float(probe[k])<=1.00000001 for k in ("image_cos","embedding_cos")),
                "Auxiliary result drifted")
        reported=float(probe["overlap_ms"])
        duration=1000*(float(probe["overlap_end"])-float(probe["overlap_start"]))
        require(abs(reported-duration)<.001 and
                0<reported<=min(float(probe["image_ms"]),float(probe["embedding_ms"]))+.001,
                "Inconsistent auxiliary clock")
    for probe,row in zip(probes[1:-1],rows):
        require(float(probe["overlap_ms"])+.001>=row["overlap_ms"] and
                max(float(probe["image_ms"]),float(probe["embedding_ms"]))<=row["aux_ms"]+.001,
                "Auxiliary interval does not fit in decode")


def read(directory, trials=5):
    data=json.loads((directory/"results.json").read_bytes())
    plan=json.loads((directory/"manifest.json").read_bytes())
    for key in ("protocol","files","inputs","schedule","settings","hardware","build","variant"):
        require(data[key]==plan[key],"Predeclared configuration changed at "+key)
    require(data["schedule"]==run.schedule(65536,512,[3],trials,1,bench.CASES),"Wrong primary order")
    count=len(data["schedule"])
    require(not data["errors"] and data["aux_after"] and data["monitor"]["exited"] and
            data["monitor"]["exit_code"]==0 and len(data["attempts"])==count,"Incomplete process")
    require(data["attempts"]==[json.loads(line) for line in (directory/"attempts.jsonl").read_bytes().splitlines()],
            "Incomplete attempt log")
    log=(directory/"run.log").read_text(encoding="utf-8",errors="replace")
    parts=log.split("FY_ROUND index=")
    require(len(parts)==count+1 and log.count("FY_AUX_PROBE phase=during")==count and
            "FY_AUX_PROBE phase=after" in parts[-1] and "FY_ERROR" not in log,
            "Missing model activity")
    require("embedding_dim=768" in log and "image_dim=5376" in log and
            "FY_AUX_LOAD_BEGIN projector_gpu=0 embedding_gpu=0 threads=1" in log and
            "shared_kv=1 ctx=66304 ubatch=1 device=CUDA0" in log,
            "Different projector, embedding or MTP policy")
    verify_probes(log,data["attempts"])
    hashes={}
    ids=[]
    for i,(job,row) in enumerate(zip(data["schedule"],data["attempts"])):
        require(row["valid"] and all(row[k]==v for k,v in job.items()),"Invalid attempt")
        require(parts[i+1].startswith(f"{i} initial_depth=0 n=65536 outputs=512 draft=3\n"),
                "Incorrect round settings")
        logpart=parts[0]+"FY_ROUND index="+parts[i+1]
        run.verify_log(logpart,i,job,data["variant"])
        positions=[int(line.partition("=")[2]) for line in parts[i+1].splitlines()
                   if line.startswith("FY_PREFILL position=")]
        require(positions==list(range(4096,65537,4096)),"Incomplete prefill sequence")
        rec=json.loads((directory/f"raw-{i:02d}.json").read_bytes())
        require(abs(rec["ttft_ms"]-rec["prefill_ms"]-rec["handoff_ms"])<.001 and rec["handoff_ms"]>=0,
                "Invalid wall-clock handoff")
        ids.append(rec["ids"])
        run.verify(rec,job,data["variant"])
        if data["variant"]=="zen":
            # 60 layers with three host FFN matrices each, then the tied output.
            # Width depends on the remaining budget, regardless of acceptance.
            full=sum(position<=508 for position in itertools.accumulate(rec["groups"],initial=0))
            require(rec["four_calls"]==181*full,"Incomplete four-column verification")
        require(all(row[k]==v for k,v in rec.items()),"Report differs from driver")
        key=row["name"]
        require(hashes.setdefault(key,row["output_hash"])==row["output_hash"],"Unstable outputs")
    require(run.summarise(data)==data["summary"],"Summary differs from trial rows")
    return data,ids


def minimum_vram(directory, rows):
    # Screen entire attempts, including prefill. Never select on throughput.
    parse=datetime.datetime.fromisoformat
    samples=[json.loads(line) for line in (directory/"monitor.jsonl").read_bytes().splitlines()]
    samples=[(parse(s["utc"]),s["gpus"][0]["free_mib"]) for s in samples if s.get("gpus")]
    minima=[]
    for row in rows:
        start,end=parse(row["started"]),parse(row["finished"])
        window=[m for t,m in samples if start<=t<=end]
        require(window,"No VRAM samples for attempt")
        minima.append(min(window))
    return minima


def extend(directory, primary, trials, rule, records, free):
    extra,ids=read(directory,trials)
    parse=datetime.datetime.fromisoformat
    require(parse(rule["declared"].replace("Z","+00:00"))<parse(extra["started"]),"Late selection rule")
    for key in ("variant","protocol","settings","files","inputs","build"):
        require(primary[key]==extra[key],"Supplement changed "+key)
    require(run.split.machine_key(primary["hardware"])==run.split.machine_key(extra["hardware"]),
            "Supplement hardware changed")
    for row,tokens in zip(extra["attempts"],ids):
        first,original=records[bench.CASES.index(row["name"])]
        require(tokens==original and row["groups"]==first["groups"],"Session replay differs from original")
        records.append((row,tokens))
    free.extend(minimum_vram(directory,extra["attempts"]))
    return extra["monitor"]


def compare(stock,candidate,supplement=None,selection=None,extra_candidate=None):
    require(bool(supplement)==bool(selection) and (not extra_candidate or selection),
            "Provide a selection rule and supplementary stock results together")
    a,left=read(stock)
    b,right=read(candidate)
    require(a["variant"]=="stock" and b["variant"] in ("fork","zen"),"Wrong engine pair")
    require(b["reference_sha256"]==bench.digest(stock/"results.json"),"Stock report mismatch")
    for key in ("protocol","schedule","settings","files","inputs"):
        require(a[key]==b[key],"Pair differs at "+key)
    for key in ("revision","compiler","sources"):
        require(a["build"][key]==b["build"][key],"Different driver "+key)
    require(b["build"]["flags"]==a["build"]["flags"]+["-DFY_FORK"],"Unexpected driver flags")
    require(run.split.machine_key(a["hardware"])==run.split.machine_key(b["hardware"]),"Hardware changed")
    require(set(a["build"]["dlls"])==set(b["build"]["dlls"]),"Different runtime file list")
    changed=[key for key,value in a["build"]["dlls"].items() if b["build"]["dlls"].get(key)!=value]
    require(set(changed)==({"llama.dll","ggml-cpu.dll"} if b["variant"]=="zen" else {"llama.dll"}),
            "Unexpected runtime change")
    stock_rows=list(zip(a["attempts"],left))
    candidate_rows=list(zip(b["attempts"],right))
    adjusted=None
    if supplement:
        rule=json.loads(selection.read_bytes())
        require(rule["floor_mib"]==900 and rule["additional_stock_rounds"]==2,"Wrong selection plan")
        free=minimum_vram(stock,a["attempts"])
        free_b=minimum_vram(candidate,b["attempts"])
        adjusted=dict(rule=rule,stock_mib=free,candidate_mib=free_b,
                      supplement_sha256=bench.digest(supplement/"results.json"),
                      supplement_monitor=extend(supplement,a,2,rule,stock_rows,free))
        if extra_candidate:
            adjusted["candidate_supplement_sha256"]=bench.digest(extra_candidate/"results.json")
            adjusted["candidate_supplement_monitor"]=extend(extra_candidate,b,1,rule,candidate_rows,free_b)
        for rows,memory,key in [(stock_rows,free,"excluded"),(candidate_rows,free_b,"excluded_candidate")]:
            adjusted[key]=[i for i,(trial,_) in enumerate(rows)
                           if not trial["warmup"] and memory[i]<rule["floor_mib"]]
    summary=[]
    lookups=[]
    for name in bench.CASES:
        idx=[i for i,j in enumerate(a["schedule"]) if j["name"]==name and not j["warmup"]]
        require(all(b["attempts"][i]["matched"]==(left[i]==right[i]) for i in idx),"Misreported parity")
        row=dict(name=name)
        pairs={}
        for key,records,exclusion in [("stock",stock_rows,"excluded"),("candidate",candidate_rows,"excluded_candidate")]:
            eligible=idx
            if adjusted:
                row["original_"+key+"_median"]=statistics.median(records[i][0]["rate"] for i in idx)
                eligible=[i for i,(trial,_) in enumerate(records) if trial["name"]==name
                          and not trial["warmup"] and i not in adjusted[exclusion]]
                require(len(eligible)>=5,"Insufficient uncontended trials for "+key+" "+name)
                row[key+"_indices"]=eligible[:5]
                row["unused_"+key+"_indices"]=eligible[5:]
            pairs[key]=[records[i] for i in eligible[:5]]
            group=[r for r,_ in pairs[key]]
            def med(field):
                return statistics.median(r[field] for r in group)
            gaps=[gap for r in group for gap in r["gaps_ms"]]
            numerator=sum(r["accepted"] for r in group)
            denominator=sum(r["proposed"] for r in group)
            row[key]=dict(output_hash=group[0]["output_hash"],
                          rates=[r["rate"] for r in group],median=med("rate"),p50_ms=bench.quantile(gaps,.5),
                          p95_ms=bench.quantile(gaps,.95),max_ms=max(gaps),prefill_s=med("prefill_ms")/1000,
                          ttft_s=med("ttft_ms")/1000,decode_s=med("seconds"),verify_s=med("verify_s"),
                          draft_s=med("draft_s"),aux_s=med("aux_ms")/1000,min_overlap_ms=min(r["overlap_ms"] for r in group),
                          accepted=numerator,proposed=denominator,acceptance=numerator/denominator,
                          cycles=sum(r["cycles"] for r in group),rollbacks=sum(r["rollbacks"] for r in group),
                          kernel_calls=sum(r["four_calls"] for r in group),handoff_ms=med("handoff_ms"),
                          peak_rss_bytes=max(r.get("peak_rss_bytes",0) for r in group),
                          effective_tokens_per_cycle=2560/sum(r["cycles"] for r in group),
                          remaining_ms=max(0,1000/med("rate")-1000/30))
        paired=list(zip(pairs["stock"],pairs["candidate"]))
        ids=[(s,t) for (_,s),(_,t) in paired]
        if name=="retrieval":
            lookups=ids
        row["matched"]=sum(s==t for s,t in ids)
        row["first_different_index"]=next((k for s,t in ids for k,(u,v) in enumerate(zip(s,t)) if u!=v),None)
        row["identical_commit_groups"]=sum(p["groups"]==q["groups"] for (p,_),(q,_) in paired)
        row["output_parity"]=row["matched"]==row["identical_commit_groups"]==5
        row["speedup"]=row["candidate"]["median"]/row["stock"]["median"] if row["output_parity"] else None
        row["baseline_parity"]=row["output_parity"] and row["speedup"]>=1
        summary.append(row)
    result=dict(protocol=a["protocol"],files=a["files"],inputs=a["inputs"],settings=a["settings"],
                changed_dlls=changed,results=summary,matched_with_warmups=sum(s==t for s,t in zip(left,right)),
                pairs=15,matched=sum(g["matched"] for g in summary),outputs_per_engine=15*512,
                output_parity=all(r["output_parity"] for r in summary),
                baseline_parity=all(r["baseline_parity"] for r in summary),
                candidate_gate="FAIL" if any(r["candidate"]["median"]<30 for r in summary) else "UNVERIFIED")
    for key,data,folder in [("stock",a,stock),("candidate",b,candidate)]:
        readings=data["monitor"]
        gpu,=readings["gpus"].values()
        result[key]=dict(build=data["build"],sha256=bench.digest(folder/"results.json"),
                         peak_process_bytes=readings["memory"]["peak_working_set_bytes"]["max"],
                         free_ram_min_bytes=readings["memory"]["ram_available_bytes"]["min"],
                         free_gpu_min_mib=gpu["free_mib"]["min"],samples=readings["samples"])
    if adjusted:
        result["selection"]=adjusted
    return result,lookups


def desktop_report(data):
    labels={"stock":"llama.cpp + MTP","candidate":"Fyodor + MTP"}
    rows=[]
    for row in data["results"]:
        for key,label in labels.items():
            run_data=row[key]
            missed=run_data["median"]<30
            rows.append(dict(config=label,workload=row["name"],size=65536,trials=len(run_data["rates"]),
                             median=run_data["median"],p95_ms=run_data["p95_ms"],
                             peak_rss_bytes=run_data["peak_rss_bytes"],status="FAIL" if missed else "UNVERIFIED",
                             reason="Median below 30 tok/s" if missed else ""))
    return dict(model=data["files"]["target"]["name"],mode="hardware",protocol=data["protocol"],
                configs={label:dict(kv="f16") for label in labels.values()},summary=rows,
                blockers=[] if data["baseline_parity"] else ["Baseline parity failed."],
                baseline_parity=data["baseline_parity"],screened="selection" in data)


def verify_files(root,models,data):
    for role,name in inputs.FILES.items():
        require(inputs.inspect(models/name)==data["files"][role],"Model changed during benchmark")
    for key in ("stock","candidate"):
        build=data[key]["build"]
        folder=root/"parity"/build["engine"]
        require(json.loads((folder/"build.json").read_bytes())==build,"Staged manifest changed")
        require(bench.digest(folder/"parity.exe")==build["executable"],"Staged driver changed")
        for name,sha in build["dlls"].items():
            require(bench.digest(folder/name)==sha,"Staged library changed at "+name)
        for name,sha in build["sources"].items():
            require(bench.digest(bench.ROOT/"integration/llama"/name)==sha,"Driver source changed at "+name)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","stock","candidate","suite","models","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--extra-stock",type=Path)
    p.add_argument("--extra-candidate",type=Path)
    p.add_argument("--selection",type=Path)
    p.add_argument("--desktop",type=Path,help="Write a compact import for the desktop benchmark view")
    p.add_argument("--original-out",type=Path,help="Also save the unscreened primary comparison")
    args=p.parse_args()
    for directory in (args.stock,args.candidate,args.extra_stock,args.extra_candidate):
        if directory:
            trace=run.monitor_split.summary(directory/"monitor.jsonl")
            require(trace==json.loads((directory/"results.json").read_bytes())["monitor"] and
                    trace["gpu_missing_samples"]==0,"Missing or inconsistent device samples")
    data,lookups=compare(args.stock,args.candidate,args.extra_stock,args.selection,args.extra_candidate)
    reports=[(args.out,data,lookups)]
    if args.original_out:
        reports.append((args.original_out,*compare(args.stock,args.candidate)))
    verify_files(args.root,args.models,data)
    vocab=suite.Vocab(args.root,args.models/inputs.FILES["target"])
    try:
        prompts={case:bench.workload(args.suite,case,65536) for case in bench.CASES}
        for name,text in prompts.items():
            ids=vocab.tokenize(text,True)
            require(len(ids)==65536 and bench.ids_hash(ids)==data["inputs"][name],
                    "Different workload at "+name)
        for path,report,pairs in reports:
            for i,key in enumerate(("stock","candidate")):
                report[key]["lookup"]=audit_split.score_lookup(vocab,prompts["retrieval"],[pair[i] for pair in pairs])
            bench.save(path,report)
    finally:
        vocab.close()
    if args.desktop:
        bench.save(args.desktop,desktop_report(data))
    print("Verified pairs",data["matched"],"/",data["pairs"])
    print("Output parity",data["output_parity"],"baseline parity",data["baseline_parity"])
    for row in data["results"]:
        print(row["name"],row["stock"]["median"],row["candidate"]["median"],row["speedup"])
    if not data["baseline_parity"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
