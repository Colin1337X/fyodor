"""Check saved 64K hardware trials without another generation run."""
import argparse
import json
from pathlib import Path
import re
import statistics

import prepare_decode_suite as suite
import run_split as split


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(directory):
    data=json.loads((directory/"results.json").read_bytes())
    require(data["mode"]=="hardware" and data["scope"]=="primary" and
            data["protocol"]=="split-64k-v1" and data["outputs"]==512 and
            data["repetitions"]==5 and not data["blockers"], "Incomplete primary run")
    require(data["monitor"]["exited"] and data["monitor"]["exit_code"]==0,"Driver exit unconfirmed")
    rows=[json.loads(item) for item in (directory/"attempts.jsonl").read_bytes().splitlines()]
    require(rows==data["attempts"] and [[r["round"],r["name"]] for r in rows]==data["schedule"],
            "Attempt order disagrees with the report")
    require([(r["round"],r["name"]) for r in rows if not r["warmup"]]==
            split.schedule(split.bench.CASES,0,5),"Expected all 15 measured trials")
    sessions=data.get("previous_sessions",[])
    starts=[0]
    for session in sessions:
        starts.append(starts[-1]+session["completed"])
    cfg,=data["configs"].values()
    hashes={}
    retrieval=[]
    for n,start in enumerate(starts):
        end=starts[n+1] if n<len(sessions) else len(rows)
        part=rows[start:end]
        require([r["name"] for r in part if r["warmup"]]==list(split.bench.CASES),
                "Expected one set of warmups per process")
        log=directory/(f"session-{n}.log" if n<len(sessions) else "run.log")
        with log.open(encoding="utf-8",errors="replace") as stream:
            head=stream.read(131072)
            stream.seek(0)
            markers=[line.strip() for line in stream if line.startswith(("FY_ROUND","FY_DECODE"))]
        for k,row in enumerate(part):
            require(row["valid"] and row["warmup"]==(row["round"]<0) and row["size"]==split.DEPTH,
                    "Unusable trial")
            require(markers[2*k]==f"FY_ROUND index={k} initial_depth=0" and
                    re.fullmatch(r"FY_DECODE depth=65536 prefill=[0-9.]+ output=512",markers[2*k+1]),
                    "Unexpected reset or decode depth")
            raw=json.loads((directory/f"driver-{start+k:02d}.json").read_bytes())
            if row["name"]=="retrieval" and not row["warmup"]:
                retrieval.append(raw["ids"])
            split.validate(raw,cfg,head,data["placement"])
            require(all(row.get(key)==v for key,v in raw.items()),"Raw record disagrees with report")
            require(hashes.setdefault(row["name"],raw["output_hash"])==raw["output_hash"],
                    "Repeated generation disagrees")
    for summary in data["summary"]:
        group=[r for r in rows if r["name"]==summary["workload"] and not r["warmup"]]
        require(summary["trials"]==len(group)==5 and summary["median"]==
                statistics.median(512/r["seconds"] for r in group),"Incorrect workload median")
    result=dict(model_sha256=data["model_sha256"],driver_sha256=data["build"]["driver_sha256"],
                measured=15,warmups=len(rows)-15,measured_tokens=15*512,output_sha256=hashes,
                sessions=len(starts),summary=data["summary"])
    return result,retrieval


def score_lookup(vocab, source, sequences):
    # Stop at the first turn boundary. Fixed-length benchmark output after
    # that point must not turn an initially incorrect response into a hit.
    target,=re.findall(r"Orchid-65536 inventory code: ([a-f0-9]{12})",source)
    exact=found=0
    for ids in sequences:
        text=re.split(r"<turn\|>|<eos>",vocab.decode(ids),maxsplit=1)[0]
        answer=text.rsplit("<channel|>",1)[-1].strip()
        exact+=answer==target
        found+=target in answer
    return dict(queries=1,repetitions=len(sequences),target_percent=90,exact=exact,contains=found)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("run","root","model","suite"):
        parser.add_argument("--"+arg,type=Path,required=True)
    args=parser.parse_args()
    result,ids=audit(args.run)
    require(split.bench.digest(args.model)==result["model_sha256"],"Wrong model")
    vocab=suite.Vocab(args.root,args.model)
    try:
        prompt=split.bench.workload(args.suite,"retrieval",split.DEPTH)
        saved=json.loads((args.run/"manifest.json").read_bytes())
        key,=[i["ids"] for i in saved["inputs"] if i["name"]=="retrieval"]
        require(split.bench.ids_hash(vocab.tokenize(prompt,True))==key,"Wrong retrieval input")
        result["lookup"]=score_lookup(vocab,prompt,ids)
    finally:
        vocab.close()
    split.bench.save(args.run/"audit.json",result)
    print(json.dumps(result,indent=2))
