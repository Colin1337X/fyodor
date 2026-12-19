"""Freeze four local GGUFs and verify held-out prompts with three pinned tokenizers."""
import argparse
import json
from pathlib import Path
import struct

import qualify_decode as bench

BASENAME = "Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced"
FILES = dict(target=BASENAME+"-Q4_K_M.gguf", projector="mmproj-"+BASENAME+"-BF16.gguf",
             mtp="mtp-gemma-4-31B-it.gguf", embedding="nomic-embed-text-v2-moe-q8_0.gguf")


def inspect(path):
    before=path.stat()
    sha=bench.digest(path)
    after=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise ValueError("Model changed while hashing")
    return dict(name=path.name,sha256=sha,size=after.st_size,modified=after.st_mtime_ns)


def prepare(root, models, suite, out):
    out.mkdir(exist_ok=False,parents=True)
    manifest=json.loads((suite/"manifest.json").read_bytes())["cases"]
    files={}
    for role,name in FILES.items():
        item=inspect(models/name)
        files[role]=item
        print(role,item["size"],item["sha256"],flush=True)
    if files["target"]["sha256"]!=bench.OWNER:
        raise ValueError("Unknown 31B target")
    model=models/FILES["target"]
    encoders=[root/p/("fyodor-trial"+bench.EXE) for p in ("stock/bin","fork/bin","c23")]
    inputs={}
    for n in (512,65536):
        for name in bench.CASES:
            key=f"{name}-{n}"
            text=bench.workload(suite,name,n)
            ids=bench.encode(encoders[0],model,text)
            if (len(ids)!=n or any(t not in range(262144) for t in ids) or
                bench.ids_hash(ids)!=manifest[key+".txt"]["ids_sha256"] or
                any(bench.encode(exe,model,text)!=ids for exe in encoders[1:])):
                raise ValueError("Tokenizer disagreement at "+key)
            (out/(key+".bin")).write_bytes(struct.pack("<"+"I"*len(ids),*ids))
            inputs[key]=dict(sha256=bench.ids_hash(ids),count=n)
            print(key,inputs[key]["sha256"],flush=True)
    bench.save(out/"manifest.json",dict(files=files,inputs=inputs,
               integration=json.loads((bench.ROOT/"integration/llama/manifest.json").read_bytes())))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","models","suite","out"):
        p.add_argument("--"+k,required=True,type=Path)
    a=p.parse_args()
    prepare(a.root,a.models,a.suite,a.out)
