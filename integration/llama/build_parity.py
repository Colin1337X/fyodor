"""Build the same benchmark harness against clean upstream and Fyodor Windows DLLs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

here=Path(__file__).resolve().parent
repo=here.parents[1]
sources=("parity_driver.cpp","mtp_greedy.h","parity_aux.h")
def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def build(root,variant):
    fork=variant!="stock"
    info=json.loads((root/"integration.json").read_bytes())
    src=Path(info["fork" if fork else "control"])
    pin=json.loads((here/"manifest.json").read_bytes())
    for k,v in pin.items():
        if info[k]!=v:
            raise ValueError("Incorrect checkout "+k)
    subprocess.run([os.sys.executable,"-B",repo/"scripts/bootstrap_decode.py","--check",
                    "--root",root,"--control",info["control"]],check=True)
    stock=root/"cuda-stock-build/build/bin"
    lib=root/"cuda-fork-build/build/bin" if fork else stock
    out=root/"parity"/variant
    out.mkdir(parents=True,exist_ok=True)
    kit=repo/".tools/w64devkit/bin"
    if kit.is_dir():
        os.environ["PATH"]=str(kit)+os.pathsep+os.environ["PATH"]
    inputs={name:sha(here/name) for name in sources}
    dlls={}
    for name in ("llama.dll","mtmd.dll","ggml.dll","ggml-base.dll","ggml-cpu.dll","ggml-cuda.dll",
                 "cudart64_13.dll","cublas64_13.dll","cublasLt64_13.dll"):
        source=(stock if name=="mtmd.dll" else lib)/name
        if variant=="zen" and name=="ggml-cpu.dll":
            source=root/"cuda-zen-build/build/bin"/name
        if name!="llama.dll" and not (variant=="zen" and name=="ggml-cpu.dll"):
            if name!="mtmd.dll" and sha(stock/name)!=sha(lib/name):
                raise ValueError("Unequal shared runtime: "+name)
            source=stock/name
        key=sha(source)
        dest=out/name
        if not dest.is_file() or sha(dest)!=key:
            shutil.copyfile(source,dest)
        if sha(dest)!=key:
            raise ValueError("Runtime copy mismatch")
        dlls[name]=key
    flags=["-std=c++17","-Wall","-Wextra","-Werror","-O3","-static","-municode",
           "-DLLAMA_SHARED","-DGGML_SHARED","-DMTMD_SHARED"]
    if fork:
        flags.append("-DFY_FORK")
    exe=out/"parity.exe"
    subprocess.run(["g++",*flags,*["-I"+str(path) for path in (src/"include",src/"ggml/include",
                    src/"tools/mtmd",repo/"backend/decode")],here/sources[0],
                    out/"mtmd.dll",out/"llama.dll",out/"ggml.dll",out/"ggml-base.dll","-o",exe],check=True)
    record=dict(engine=variant,revision=pin["base"],patch=pin["fork_patch_sha256"] if fork else None,
                executable=sha(exe),sources=inputs,dlls=dlls,flags=flags,
                compiler=subprocess.check_output(["g++","--version"],text=True).splitlines()[0])
    (out/"build.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    print(exe,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("engines",choices=("stock","fork","zen"),nargs="+")
    a=p.parse_args()
    for engine in a.engines:
        build(a.root.resolve(),engine)
