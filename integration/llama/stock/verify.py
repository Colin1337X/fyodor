"""Offline PE verification for the pinned Windows CUDA runtime and mtmd pairing."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import subprocess

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root",type=Path,required=True)
parser.add_argument("--output",type=Path,required=True)
args=parser.parse_args()
info=json.loads((args.root/"integration.json").read_bytes())
root=args.output.resolve()
bin=root/"build/bin"
fork=args.root.resolve()/"cuda-fork-build/build/bin"
source=Path(info["control"])
repo=Path(info["fork"])
if not __debug__:
    raise RuntimeError("This checker requires Python assertions")

def git(work,*args):
    return subprocess.check_output(["git","-C",work,*args],text=True).strip()
def digest(f):
    with f.open('rb') as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()
def dump(f,mode):
    result=subprocess.check_output(["dumpbin.exe","/nologo","/"+mode,f],text=True,errors="replace")
    if f.parent==bin:
        (root/f"{f.name}.{mode}").write_text(result)
    return result
def names(f):
    out=dump(f,"exports")
    return set(re.findall(r"^\s+\d+\s+[0-9A-F]+\s+[0-9A-F]{8}\s+(\S+)",out,re.M))
def imports(f):
    ans={}
    mod=None
    for line in dump(f,"imports").splitlines():
        match=re.fullmatch(r'    (.+?\.dll)',line,re.I)
        if match:
            mod=match[1].lower()
            ans.setdefault(mod,set())
        elif mod:
            match=re.fullmatch(r'\s{6,}[A-F0-9]+\s+(\S+)',line)
            if match:
                ans[mod].add(match[1])
    return ans

sha=git(source,"rev-parse","HEAD")
assert not git(source,"status","--porcelain")
assert sha==git(repo,"rev-parse","HEAD")=="0c4e8c850d34eaa7e6db4760ed764a3ade667f28"
assert git(source,"rev-parse","HEAD:ggml")==git(repo,"rev-parse","HEAD:ggml")
assert not git(repo,"status","--porcelain","--","ggml")
files={f.name.lower():f for f in bin.glob("*.dll")}
assert {"llama.dll","mtmd.dll","ggml.dll","ggml-base.dll","ggml-cpu.dll","ggml-cuda.dll",
        "cublas64_13.dll","cublaslt64_13.dll","cudart64_13.dll"}<=files.keys()
exports={n:names(f) for n,f in files.items()}
assert {"llama_model_load_from_file","llama_decode","llama_get_embeddings_nextn_ith","llama_memory_seq_rm"}<=exports["llama.dll"]
assert {"mtmd_init_from_file","mtmd_support_vision","mtmd_free"}<=exports["mtmd.dll"]
assert not any("fyodor" in k.lower() for k in exports["llama.dll"])
fork_exports=names(fork/"llama.dll")
assert fork_exports >= exports["llama.dll"], (exports["llama.dll"]-fork_exports)
print("Unmodified stock C/C++ exports:",len(exports["llama.dll"]))
print("Additional fork exports:",sorted(fork_exports-exports["llama.dll"]))
linked=0
hashes={}
for n,f in sorted(files.items()):
    hashes[f.name]=digest(f)
    if n.startswith(("ggml","cublas","cudart")):
        assert hashes[f.name]==digest(fork/f.name),f.name
    for lib,syms in imports(f).items():
        if lib not in files: continue
        assert syms and syms<=exports[lib],(f,lib,syms-exports[lib])
        print(f"{n} imports {len(syms)} symbols from {lib}")
        if lib=="llama.dll":
            assert syms<=fork_exports
        linked+=len(syms)
print(f"Validated {linked} local imports")
print("All stock dependencies match cached GGML and NVIDIA DLLs byte for byte.")
result=dict(source=sha,ggml=git(source,"rev-parse","HEAD:ggml"),hashes=hashes,
            stock_exports=len(exports["llama.dll"]),mtmd_exports=len(exports["mtmd.dll"]),
            local_imports=linked,extra_fork_exports=sorted(fork_exports-exports["llama.dll"]))
(root/"verified.json").write_text(json.dumps(result,indent=2)+"\n")
