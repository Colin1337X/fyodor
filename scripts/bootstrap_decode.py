"""Create a local pinned fork and stock worktree, or verify and reuse them.

Python 3.11+, Git, CMake 3.25+, GCC and G++ (w64devkit on Windows).
No model fetches, remote writes, resets or unrequested merges.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parents[1]
PIN = HERE / "integration/llama"
PATCH = PIN / "fyodor.patch"
MANIFEST = json.loads((PIN/"manifest.json").read_text())
BASE = MANIFEST["base"]
WINDOWS = os.name=="nt"


def run(*args, **opts):
    subprocess.run(args, check=True, **opts)


def git(folder, *args):
    return subprocess.check_output(["git","-C",folder,*args],text=True).strip()


def trees(root, stock, check=False):
    fork = root / "llama-fyodor"
    if hashlib.sha256(PATCH.read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=MANIFEST["fork_patch_sha256"]:
        raise SystemExit("Patch checksum mismatch")
    if check and (not fork.exists() or not stock.exists() or not git(fork,"status","--porcelain")):
        raise SystemExit("Missing patched fork or control. Run bootstrap_decode.py without --check first.")
    if not fork.exists():
        run("git","clone","--filter=blob:none","--no-checkout",MANIFEST["upstream"],fork)
        git(fork,"switch","-c",MANIFEST["fork_branch"],BASE)
    if git(fork,"rev-parse","HEAD")!=BASE or git(fork,"rev-parse","--is-shallow-repository")!="false":
        raise SystemExit("Expected a full history checkout at the pinned base. Use a fresh --root.")
    if not stock.exists():
        stock.parent.mkdir(parents=True,exist_ok=True)
        git(fork,"worktree","add","--detach",stock,BASE)
    if git(stock,"rev-parse","HEAD")!=BASE or git(stock,"status","--porcelain"):
        raise SystemExit("Control must be a clean checkout of the pinned SHA")
    if not git(fork,"status","--porcelain"):
        git(fork,"apply","--check",PATCH)
        git(fork,"apply",PATCH)
    # Compare all dirty files with the expected patched index. Seed from a
    # copy of the real index to preserve stat data for unchanged source files.
    git(fork,"apply","--reverse","--check",PATCH)
    if git(fork,"diff","--cached","--name-only"):
        raise SystemExit("Refusing a fork with staged changes. Use a fresh --root.")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ,GIT_INDEX_FILE=str(Path(tmp)/"index"))
        shutil.copyfile(git(fork,"rev-parse","--path-format=absolute","--git-path","index"),env["GIT_INDEX_FILE"])
        run("git","-C",fork,"apply","--cached",PATCH,env=env)
        run("git","-C",fork,"diff","--exit-code","--quiet",env=env)
        if subprocess.check_output(["git","-C",fork,"ls-files","-o","--exclude-standard"],env=env):
            raise SystemExit("Unexpected untracked files in the fork. Use a fresh --root.")
    return fork


def build(src, out, jobs, flags, *targets):
    generator = "MinGW Makefiles" if WINDOWS else "Unix Makefiles"
    run("cmake","-S",src,"-B",out,"-G",generator,"-DCMAKE_BUILD_TYPE=Release",*flags)
    run("cmake","--build",out,"--parallel",str(jobs),"--target",*targets)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--control",type=Path,default=Path.home()/".codex/worktrees/fyodor-control/llama.cpp")
    cli.add_argument("--jobs",type=int,choices=range(1,33),default=4)
    cli.add_argument("--check",action="store_true",help="Verify existing source trees only")
    cli.add_argument("--cuda", action="store_true",help="Also build the independent native CUDA provider")
    args = cli.parse_args()
    root, control = args.root.resolve(), args.control.resolve()
    root.mkdir(parents=True,exist_ok=True)
    kit = HERE/".tools/w64devkit/bin"
    if WINDOWS and kit.is_dir():
        os.environ["PATH"] = str(kit)+os.pathsep+os.environ["PATH"]
    fork = trees(root,control,args.check)
    if args.check:
        print("Source pair verified", BASE)
        return
    if not shutil.which("gcc") or not shutil.which("g++"):
        raise SystemExit("Select the GCC/G++ toolchain for the matched build")
    os.environ.update(CC="gcc", CXX="g++")
    flags = ["-DNYA_C_STANDARD=23","-DNYA_WARNINGS_AS_ERRORS=ON"]
    native = ["fyodor-backend","fyodor-train","fyodor-plan","fyodor-trial","fyodor-bench"]
    build(HERE,root/"c23",args.jobs,[*flags,"-DNYA_ENABLE_CUDA=OFF"],*native)
    if args.cuda:
        cuda = [*flags,"-DNYA_ENABLE_CUDA=ON"]
        for var in ("NYA_CUDA_INCLUDE_DIR","NYA_NVRTC_INCLUDE_DIR","NYA_CUDA_NVRTC_LIBRARY"):
            if os.getenv(var):
                cuda.append(f"-D{var}={os.environ[var]}")
        build(HERE,root/"cuda23",args.jobs,cuda,*native)
        if "NYA_ENABLE_CUDA" not in (root/"cuda23/backend/CMakeFiles/nya-engine.dir/flags.make").read_text():
            raise SystemExit("CUDA SDK headers missing. Native CPU build remains usable.")
    shared = ["-DLLAMA_BUILD_COMMON=OFF","-DLLAMA_BUILD_TESTS=OFF","-DLLAMA_BUILD_TOOLS=OFF",
              "-DLLAMA_BUILD_EXAMPLES=OFF","-DLLAMA_BUILD_SERVER=OFF","-DGGML_OPENMP=OFF",
              "-DGGML_NATIVE=OFF","-DGGML_AVX2=ON","-DBUILD_SHARED_LIBS=ON"]
    for kind,src in (("stock",control),("fork",fork)):
        out = root/kind
        options = [*shared]
        if kind=="fork":
            options.append("-DLLAMA_FYODOR_DECODE="+str(HERE/"backend/decode"))
        build(src,out,args.jobs,options,"llama")
        driver = out/"bin"/("fyodor-trial.exe" if WINDOWS else "fyodor-trial")
        link = ["-L"+str(out/"src"),"-lllama"] if WINDOWS else [
            "-L"+str(out/"bin"),"-lllama","-Wl,-rpath,"+str(out/"bin")]
        run("gcc","-std=c23","-Wall","-Wextra","-Werror","-O3","-DFY_LLAMA","-DLLAMA_SHARED",
            *(["-municode"] if WINDOWS else ["-D_POSIX_C_SOURCE=200809L"]),
            *(["-DFY_FORK"] if kind=="fork" else []),
            "-I"+str(src/"include"),"-I"+str(src/"ggml/include"),HERE/"backend/core/decode_trial.c",
            *link,"-o",driver)
    record = dict(MANIFEST,control=str(control),fork=str(fork),fyodor_checkout=git(HERE,"rev-parse","HEAD"),
                  compiler=subprocess.check_output(["gcc","--version"],text=True).splitlines()[0],
                  shared_flags=shared,
                  shared_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted((HERE/"backend/decode").iterdir()) if p.is_file()})
    (root/"integration.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
