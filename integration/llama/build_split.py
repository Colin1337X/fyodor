"""Link the Windows split driver to a separately built CUDA llama.cpp library."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parents[2]


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            sha.update(block)
    return sha.hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--engine", choices=("fork", "b10809", "stock"), default="fork")
    cli.add_argument("--bin", type=Path, help="Directory containing matching llama.dll and ggml libraries")
    cli.add_argument("--source", type=Path, help="Matching llama.cpp source with headers")
    args = cli.parse_args()
    root, engine = args.root.resolve(), args.engine
    if os.name != "nt":
        cli.error("This build helper uses the Windows DLLs and MinGW compiler")
    paths = json.loads((root/"integration.json").read_text(encoding="utf-8"))
    if engine == "b10809":
        src = args.source or HERE/".tools/reference-llama-b10809"
        lib = args.bin or HERE/".tools/llama-b10809-cuda"
    else:
        src = args.source or Path(paths["fork" if engine=="fork" else "control"])
        lib = args.bin or root/("cuda-"+engine+"-build")/"build/bin"
    src, lib = src.resolve(), lib.resolve()
    pin = json.loads((HERE/"integration/llama/manifest.json").read_text())
    if engine != "b10809":
        if subprocess.check_output(["git","-C",src,"rev-parse","HEAD"],text=True).strip()!=pin["base"]:
            cli.error("Unexpected source revision")
        subprocess.run([os.sys.executable,"-B",HERE/"scripts/bootstrap_decode.py","--check",
                        "--root",root,"--control",paths["control"]],check=True)
    for dep in ("llama.dll","ggml.dll","ggml-base.dll","ggml-cuda.dll"):
        if not (lib/dep).is_file():
            cli.error(f"Missing {lib/dep}")
    out = root/"split"/engine
    out.mkdir(parents=True,exist_ok=True)
    kit = HERE/".tools/w64devkit/bin"
    if kit.is_dir():
        os.environ["PATH"] = str(kit)+os.pathsep+os.environ["PATH"]
    source = HERE/"backend/core/decode_trial.c"
    driver = out/"fyodor-split.exe"
    flags = ["-std=c23","-Wall","-Wextra","-Werror","-O3","-municode","-DFY_LLAMA",
             "-DFY_SPLIT","-DLLAMA_SHARED","-DGGML_SHARED"]
    if engine == "b10809":
        flags.append("-DFY_LLAMA_10809")
    elif engine == "fork":
        flags.append("-DFY_FORK")
    subprocess.run(["gcc",*flags,"-I"+str(src/"include"),"-I"+str(src/"ggml/include"),
                    "-I"+str(HERE/"backend/decode"),source,lib/"llama.dll",lib/"ggml.dll",
                    lib/"ggml-base.dll","-o",driver],check=True)
    record = dict(engine=engine,library_dir=str(lib),flags=flags,driver_sha256=digest(driver),
                  source_sha256=digest(source),integration=pin if engine!="b10809" else None,
                  libraries={f.name:digest(f) for f in sorted(lib.glob("*.dll"))
                             if f.name.startswith(("llama.","ggml","cublas","cudart","libomp"))})
    (out/"driver.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    print(driver)


if __name__=="__main__":
    main()
