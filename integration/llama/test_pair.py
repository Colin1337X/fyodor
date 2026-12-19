"""Run upstream ggml tests against both matched release libraries (GCC)."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    root = parser.parse_args().root.resolve()
    data = json.loads((root/"integration.json").read_text(encoding="utf-8"))
    kit = Path(__file__).resolve().parents[2]/".tools/w64devkit/bin"
    if os.name=="nt" and kit.is_dir():
        os.environ["PATH"] = str(kit)+os.pathsep+os.environ["PATH"]
    for build, repo in (("stock","control"),("fork","fork")):
        src = Path(data[repo])
        out = root/build
        windows = os.name=="nt"
        lib = out/"ggml/src" if windows else out/"bin"
        env = dict(os.environ, PATH=str(out/"bin")+os.pathsep+os.environ["PATH"])
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            for name in ("test-quantize-fns","test-rope","test-gguf"):
                exe = Path(tmp)/(name+(".exe" if windows else ""))
                print("Building",build,name,flush=True)
                subprocess.run(["g++","-O3","-std=c++17","-DGGML_SHARED","-I"+str(src/"ggml/include"),
                    src/"tests"/(name+".cpp"),"-L"+str(lib),"-lggml","-lggml-cpu","-lggml-base",
                    *([] if windows else ["-Wl,-rpath,"+str(lib)]),"-o",exe],check=True)
                subprocess.run([exe],cwd=tmp,env=env,check=True,timeout=120)
                print("Passed",build,name,flush=True)


if __name__=="__main__":
    main()
