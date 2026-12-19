"""Assemble an unsigned Windows folder alongside the existing Fyodor distributions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

REPO = Path(__file__).resolve().parents[1]


def stage(source, folder, filename=None):
    folder.mkdir(exist_ok=True,parents=True)
    target = folder/(filename or source.name)
    shutil.copyfile(source,target)
    return target


def build_chat(root, destination):
    # Chat uses the same unmodified pinned control DLLs as the baseline.
    suite = root/"parity/stock"
    record = json.loads((suite/"build.json").read_bytes())
    control = Path(json.loads((root/"integration.json").read_bytes())["control"])
    if subprocess.check_output(["git","-C",control,"rev-parse","HEAD"],text=True).strip()!=record["revision"]:
        raise ValueError("Use the matching upstream checkout")
    for name,sha in record["dlls"].items():
        if name=="mtmd.dll":
            continue
        with (suite/name).open("rb") as file:
            if hashlib.file_digest(file,"sha256").hexdigest()!=sha:
                raise ValueError("Stock DLL mismatch at "+name)
        stage(suite/name,destination)
    stage(control/"LICENSE",destination,"llama-license.txt")
    subprocess.run([REPO/".tools/w64devkit/bin/g++.exe","-std=c++17","-Wall","-Wextra","-Werror","-O3",
                    "-static","-municode","-DLLAMA_SHARED","-DGGML_SHARED",
                    "-I"+str(control/"include"),"-I"+str(control/"ggml/include"),
                    REPO/"integration/llama/chat.cpp",destination/"llama.dll",destination/"ggml.dll",
                    destination/"ggml-base.dll","-o",destination/"fyodor-llama.exe"],check=True)


def package(root, native, out, desktop, server):
    target = out/"backend"
    target.mkdir(parents=True,exist_ok=True)
    stage(REPO/"scripts/Start-Fyodor-TUI.cmd",out)
    stage(REPO/"scripts/Start-Fyodor-CLI.cmd",out)
    stage(REPO/"scripts/Start-Fyodor-Companion.cmd",out)
    for name in ("fyodor_agent.py","fyodor_desktop_tools.py","neutrino_fyodor.py","Fyodor-Companion.ps1"):
        stage(REPO/"scripts"/name,target/"companions")
    for name in ("fyodor","fyodor-tui","fyodor-train","fyodor-train-bridge","fyodor-backend","fyodor-plan","fyodor-bench"):
        stage(native/(name+".exe"),target)
    for script in ("runner.py","tensorflow_backend.py","torch_backend.py","qlora.py","qlora_cuda.py"):
        stage(REPO/"backend/training"/script,target/"training")
    for lib in (root/"split/desktop-snow/backend").iterdir():
        if lib.suffix in {".dll",".txt"}:
            stage(lib,target)
    build_chat(root,target/"llama.cpp")
    for binary in server.iterdir():
        if binary.name.startswith("LICENSE") or binary.name in ("llama-server.exe","llama-server-impl.dll") or (
                binary.suffix==".dll" and not binary.name.endswith("-impl.dll")):
            stage(binary,target/"llama-server")
    if not (target/"llama-server/llama-server.exe").is_file():
        raise ValueError("Missing llama-server.exe")
    stage(target/"llama.cpp/llama-license.txt",target/"llama-server")
    if desktop:
        stage(desktop,out)
        for lib in (root/"split/desktop-snow/llama").iterdir():
            if lib.suffix in {".dll",".txt"}:
                stage(lib,out/"llama")
        stage(REPO/"scripts/Start-Fyodor-Split.cmd",out)
    for doc,name in (("backend/TUI.md","Terminal.md"),("backend/training/README.md","Training.md"),
                     ("backend/training/QLORA.md","QLORA.md"),("backend/training/qlora-31b.json","qlora-31b.json"),
                     ("backend/RESOURCE_CLIENT.md","Command-line.md"),("docs/agent.md","Agent.md"),
                     ("docs/neutrino.md","Neutrino.md"),("docs/sillytavern.md","SillyTavern.md"),
                     ("backend/training/BENCHMARK.md","BENCHMARK.md"),("backend/training/rtx-5060-ti.json","rtx-5060-ti.json")):
        stage(REPO/doc,out,name)
    print("Staged",target)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--desktop",type=Path)
    p.add_argument("--server",type=Path,default=REPO/".tools/llama-b10809-cuda")
    a=p.parse_args()
    os.environ["PATH"]=str(REPO/".tools/w64devkit/bin")+os.pathsep+os.environ["PATH"]
    package(a.root.resolve(),a.root.resolve()/"cuda23",a.out.resolve(),a.desktop,a.server)
