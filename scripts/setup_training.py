"""Install the optional CPU trainers into a private environment beside fyodor-train."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import venv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin", type=Path, required=True, help="Directory containing the native trainer")
    p.add_argument("--providers", nargs="+", choices=("pytorch", "tensorflow"), default=["pytorch", "tensorflow"])
    p.add_argument("--resume", action="store_true", help="Reuse this installation's existing virtual environment")
    args = p.parse_args()
    if sys.version_info[:2] not in ((3,10),(3,11),(3,12)):
        p.error("Use Python 3.10, 3.11 or 3.12 for the pinned CPU wheels.")
    root = args.bin.resolve()
    scripts = root/"training"
    env = scripts/"venv"
    python = env/("Scripts/python.exe" if os.name=="nt" else "bin/python")
    if env.exists() and not (args.resume and (env/"pyvenv.cfg").is_file()):
        p.error("This environment already exists. Use --resume to install there.")
    source = Path(__file__).resolve().parents[1]/"backend/training"
    scripts.mkdir(parents=True,exist_ok=True)
    for script in ("runner.py","torch_backend.py","tensorflow_backend.py","qlora.py","qlora_cuda.py"):
        if (scripts/script).resolve() != (source/script).resolve():
            shutil.copyfile(source/script,scripts/script)
    # Keep wheel unpacking and temporary files off the system drive.
    with tempfile.TemporaryDirectory(dir=scripts) as tmp:
        os.environ.update(TEMP=tmp,TMP=tmp,TMPDIR=tmp, PIP_DISABLE_PIP_VERSION_CHECK="1",
                          PIP_NO_CACHE_DIR="1",PYTHONDONTWRITEBYTECODE="1")
        if not python.is_file():
            venv.create(env,with_pip=True)
        def install(*pkgs):
            subprocess.run([python,"-I","-m","pip","install","--only-binary=:all:","--no-cache-dir",*pkgs],check=True)
        install("pip>=24.3,<26.2")
        if "pytorch" in args.providers:
            install("torch==2.9.1","--index-url","https://download.pytorch.org/whl/cpu")
        packages=["numpy==1.26.4"]
        if "tensorflow" in args.providers:
            packages.append("tensorflow==2.20.0")
        install(*packages)
        for name in args.providers:
            module = "torch" if name=="pytorch" else "tensorflow"
            subprocess.run([python,"-I","-B","-c", f"import {module} as lib; print('{name}', lib.__version__)"],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1"),check=True)
        subprocess.run([python,"-I","-B",scripts/"runner.py","--backends"],check=True)
    print("Training interpreter",python)


if __name__=="__main__":
    main()
