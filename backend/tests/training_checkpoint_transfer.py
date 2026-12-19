"""Resume CUDA-trained DPO adapters on each CPU runtime and compare the next update."""
import argparse
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from training_benchmark_parity import rows


def transfer(trainer, root, source):
    outcomes = []
    for target in ("pytorch","tensorflow"):
        with TemporaryDirectory(dir=root) as path:
            temp = Path(path)
            checkpoint = root/(source+"-dpo-4")/"adam.npz"
            argv = [trainer,"--backend",target,"--mode","dpo","--base",root/"native-pretrain-0"/"model.gguf",
                    "--resume",checkpoint,"--data",root/"dpo-train.txt","--eval-data",root/"dpo-eval.txt",
                    "--eval-records","2","--output",temp/"model.gguf","--metrics",temp/"measured.csv",
                    "--compute","cpu","--seed","37","--rank","4","--context","128","--threads","1",
                    "--steps","1","--checkpoint",temp/"resume.npz"]
            subprocess.run(argv,stdout=subprocess.DEVNULL,check=True,timeout=180)
            result, = rows(temp/"measured.csv")
            previous = rows(checkpoint.with_name("steps.csv"))[-1]
            assert int(result["step"])==int(previous["step"])+1
            assert math.isclose(float(result["learning_rate"]),float(previous["learning_rate"]),rel_tol=1e-6)
            print(source,"CUDA to",target,"CPU",result["step"],result["loss"],result["validation_loss"])
            outcomes.append(result)
    for key in ("loss","validation_loss","gradient_norm"):
        assert math.isclose(*[float(r[key]) for r in outcomes],abs_tol=1e-4),key


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trainer",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--providers",choices=["pytorch","tensorflow"],nargs="+",default=["pytorch","tensorflow"])
    args = p.parse_args()
    for provider in args.providers:
        transfer(args.trainer.resolve(),args.root.resolve(),provider)
