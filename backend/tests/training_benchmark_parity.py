"""Check measured GPU trajectories and reload each exported GGUF on native CPU."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def verify(trainer, root, providers):
    settings = json.loads((root/"settings.json").read_text())
    n = settings["warmup"]+settings["measure"]
    reference = json.loads((root/"native.json").read_text())
    cases = [r["case"] for r in reference]
    assert cases==["pretrain-0","cpt-0","cpt-4","sft-0","sft-4","dpo-0","dpo-4"]
    summary = dict(settings=settings,results=[])
    for backend in providers:
        results = json.loads((root/(backend+".json")).read_text())
        assert [r["case"] for r in results]==cases
        for result in results:
            case = result["case"]
            folder = root/(backend+"-"+case)
            model = folder/"model.gguf"
            assert hashlib.sha256(model.read_bytes()).hexdigest()==result["export_sha256"]
            actual,expected = rows(folder/"steps.csv"),rows(root/("native-"+case)/"steps.csv")
            assert len(actual)==len(expected)==n
            delta = gradient = 0
            for a,b in zip(actual,expected):
                for field in ("step","tokens","loss_units","microbatches","eval_units","eval_tokens","compute"):
                    assert a[field]==b[field],(folder,field,a[field],b[field])
                assert a["compute"]=="cuda" and int(a["device_peak_bytes"])>0
                assert math.isclose(float(a["learning_rate"]),float(b["learning_rate"]),rel_tol=1e-6)
                delta = max(delta,abs(float(a["loss"])-float(b["loss"])))
                gradient = max(gradient,abs(float(a["gradient_norm"])-float(b["gradient_norm"])))
            difference = abs(float(actual[-1]["validation_loss"])-float(expected[-1]["validation_loss"]))
            assert max(delta,difference)<1e-4 and gradient<1e-3,(backend,case,delta,difference,gradient)
            # Re-evaluate a common text corpus independently of the original
            # objective. A fresh DPO reference would trivially score log(2).
            with tempfile.TemporaryDirectory(dir=root) as temp:
                command = [trainer,"--mode","cpt","--base",model,"--data",root/"cpt-train.txt",
                           "--eval-data",root/"cpt-eval.txt","--eval-records","2","--steps","1",
                           "--rank","0","--compute","cpu","--context","128","--threads","1",
                           "--output",Path(temp)/"reloaded.gguf"]
                stdout = subprocess.check_output(command,timeout=120,text=True)
                reload_loss = float(re.search(r"eval_step=0 validation_loss=([0-9.eE+-]+)",stdout)[1])
            if backend=="native":
                reference[cases.index(case)]["reload"] = reload_loss
            assert abs(reference[cases.index(case)]["reload"]-reload_loss)<1e-4,(folder,reload_loss)
            print(backend,case,"max loss delta",f"{delta:.3g}","reload loss",reload_loss,flush=True)
            summary["results"].append(dict(result, max_training_loss_delta=delta,
                                           max_gradient_norm_delta=gradient, validation_delta=difference,
                                           cpu_reload_loss=reload_loss))
    return summary


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trainer",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--providers",nargs="+",choices=["pytorch","tensorflow"],default=["pytorch","tensorflow"])
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    report = verify(args.trainer.resolve(),args.root.resolve(),["native",*args.providers])
    if args.out:
        with args.out.open("x",encoding="utf-8") as file:
            json.dump(report,file,indent=2)
            file.write("\n")
