"""Run the public tool routes in process-isolated temporary workspaces."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def check(args,code=0,stdin=b""):
    proc=subprocess.run([exe,*args],input=stdin,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30)
    assert proc.returncode==code, (args,proc.returncode,proc.stdout,proc.stderr)
    return proc.stdout.decode("utf-8")


if __name__=="__main__":
    exe=Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as temp:
        assert "Trainer" in check(["doctor"])
        for name in ("monitor","inspect","train","chat","serve","tui","bench","plan","doctor"):
            assert name in check([name,"--help"])
        check(["doctor","extra"],2)
        check(["serve","--model","foo","--port","70000"],2)
        check(["serve","--host","0.0.0.0","--model","fake"],2)
        check(["inspect"],2)
        check(["train","--backend","unknown"],2)
        check(["train","--backend","native","--backend","native"],2)
        check(["train","--backend","native","--help"])
        assert json.loads(check(["train","--backends"]))["native"]
        assert "FYODOR" in check(["monitor","--snapshot"])
        work=["--store",str(Path(temp)/"a space 雪.db"),"--namespace","example"]
        title='TUI "quoted" 你好 \\'
        check([*work,"resource","create","note",title,"local content"])
        text=check(["tui",*work,"--plain"],stdin=b"list\nquit\n")
        assert "quoted" in text
        assert len(list(Path(temp).glob("*.db")))==1
        print("CLI help, doctor, native trainer, monitor, Unicode and argument forwarding passed")
