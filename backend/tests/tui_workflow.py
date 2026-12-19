"""Exercise the real TUI, shared CLI store, and safe redirected fallback."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid

tui, cli = map(lambda p: str(Path(p).resolve()), sys.argv[1:3])
with tempfile.TemporaryDirectory(prefix="fyodor-tui-") as directory:
    db = str(Path(directory) / "workspace-\u6587.db")
    base = ["--store", db, "--namespace", "test"]
    uris = sorted("fyodor://writing/notes/" + str(uuid.uuid4()) for _ in range(22))
    for index, uri in enumerate(uris):
        package = dict(schema=1, uri=uri, title=f"Note {index:02} \u6587", content="body\n\x1b]52;injected\x07", metadata={}, provenance={})
        run = subprocess.run([cli, *base, "resource", "import"], input=json.dumps(package), text=True, encoding="utf-8", capture_output=True)
        assert run.returncode == 0, run.stderr
    commands = "list\nopen 1\nback\nnext\nopen 2\n:resource list\n:resource import\n:resource export 'unterminated\n" + "x" * 9000 + "\nhelp\nquit\n"
    for options in ([], ["--plain"]):
        run = subprocess.run([tui, *base, *options], input=commands, text=True, encoding="utf-8", capture_output=True, timeout=20)
        assert run.returncode == 0, run.stderr
        assert "Note 00" in run.stdout and "Note 21" in run.stdout
        assert "\\x1b]52;injected\\x07" in run.stdout
        assert "Command exit 0" in run.stdout and "Command syntax error" in run.stdout
        assert "Import packages through the CLI" in run.stdout and "Command too long; discarded" in run.stdout
        assert "\x1b" not in run.stdout and "\\xe6\\x96\\x87" in run.stdout
    run = subprocess.run([tui, *base], input="", text=True, capture_output=True, timeout=10)
    assert run.returncode == 0
    run = subprocess.run([tui], text=True, capture_output=True, timeout=10)
    assert run.returncode == 2
    for options in (["--theme", "not-a-theme"], ["--color", "invalid"]):
        run = subprocess.run([tui, *base, *options], input="quit\n", text=True, capture_output=True, timeout=10)
        assert run.returncode == 2
    run = subprocess.run([tui, "--themes"], text=True, capture_output=True, timeout=10)
    assert run.returncode == 0 and len(run.stdout.splitlines()) == 10
    run = subprocess.run([tui, "--licenses"], text=True, capture_output=True, timeout=10)
    assert run.returncode == 0 and "Copyright (c) 2021 Catppuccin" in run.stdout
    run = subprocess.run([tui, "--help"], text=True, capture_output=True, timeout=10)
    assert run.returncode == 0 and "--filter" in run.stdout and "--snapshot" in run.stdout

    def workspace(*options, commands="", expected=0):
        proc = subprocess.run([tui, *base, *options], input=commands, text=True,
                              encoding="utf-8", capture_output=True, timeout=10)
        assert proc.returncode == expected, (options, proc.stderr)
        assert "\x1b" not in proc.stdout and proc.stdout.isascii()
        return proc.stdout

    # Filtering must find the final resource from the first screen. An
    # explicit historical read must leave the actual head untouched.
    package.update(title="Recent note 21", metadata={"status": "review"},
                   content="LONG_" + "a"*600 + "_CONTENT_END")
    run = subprocess.run([cli, *base, "resource", "import", "1"], input=json.dumps(package),
                         text=True, encoding="utf-8", capture_output=True, timeout=10)
    assert run.returncode == 0, run.stderr
    out = workspace("--plain", commands="filter rEcEnT\nhistory 1\nopen 1 1\nmeta 1\nopen 1\nquit\n")
    assert "Note 00" not in out and "Recent note 21" in out and "Latest 2 revisions" in out
    assert "Revision 1" in out and "Revision 2" in out and "review" in out and "Provenance" in out
    assert "\\x1b]52;injected\\x07" in out and "_CONTENT_END" in out
    out = workspace("--filter", uris[-1], commands="list\nclear\n/NOTE\nnext\nprev\nnext\nopen 2\n")
    assert "Page 1   1 item" in out and "Page 2   2 items" in out and "_CONTENT_END" in out
    assert out.count("Note 00") == 3
    out = workspace(commands="filter missing\nopen 1\nclear\nopen 2 0\nhistory 1 2\n")
    assert "Page 1   0 items" in out and out.count("Invalid resource number") == 3
    out = workspace(commands=":resource list\x00ignored\nhelp\n")
    assert "Invalid command line" in out and "Command exit" not in out and ":COMMAND" in out

    # The snapshot traverses the real screen renderer with no ANSI sequences.
    for columns, rows in [(1, 1), (44, 7), (45, 8), (80, 24), (108, 24), (300, 100)]:
        frame = workspace("--snapshot", "--size", f"{columns}x{rows}")
        assert len(frame.splitlines()) == rows
        assert all(len(line) < columns for line in frame.splitlines())
        if columns == 44:
            assert "Resize" in frame
        if columns >= 45:
            assert "Fyodor | Resources" in frame and "Note 00" in frame and "TITLE" in frame
        if columns >= 108:
            assert "PREVIEW" in frame and "\\x1b]52;injected\\x07" in frame
        else:
            assert "PREVIEW" not in frame
    frame = workspace("--snapshot", "--filter", "recent")
    assert "Recent note 21" in frame and "r2 " in frame and "Note 00" not in frame
    assert "No matching resources" in workspace("--snapshot", "--filter", "zzzzzz")
    for size in ("-1x20", "300x0", "301x25", "100x101", "80x24oops"):
        workspace("--snapshot", "--size", size, expected=2)
    workspace("--plain", "--snapshot", expected=2)
    workspace("--size", "80x24", expected=2)
print("Native TUI fallback, paging, shared commands and safe text passed")
