"""Real native CLI resource lifecycle; Python is test-only."""
import json
import pathlib
import subprocess
import sys
import tempfile

binary = str(pathlib.Path(sys.argv[1]).resolve())
model = str(pathlib.Path(sys.argv[2]).resolve()) if len(sys.argv)>2 else None
def run(args, code=0, data=None):
    result = subprocess.run([binary, *args], input=data, capture_output=True, timeout=30)
    assert result.returncode == code, (args, result.returncode, result.stdout, result.stderr)
    if code == 0:
        assert not result.stderr, result.stderr
    else:
        assert not result.stdout and result.stderr, (result.stdout, result.stderr)
    return result.stdout

with tempfile.TemporaryDirectory(prefix="fyodor-workspace-") as directory:
    path = pathlib.Path(directory) / "workspace.db"
    scope = ["--store", str(path), "--namespace", "local"]
    resource = scope + ["resource"]
    assert b"doctor" in run(["--help"]) and b"resource" in run(["help"])
    assert b"pretrain" in run(["help", "train"])
    assert b"permissions" in run(["context", "--help"])
    assert b"--limit" in run(["resource", "find", "-h"])
    assert b"QUERY" in run(["help", "resource", "find"])
    assert b"generate" in run(scope + ["help", "context"])
    assert b"write" in run(["help", "context", "write"])
    assert b"world_lore" in run(["resource", "kinds"])
    run(["help", "resource", "made-up"], 2)
    run(["resource", "browse"], 2)
    run(scope + ["overview", "--bad"], 2)
    run(scope[:-1] + ["invalid name", "overview"], 2)
    for command in (["browse", "--limit", "101"], ["browse", "--limit", "0"],
                    ["browse", "--json", "--json"], ["find", "q", "--after", "bad-uri"],
                    ["find", ""], ["create", "world_lore", "title"], ["show", "missing"]):
        run(resource + command, 2)
    assert not path.exists(), "help or invalid arguments created a database"

    assert json.loads(run(scope + ["overview", "--json"])) == {
        "namespace":"local", "total":0, "kinds":{}, "recent":[]}
    assert b"No live resources" in run(resource + ["browse"])
    assert run(resource + ["browse", "--json"]) == b""
    title = "Field notes \ud55c\uae00 \U0001f30d"
    # The preview must never replay terminal or directional controls.
    body = "safe\x1b]52;evil\x07\u009b31m\u202e\n" + "hello\n"*42 + "outside preview"
    note = json.loads(run(resource + ["create", "note", title, body]))
    assert note["revision"] == 1
    uri = note["uri"]
    assert json.loads(run(resource + ["export", uri]))["content"] == body
    shown = run(resource + ["show", uri, "1"]).decode("utf-8")
    assert title in shown and "Revision 1" in shown and "Preview truncated" in shown
    assert "outside preview" not in shown and all(c not in shown for c in ("\x1b", "\x07", "\u009b", "\u202e"))
    assert r"\x1B" in shown and r"\u009B" in shown and r"\u202E" in shown
    doc = json.loads(run(resource + ["create", "document", "Another title"]))
    assert b"(empty)" in run(resource + ["show", doc["uri"]])
    assert b"Recent changes" in run(scope + ["overview"])
    info = json.loads(run(scope + ["overview", "--json"]))
    assert info["total"] == 2 and info["kinds"] == {"note":1,"document":1}
    assert {r["uri"] for r in info["recent"]} == {uri,doc["uri"]}
    rows = [json.loads(row) for row in run(resource + ["list"]).splitlines()]
    assert run(resource + ["browse", "--json"]) == run(resource + ["list"])
    assert json.loads(run(resource + ["browse", "--limit", "1", "--json"])) == rows[0]
    assert json.loads(run(resource + ["browse", "--after", rows[0]["uri"], "--json"])) == rows[1]
    assert ("--after " + rows[0]["uri"]).encode() in run(resource + ["browse", "--limit", "1"])
    assert title in run(resource + ["find", "fIeLd"]).decode("utf-8")
    assert json.loads(run(resource + ["find", "\ud55c\uae00", "--kind", "note", "--json"]))["uri"] == uri
    assert json.loads(run(resource + ["find", uri, "--json"]))["uri"] == uri
    assert run(resource + ["find", "field", "--kind", "document", "--json"]) == b""
    assert run(resource + ["find", "outside preview", "--json"]) == b""
    assert run(scope[:-1] + ["other", "resource", "browse", "--json"]) == b""
    run(resource + ["delete", uri, "1"])
    run(resource + ["show", uri], 3)
    assert "(deleted)" in run(resource + ["show", uri, "2"]).decode("utf-8")
    assert json.loads(run(scope + ["overview", "--json"]))["total"] == 1

with tempfile.TemporaryDirectory(prefix="fyodor-cli-") as directory:
    path = pathlib.Path(directory) / "\ud55c\uae00-\U0001f30d.db"
    args = ["--store", str(path), "--namespace", "workspace", "resource"]
    run(["--help"])
    run(["nonsense"], 2)
    uri = json.loads(run(["resource", "id", "document"]))["uri"]
    run(args + ["delete", uri, "-1"], 2)
    assert not path.exists(), "invalid syntax created database"
    package = {"schema":1,"uri":uri,"title":"Unicode \ud55c\uae00 \U0001f30d", "content":"line\nwith \"quotes\"\tand <script>",
               "metadata":{"tags":["test"]}, "provenance":{"source":"fixture"}}
    encoded = json.dumps(package, ensure_ascii=False).encode("utf-8")
    result = json.loads(run(args + ["import"], data=encoded))
    assert result == {"uri":uri,"revision":1}
    assert json.loads(run(args + ["export", uri])) == package
    rows = [json.loads(row) for row in run(args + ["list"]).splitlines()]
    assert rows == [{"uri":uri,"title":package["title"],"revision":1}]
    context = args[:-1] + ["context"]
    principal = "fedcba98-7654-4321-8123-456789abcdef"
    run(context + ["inspect", principal, uri], 6)
    assert run(context + ["search", principal, "line"]) == b""
    assert json.loads(run(context + ["permissions", principal, uri, "5"])) == {"permissions":5}
    assert json.loads(run(context + ["inspect", principal, uri]))["content"] == package["content"]
    assert json.loads(run(context + ["search", principal, "line"]))["uri"] == uri
    explanation = json.loads(run(context + ["explain", principal, "4", uri]))
    assert explanation["text"] == "line" and explanation["bytes"] == 4
    assert explanation["sources"][0]["revision"] == 1 and explanation["sources"][0]["length"] == 4
    receipt_id = None
    if model:
        generation = json.loads(run(context + ["generate", principal, model, "4", "2", "a", uri]))
        receipt_id = generation["receipt_id"]
        assert generation["generated_tokens"] > 0 and generation["prompt_tokens"] > 0
        saved = json.loads(run(context + ["receipt", principal, receipt_id]))
        assert saved["prompt"] == "line\n\na" and saved["output"] == generation["text"]
        assert saved["metadata"]["prompt_tokens"] == generation["prompt_tokens"]
        assert saved["sources"][0]["uri"] == uri and saved["sources"][0]["revision"] == 1
    run(context + ["permissions", principal, uri, "0"])
    run(context + ["explain", principal, "0", uri], 6)
    if receipt_id:
        run(context + ["receipt", principal, receipt_id], 6)
        run(context + ["generate", principal, model, "4", "2", "a", uri], 6)
    # Mutate a separate resource as an append-only principal without READ.
    separate = dict(package)
    separate["uri"] = json.loads(run(["resource", "id", "document"]))["uri"]
    target = separate["uri"]
    run(args + ["import"], data=json.dumps(separate).encode())
    run(context + ["append", principal, target, "1", "addition"], 6)
    run(context + ["permissions", principal, target, "8"])
    assert json.loads(run(context + ["append", principal, target, "1", "addition"])) == {"revision":2}
    run(context + ["inspect", principal, target], 6)
    run(context + ["append", principal, target, "1", "stale"], 4)
    assert json.loads(run(args + ["export", target]))["content"] == separate["content"] + "addition"
    run(context + ["delete", principal, target, "2"], 6)
    run(context + ["permissions", principal, target, "16"])
    assert json.loads(run(context + ["delete", principal, target, "2"])) == {"deleted":True}
    run(args + ["import"], 4, encoded)
    package["content"] = "updated"
    updated = json.dumps(package).encode()
    assert json.loads(run(args + ["import", "1"], data=updated))["revision"] == 2
    run(args + ["import", "1"], 4, updated)
    run(args + ["import"], 2, b'{"schema":1}')
    run(args + ["import"], 2, b"x" * (8*1024*1024 + 1))
    assert json.loads(run(args + ["export", uri])) == package
    run(args + ["delete", uri, "1"], 4)
    assert json.loads(run(args + ["delete", uri, "2"])) == {"deleted":True}
    run(args + ["export", uri], 3)
    assert run(args + ["list"]) == b""
    run(args + ["import"], 4, encoded)
print("native CLI: Unicode paths, piped JSON, lifecycle, conflicts, limits and exit contracts passed")
