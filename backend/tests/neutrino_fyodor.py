"""Exercise Neutrino with a streaming model double or a real Fyodor CPU server."""
import argparse
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import threading
import time


LAUNCHER = Path(__file__).resolve().parents[2] / "scripts/neutrino_fyodor.py"
KEY = secrets.token_hex(24)
REPLY = "Snow drifts around the abandoned observatory."


class LocalModel(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_body(self, content_type, data):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Authorization") != "Bearer " + KEY:
            self.send_error(401)
        elif self.path != "/v1/models":
            self.send_error(404)
        else:
            self.send_body("application/json", b'{"data":[{"id":"1"},{"id":"2"}]}')

    def do_POST(self):
        if self.headers.get("Authorization") != "Bearer " + KEY:
            return self.send_error(401)
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if payload.get("model") != "2" or not payload.get("stream"):
            return self.send_error(400)
        self.server.received.append(payload)
        chunk = {"choices": [{"delta": {"content": REPLY}, "finish_reason": "stop"}]}
        self.send_body("text/event-stream", f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())


def action(port, text=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        body = None if text is None else json.dumps({"action": "submit", "text": text})
        conn.request("POST" if text else "GET", "/api/action" if text else "/api/state", body,
                     {"X-Neutrino-Web": "1", "Content-Type": "application/json"})
        response = conn.getresponse()
        assert response.status == 200, response.status
        return json.loads(response.read())
    finally:
        conn.close()


def launch(workspace, env, command, *args, ok=True):
    result = subprocess.run([sys.executable, "-I", "-B", LAUNCHER, command, "--json",
                             "--workspace", workspace, *args], capture_output=True,
                            env=env, timeout=25)
    assert env["FYODOR_API_KEY"].encode() not in result.stdout + result.stderr
    data = json.loads(result.stdout)
    assert (result.returncode == 0) == data["ok"] == ok, (data, result.stderr)
    return data


def test_session(folder, server):
    workspace = folder / "A private story.json"
    env = dict(os.environ, FYODOR_API_BASE=f"http://127.0.0.1:{server.server_port}/v1",
               FYODOR_API_KEY=KEY, FYODOR_MODEL="2")

    def run(command, *args, ok=True):
        return launch(workspace, env, command, *args, ok=ok)

    assert not run("status")["running"]
    run("doctor", "--endpoint", "http://invalid.example:8080/v1", ok=False)
    run("doctor", "--model", "unknown", ok=False)
    assert run("doctor")["model"] == "2"
    try:
        session = run("start", "--port", "0", "--story", "Observatory")
        assert session["running"] and session["url"].endswith("/tau/")
        assert run("status")["session"] == session["session"]
        run("start", "--port", "0", ok=False)
        port = session["port"]
        first = action(port)
        assert first["roleplay"] and first["title"] == "Observatory", first
        action(port, "I step into the snow.")
        for _ in range(60):
            state = action(port)
            if not state["busy"] and REPLY in json.dumps(state.get("messages")):
                break
            time.sleep(.1)
        else:
            raise AssertionError((state, len(server.received)))
        assert server.received and "I step into the snow." in json.dumps(server.received)
        report = run("sim")["report"]
        assert "81.525" in report and '"result":"TRUE"' in report, report
        staged = folder / "plan.json"
        staged.write_text('{"neutrino_tool":"sim_plan","mode":"stage"}')
        run("sim", "--plan", staged, ok=False)
        assert not run("stop")["running"]
        assert not run("status")["running"]
        assert all(KEY.encode() not in p.read_bytes() for p in folder.rglob("*") if p.is_file())
        restarted = run("start", "--port", "0")
        assert len(action(restarted["port"])["library"]) == 1
        print(session["version"], "verified gateway, roleplay, physics, lifecycle and workspace persistence")
    finally:
        run("stop", "--force")


def native_session(folder, backend, trainer):
    env = dict(os.environ, NYA_COMPUTE="cpu", NYA_THREADS="1")
    env.pop("FYODOR_STORE_PATH", None)
    data, model, workspace = folder / "corpus.txt", folder / "tiny.gguf", folder / "story.json"
    data.write_text("Snow falls. " * 10, encoding="utf-8")
    # A byte model needs plenty of context for Neutrino's full system prompt.
    subprocess.run([trainer, "--compute", "cpu", "--mode", "pretrain", "--data", data,
                    "--output", model, "--dimension", "16", "--ff", "32", "--heads", "2",
                    "--kv-heads", "1", "--layers", "1", "--context", "32768", "--lr", "0.02",
                    "--threads", "1", "--steps", "35"], cwd=folder, env=env, timeout=30,
                   check=True, stdout=subprocess.DEVNULL)
    server = subprocess.Popen([backend, "--bind", "127.0.0.1", "--port", "0"], cwd=folder,
                              env=env, stdout=subprocess.PIPE)

    def post(route, payload):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            headers = {"Content-Type": "application/json", "Authorization": "Bearer " + token}
            conn.request("POST", "/api/v1/" + route, json.dumps(payload), headers)
            response = conn.getresponse()
            result = json.loads(response.read())
            assert response.status == 200, (response.status, result)
            return result
        finally:
            conn.close()

    try:
        ready = server.stdout.readline().decode().split()
        assert len(ready) == 4 and ready[0] == "FYODOR_READY"
        port, token = int(ready[2]), ready[3]
        model_id = post("model/load", {"path": str(model)})["model"]["id"]
        env.update(FYODOR_API_BASE=f"http://127.0.0.1:{port}/v1", FYODOR_API_KEY=token,
                   FYODOR_MODEL=str(model_id))
        try:
            info = launch(workspace, env, "start", "--port", "0")
            state = action(info["port"], "I step into the snow.")
            for _ in range(300):
                if not state["busy"]:
                    break
                time.sleep(.1)
                state = action(info["port"])
            assert any(m["role"] == "assistant" and m["text"] for m in state["messages"]), state
            assert "81.525" in launch(workspace, env, "sim")["report"]
            print(info["version"], "verified roleplay with native Fyodor CPU inference and physics")
        finally:
            launch(workspace, env, "stop", "--force")
        post("shutdown", {})
        server.wait(timeout=5)
    finally:
        if server.poll() is None:
            server.terminate()
            server.wait(timeout=5)
        server.stdout.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", type=Path, help="Also run with this native fyodor-backend")
    parser.add_argument("--trainer", type=Path, help="fyodor-train for the tiny CPU fixture")
    args = parser.parse_args()
    if bool(args.backend) != bool(args.trainer):
        parser.error("Supply both --backend and --trainer, or neither.")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp).resolve()
        with ThreadingHTTPServer(("127.0.0.1", 0), LocalModel) as server:
            server.received = []
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                test_session(folder, server)
            finally:
                server.shutdown()
        if args.backend:
            native_session(folder, args.backend.resolve(), args.trainer.resolve())
