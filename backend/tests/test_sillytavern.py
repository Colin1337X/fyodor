"""Run a real authenticated server against the train-export-decoder fixture.

    python -B backend/tests/test_sillytavern.py path/to/fyodor-backend path/to/pretraining.trained.gguf
"""
import argparse
import http.client
import json
import os
from pathlib import Path
import subprocess
import tempfile


def check(server, model_path):
    ready, host, port, token = server.stdout.readline().split()
    assert ready == "FYODOR_READY" and host == "127.0.0.1"

    def request(path, data=None, status=200, auth=True, origin=None, method=None):
        client = http.client.HTTPConnection(host, int(port), timeout=15)
        headers = {"Content-Type": "application/json"}
        if auth:
            headers["Authorization"] = "Bearer " + token
        if origin:
            headers["Origin"] = origin
        try:
            client.request(method or ("GET" if data is None else "POST"), path,
                           json.dumps(data).encode() if data is not None else None, headers)
            result = client.getresponse()
            body = result.read().decode("utf-8")
            assert result.status == status, (path, result.status, body[:512])
            assert result.getheader("Access-Control-Allow-Origin") == (origin if status != 403 else None)
            if status == 204:
                return None
            if data and data.get("stream") and status == 200:
                assert result.getheader("Content-Type").startswith("text/event-stream")
                frames = body.strip().split("\n\n")
                assert frames[-1] == "data: [DONE]" and all(f.startswith("data: ") for f in frames)
                return [json.loads(frame[6:]) for frame in frames[:-1]]
            return json.loads(body)
        finally:
            client.close()

    request("/v1/models", auth=False, status=401)
    request("/v1/models", origin="https://untrusted.invalid", status=403)
    request("/v1/chat/completions", auth=False, origin="http://localhost:8000", method="OPTIONS", status=204)
    assert request("/v1/models")["data"] == []
    model = request("/api/v1/model/load", {"path": str(model_path)})["model"]
    model_id = str(model["id"])
    models = request("/openai/v1/models")
    assert models["object"] == "list" and models["data"][0]["id"] == model_id
    assert models["data"][0]["name"] == model_path.name
    path = "/v1/chat/completions"
    payload = dict(model=model_id, messages=[dict(role="user", name="A", content="a")],
                   temperature=0, max_tokens=5, top_k=0, top_p=1, n=1, seed=-1, stop=[],
                   presence_penalty=0, frequency_penalty=0, logit_bias={}, logprobs=False)
    request(path, payload, auth=False, status=401)
    plain = request(path, payload)
    text = plain["choices"][0]["message"]["content"]
    assert len(text) >= 3
    stream = dict(payload, stream=True, stream_options={"include_usage": True})
    chunks = request("/openai" + path, stream, origin="http://localhost:8000")
    assert len({c["id"] for c in chunks}) == len({c["created"] for c in chunks}) == 1
    assert all(c["model"] == model_id and c["object"] == "chat.completion.chunk" for c in chunks)
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"] == plain["usage"]
    assert all(c["usage"] is None for c in chunks[:-1])
    choices = [c["choices"][0] for c in chunks[:-1]]
    assert choices[0]["delta"]["role"] == "assistant"
    assert choices[-1]["finish_reason"] == "length" and choices[-1]["delta"] == {}
    assert all(c["finish_reason"] is None for c in choices[:-1])
    assert "".join(c["delta"].get("content", "") for c in choices) == text
    stop = text[1:3]
    shortened = request(path, dict(payload, stop=stop))["choices"][0]
    assert shortened["finish_reason"] == "stop"
    assert shortened["message"]["content"] == text.split(stop, 1)[0]
    frames = request(path, dict(payload, stream=True, stop=[stop]))
    assert frames[-1]["choices"][0]["finish_reason"] == "stop"
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in frames) == shortened["message"]["content"]
    assert all("usage" not in c for c in frames)
    for bad in ({"n": 2}, {"presence_penalty": 2.5}, {"top_k": -2}, {"logit_bias": {"0": 1}},
                {"stop": ["x"] * 5}, {"stream": True, "stream_options": {"include_usage": 1}}):
        result = request(path, dict(payload, **bad), status=400)
        assert result["error"]["type"] == "invalid_request_error"
    # Fixed sampling draws isolate the effect of token penalties.
    completion = dict(model=model_id, prompt="a", temperature=4, max_tokens=15,
                      top_k=3, top_p=1, seed=13)
    ordinary = request("/v1/completions", completion)["choices"][0]["text"]
    penalized = request("/v1/completions", dict(completion, frequency_penalty=2, presence_penalty=2))
    assert penalized["choices"][0]["text"] != ordinary
    request("/api/v1/shutdown", {})
    assert server.wait(timeout=10) == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="fyodor-sillytavern-") as temp:
        env = dict(os.environ, NYA_COMPUTE="cpu", CUDA_VISIBLE_DEVICES="-1")
        with subprocess.Popen([str(args.backend.resolve()), "--bind", "127.0.0.1", "--port", "0"],
                              cwd=temp, env=env, stdout=subprocess.PIPE, text=True,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as server:
            try:
                check(server, args.model.resolve())
            finally:
                if server.poll() is None:
                    server.terminate()
    print("SillyTavern-compatible loopback chat, SSE, stops, sampling, authentication and CORS passed.")


if __name__ == "__main__":
    main()
