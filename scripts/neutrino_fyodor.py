"""Run Neutrino roleplay and its physics engine against local Fyodor or llama.cpp."""
import argparse
import contextlib
import http.client
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import time
from urllib.parse import urlsplit


HOST = "127.0.0.1"
WINDOWS = os.name == "nt"
HIDDEN = subprocess.CREATE_NO_WINDOW if WINDOWS else 0
DEFAULT_WORKSPACE = Path.home() / ".fyodor/neutrino/workspace.json"
ERRORS = (OSError, ValueError, RuntimeError, subprocess.SubprocessError, http.client.HTTPException)


def engine_path(explicit):
    name = "neutrino.exe" if WINDOWS else "neutrino"
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise ValueError("No Neutrino executable at " + str(path))
        return path
    roots = [Path(__file__).resolve().parents[2] / "neutrino"]
    if WINDOWS:
        roots.append(Path("E:/proj/neutrino"))
    for root in roots:
        for directory in ("dist/unified-windows/Neutrino", "build-unified-windows",
                          "build", "build/Release", "build-release", "build-windows"):
            path = root / directory / name
            if path.is_file():
                return path
    found = shutil.which(name)
    if found:
        return Path(found).resolve()
    raise ValueError("Install Neutrino or pass --engine PATH to its executable.")


def local_endpoint(raw):
    parts = urlsplit(raw)
    if (parts.scheme != "http" or parts.hostname not in (HOST, "localhost")
            or parts.username is not None or parts.password is not None
            or parts.query or parts.fragment or not parts.port
            or parts.path.rstrip("/") not in ("", "/v1", "/openai/v1")):
        raise ValueError("Use a loopback HTTP base such as http://127.0.0.1:8080/v1.")
    return f"http://{HOST}:{parts.port}" + (parts.path.rstrip("/") or "/v1")


def request(url, *, token="", web=False, command=None, timeout=4):
    parts = urlsplit(url)
    # Connecting to a fixed address also bypasses proxies and HTTP redirects.
    conn = http.client.HTTPConnection(HOST, parts.port, timeout=timeout)
    headers = {"Accept": "application/json"}
    if web:
        headers["X-Neutrino-Web"] = "1"
    if token:
        headers["Authorization"] = "Bearer " + token
    body = None
    if command is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps({"action": "submit", "text": command}, ensure_ascii=False).encode()
    try:
        conn.request("POST" if body else "GET", parts.path, body, headers)
        response = conn.getresponse()
        if response.status != 200:
            hint = " Check FYODOR_API_KEY." if response.status == 401 and not web else ""
            raise RuntimeError(f"{parts.path} returned HTTP {response.status}.{hint}")
        data = json.loads(response.read(32 * 1024 * 1024))
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object from " + parts.path)
        return data
    finally:
        conn.close()


def child_environment():
    # Stay independent of a user's other Neutrino profiles, gateway overrides,
    # provider keys and network bind settings. Only the gateway gets the key.
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("NEUTRINO_", "FYODOR_"))}
    env.update(NEUTRINO_SERVER_BIND=HOST, NEUTRINO_WEB_BIND=HOST,
               NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
    return env


def check(args):
    engine = engine_path(args.engine)
    endpoint = local_endpoint(args.endpoint)
    version = subprocess.run([engine, "--version"], capture_output=True, timeout=6,
                             env=child_environment(), creationflags=HIDDEN)
    version_text = version.stdout.decode("utf-8", "replace").strip()
    if version.returncode or not version_text.startswith("Neutrino "):
        raise ValueError("Neutrino version check failed. Use a complete build including libcurl.")
    try:
        catalog = request(endpoint + "/models", token=os.getenv("FYODOR_API_KEY", ""))
    except OSError as e:
        raise RuntimeError(f"Cannot reach {endpoint}/models. Start the local model server first.") from e
    entries = catalog.get("data")
    ids = [x["id"] for x in entries if isinstance(x, dict) and isinstance(x.get("id"), str)
           and x["id"]] if isinstance(entries, list) else []
    if not ids:
        raise ValueError("No narrator available. Load a text model in Fyodor first.")
    model = args.model or ids[0]
    if model not in ids:
        raise ValueError("Model missing from the local catalog. Available IDs: " + ", ".join(ids))
    return dict(engine=str(engine), version=version_text, model=model, endpoint=endpoint,
                workspace=str(args.workspace))


def free_port(port):
    if not 0 <= port <= 65535:
        raise ValueError("Port must be 0 (automatic) or 1 to 65535.")
    with socket.socket() as sock:
        sock.bind((HOST, port))
        return sock.getsockname()[1]


@contextlib.contextmanager
def session_lock(directory):
    """An OS lock is released on exit, including when a launcher crashes."""
    with (directory / "lock").open("a+b") as lock:
        try:
            lock.seek(0)
            if WINDOWS:
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError):
            yield False
        else:
            yield True


def status(args):
    directory = args.directory
    if directory.is_dir():
        with session_lock(directory) as free:
            if not free:
                try:
                    return json.loads((directory / "session.json").read_text(encoding="utf-8"))
                except FileNotFoundError:
                    raise RuntimeError("Neutrino is starting or stopping. Retry shortly.") from None
    return dict(running=False, workspace=str(args.workspace))


def web_state(info, command=None):
    if not info.get("url"):
        raise RuntimeError("Start a Neutrino web session for this workspace first.")
    url = info["url"].removesuffix("/tau/") + ("/api/action" if command else "/api/state")
    return request(url, web=True, command=command)


def stop(args):
    info = status(args)
    if not info["running"]:
        return info
    if not info.get("url"):
        raise RuntimeError("Close Neutrino in its terminal with Ctrl+Q.")
    if not args.force and web_state(info).get("busy"):
        raise RuntimeError("Neutrino is generating. Wait for the reply or use stop --force.")
    # Only the supervisor terminates processes it owns. Never signal a PID
    # recovered from a stale file, even after a reboot or crash.
    (args.directory / "stop").write_text(info["session"], encoding="ascii")
    for _ in range(120):
        time.sleep(.1)
        try:
            now = status(args)
        except RuntimeError:
            continue
        if now.get("session") != info["session"]:
            return now
    raise RuntimeError("The Neutrino supervisor did not stop in time.")


def ready(proc, label, url, token=""):
    for _ in range(80):
        if proc.poll() is not None:
            raise RuntimeError(f"Neutrino {label} exited ({proc.returncode}). Check workspace and ports.")
        try:
            data = request(url, token=token, web=not token, timeout=.5)
            if token and data.get("service") != "neutrino":
                raise RuntimeError("Unexpected gateway response.")
            if not token and "roleplay" not in data:
                raise RuntimeError("Unexpected workspace response.")
            return data
        except OSError:
            time.sleep(.08)
    raise RuntimeError(f"Neutrino {label} did not become ready.")


def finish(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3)


def serve(args):
    """Hold real process handles for the entire web session or foreground TUI."""
    info = check(args)
    directory = args.directory
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    with session_lock(directory) as free, contextlib.ExitStack() as cleanup:
        if not free:
            raise RuntimeError("This workspace already has a Neutrino session.")
        state = directory / "session.json"
        marker = directory / "stop"
        for path in (state, marker):
            path.unlink(missing_ok=True)
            cleanup.callback(path.unlink, missing_ok=True)
        env = child_environment()
        env["NEUTRINO_SERVER_TOKEN"] = secrets.token_hex(24)
        gateway_env = env.copy()
        gateway_port = free_port(args.gateway_port)
        gateway_base = f"http://{HOST}:{gateway_port}/v1"
        gateway_cmd = [info["engine"], "--serve", "--port", str(gateway_port),
                       "--provider", info["endpoint"], "--model", info["model"]]
        if os.getenv("FYODOR_API_KEY"):
            gateway_env["FYODOR_API_KEY"] = os.environ["FYODOR_API_KEY"]
            gateway_cmd.extend(["--api-key-env", "FYODOR_API_KEY"])
        bg = dict(cwd=directory, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                  stderr=subprocess.DEVNULL, creationflags=HIDDEN)
        gateway = subprocess.Popen(gateway_cmd, env=gateway_env, **bg)
        cleanup.callback(finish, gateway)
        ready(gateway, "gateway", gateway_base + "/status", env["NEUTRINO_SERVER_TOKEN"])
        info.update(running=True, session=secrets.token_hex(16), gateway_port=gateway_port)
        launch = [info["engine"], "--server", gateway_base, "--workspace", str(args.workspace)]
        if args.action == "tui":
            state.write_text(json.dumps(info), encoding="utf-8")
            if subprocess.call(launch, cwd=directory, env=env):
                raise RuntimeError("Neutrino terminal failed. Use an interactive VT terminal.")
            return dict(running=False, workspace=str(args.workspace))
        new = not args.workspace.exists()
        port = free_port(args.port)
        browser = subprocess.Popen([*launch, "--web", "--port", str(port)], env=env, **bg)
        cleanup.callback(finish, browser)
        base = f"http://{HOST}:{port}"
        ready(browser, "browser", base + "/api/state")
        info.update(url=base + "/tau/", port=port)
        if new or args.story:
            result = web_state(info, "/story " + (args.story or "First light"))
            if not result.get("roleplay"):
                raise RuntimeError("Neutrino could not create a roleplay story.")
            web_state(info, "/stats on")
        pending = directory / "starting.json"
        pending.write_text(json.dumps(info), encoding="utf-8")
        pending.replace(state)
        print(json.dumps(dict(ok=True, **info)), flush=True)
        while browser.poll() is None and gateway.poll() is None:
            if marker.exists() and marker.read_text(encoding="ascii") == info["session"]:
                break
            time.sleep(.15)
    return None


def start(args):
    if status(args)["running"]:
        raise RuntimeError("Neutrino already running. Use status to see this workspace.")
    command = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "_serve",
               "--workspace", str(args.workspace), "--endpoint", args.endpoint,
               "--port", str(args.port), "--gateway-port", str(args.gateway_port)]
    for flag, value in (("--engine", args.engine), ("--model", args.model), ("--story", args.story)):
        if value:
            command.append(flag + "=" + value)
    process = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        start_new_session=not WINDOWS, creationflags=HIDDEN,
    )
    with process.stdout as pipe:
        line = pipe.readline()
    if not line:
        raise RuntimeError("The Neutrino supervisor exited before startup.")
    response = json.loads(line)
    if not response["ok"]:
        raise RuntimeError(response["error"])
    return response


def simulate(args):
    info = status(args)
    current = web_state(info)
    if not current.get("roleplay") or current.get("busy"):
        raise RuntimeError("Open an idle roleplay story in Tau first.")
    if args.plan:
        plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    else:
        plan = dict(neutrino_tool="sim_plan", name="Cistern", mode="hypothetical",
                    actions=[dict(neutrino_tool="fluid", height=1, tank_area=2,
                                  outlet_area=.003, seconds=10)],
                    queries=[dict(id="drained", predicate="fluid.volume_exceeds",
                                  step=1, threshold=80)])
    if not isinstance(plan, dict) or plan.get("neutrino_tool") != "sim_plan":
        raise ValueError("Expected one Neutrino sim_plan JSON object.")
    if plan.get("mode") != "hypothetical" and not (args.commit and plan.get("mode") == "stage"):
        raise ValueError("Use mode hypothetical or pass --commit for mode stage.")
    after = web_state(info, "/sim " + json.dumps(plan, ensure_ascii=False))
    report = after.get("panel", {}).get("text", "")
    if not report:
        raise RuntimeError(after.get("status") or "Neutrino did not return a simulation report.")
    return dict(info, report=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", metavar="{doctor,start,status,stop,tui,sim}",
                        choices=["doctor", "start", "status", "stop", "tui", "sim", "_serve"])
    parser.add_argument("--engine", default=os.getenv("FYODOR_NEUTRINO"), help="Neutrino executable")
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE, help="Neutrino workspace JSON")
    parser.add_argument("--endpoint", default=os.getenv("FYODOR_API_BASE", "http://127.0.0.1:8080/v1"),
                        help="Local OpenAI API base. Set FYODOR_API_KEY in the environment")
    parser.add_argument("--model", default=os.getenv("FYODOR_MODEL"), help="Narrator ID (default first loaded)")
    parser.add_argument("--port", type=int, default=7000, help="Tau web port, 0 for automatic")
    parser.add_argument("--gateway-port", type=int, default=0, help="Gateway port, 0 for automatic")
    parser.add_argument("--story", help="Create a new roleplay story with narrator tools enabled at web startup")
    parser.add_argument("--plan", type=Path, help="sim_plan JSON file for sim (default cistern example)")
    parser.add_argument("--commit", action="store_true", help="Permit a staged simulation to edit the branch")
    parser.add_argument("--force", action="store_true", help="Stop even during generation")
    parser.add_argument("--json", action="store_true", help="Machine-readable output")
    args = parser.parse_args()
    try:
        args.workspace = args.workspace.expanduser().resolve()
        args.directory = args.workspace.with_name("." + args.workspace.name + ".fyodor")
        if args.action == "doctor":
            result = dict(check(args), running=status(args)["running"])
        else:
            result = {"_serve": serve, "start": start, "status": status,
                      "stop": stop, "tui": serve, "sim": simulate}[args.action](args)
        if result is None:
            return 0
        result["ok"] = True
    except ERRORS as e:
        result = dict(ok=False, error=str(e))
    if args.json or args.action == "_serve":
        print(json.dumps(result), flush=True)
    elif not result["ok"]:
        print(result["error"], file=sys.stderr)
    elif "report" in result:
        print(result["report"])
    else:
        if result.get("engine"):
            print(f"{result['version']}  {result['model']} at {result['endpoint']}")
        print(result.get("url") or ("Terminal running" if result["running"] else "Stopped"))
        print(result["workspace"])
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
