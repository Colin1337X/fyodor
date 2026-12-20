# Neutrino roleplay with Fyodor

[Neutrino](https://github.com/colin1337x/neutrino) runs the story, branch history,
world state and physics solvers. Its gateway sends narration requests to Fyodor's
local OpenAI-compatible chat endpoint. The same launcher works with a local
llama.cpp server that supports streamed chat and a model catalog.

## Start a story on Windows

In the packaged workbench, start a model with `fyodor serve` in one terminal.
In the CLI launcher, use `fyodor neutrino doctor`, then `fyodor neutrino start`.
Open the URL it prints. Run `fyodor neutrino status` or `fyodor neutrino stop`
to manage the session. Every example below also works with `fyodor neutrino`
in place of `node scripts/neutrino_fyodor.mjs`.

Use Node.js 22 or newer and a separate Neutrino installation. Set
`FYODOR_COMPANION_NODE` to the full path of Node if it is outside `PATH`.
The launcher
looks in a sibling Neutrino checkout, the Windows checkout at
`E:\proj\neutrino` and `PATH`. The packaged Windows build under
`dist\unified-windows\Neutrino` includes its required libcurl DLL.
Set `FYODOR_NEUTRINO` or use `--engine PATH` to select another executable.
Keep the engine and its dependencies together.

Start Fyodor and load a text model first. Use the port and token from
`FYODOR_READY 127.0.0.1 PORT TOKEN` for the current backend process.
The token belongs in the environment. Avoid putting it in scripts, URLs
or command arguments. In PowerShell, from the Fyodor checkout, run

```powershell
$env:FYODOR_API_BASE = 'http://127.0.0.1:PORT/v1'   # Replace PORT
$env:FYODOR_API_KEY = [Net.NetworkCredential]::new('', (Read-Host 'Fyodor token' -AsSecureString)).Password
node scripts/neutrino_fyodor.mjs doctor
node scripts/neutrino_fyodor.mjs start
```

Open the printed Tau URL, normally [http://127.0.0.1:7000/tau/](http://127.0.0.1:7000/tau/).
The first web launch creates a story named **First light** and enables narrator
tools. Describe an action in the composer. Neutrino can use the simulation tools
before streaming the result into the story. Use `/trace` to inspect its requests.
Use `/stats on` to enable tools in an existing story or `/stats off` to pause them.

The launcher defaults to `http://127.0.0.1:8080/v1` and the first ID returned
by `GET /models`. For an unauthenticated llama.cpp server, remove any stale
`FYODOR_API_KEY` from the shell. Use `--model ID` or `FYODOR_MODEL` for an
explicit narrator. A Fyodor model ID is a decimal string, such as `1`.
Set `--endpoint` to override `FYODOR_API_BASE`. Both `/v1` and `/openai/v1`
are accepted. The launcher restricts the provider to local HTTP.

## Older Intel CPUs on Linux

Use Fyodor's `--portable` source installer option when building on a newer
machine for an older x86-64 CPU. Neutrino is a separate executable. To build
it without AVX, run these commands in the Neutrino checkout with CMake 3.25+,
a final C23 compiler such as GCC 15.2, and the libcurl and OpenSSL development
packages.

```sh
cmake -S . -B build-baseline -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DCMAKE_C_FLAGS="-march=x86-64 -mtune=generic -mno-avx -mno-avx2 -mno-fma"
cmake --build build-baseline --parallel 2 --target neutrino scene_physics_test
./build-baseline/neutrino --version
./build-baseline/neutrino --demo --snapshot
./build-baseline/scene_physics_test
./build-baseline/scene_physics_test --world-compiler
./build-baseline/scene_physics_test --uncertainty-test
```

Neutrino 0.22.4 passed all five checks under QEMU 10.2.1 user-mode emulation
of `core2duo` and `Nehalem` (no AVX) and `SandyBridge` (AVX only). The demo
snapshots matched the host byte for byte. These checks covered Neutrino's CLI
and physics on emulated CPUs. Physical hardware and model inference remain
untested on those processors.

With Node.js 22+ available and a local text model loaded, set the endpoint and
token as described above. Select the compatible executable in the same shell.

```sh
export FYODOR_NEUTRINO="$PWD/build-baseline/neutrino"
fyodor neutrino doctor
fyodor neutrino start
```

For one command, use `fyodor neutrino doctor --engine /path/to/neutrino`.

## Run a simulation

With the web session running and its roleplay story idle, try

```powershell
node scripts/neutrino_fyodor.mjs sim
```

This runs Neutrino's analytical tank-drain example on the CPU. The ten-second
scenario drains about 81.525 litres. The result includes a consequence check
against an 80-litre threshold. The default plan is hypothetical and preserves
the branch. It uses the real engine even if no text is being generated.

Pass `sim --plan FILE` for a custom UTF-8 JSON object. A compact example is

```json
{
  "neutrino_tool": "sim_plan",
  "name": "Cistern",
  "mode": "hypothetical",
  "actions": [
    {"neutrino_tool": "fluid", "height": 1, "tank_area": 2, "outlet_area": 0.003, "seconds": 10}
  ],
  "queries": [
    {"id": "drained", "predicate": "fluid.volume_exceeds", "step": 1, "threshold": 80}
  ]
}
```

For a plan with `"mode": "stage"`, add `--commit` to save its effects on
the active story branch. Neutrino's own `/sim` composer command also accepts
plans. Its [multiphysics guide](https://github.com/colin1337x/neutrino/blob/main/docs/MULTIPHYSICS.md)
describes the solvers, budgets and branch behavior. Use `/sim budget` to inspect
the current limits.

## Manage sessions

| Command or option | Behavior |
| --- | --- |
| `doctor` | Check the Neutrino executable, local API credentials and selected model ID. |
| `start --story "Observatory"` | Start Tau and create a new story on this launch. Omit the flag to reopen the workspace. |
| `start --port 0` | Pick an available web port. The separate Neutrino gateway picks its own port unless `--gateway-port` is set. |
| `status` | Print the running session's URL, model and workspace, or report that it is stopped. |
| `stop` | Close the managed web process and gateway. The model server stays running. Use `--force` to interrupt generation. |
| `tui` | Run the Neutrino terminal client and gateway until Ctrl+Q. Start with `/story Observatory` and `/stats on` in an empty terminal workspace. |
| `--workspace PATH` | Select a different workspace JSON. Supply this path on every command for that session. |
| `--json` | Emit machine-readable launcher results. The interactive terminal still owns the screen in TUI mode. |

The default workspace is `~/.fyodor/neutrino/workspace.json`. A hidden sibling
directory holds launcher metadata and the session lock. Stop the browser session
before opening the same workspace in the terminal. Each session uses one writer.
The gateway and Tau listen on IPv4 loopback. The launcher gives the gateway
a fresh private token and passes the model key to the gateway through its
environment. The Tau URL itself has no password, so use this on a trusted
single-user machine. Neutrino's optional web research features can contact
outside services when used.

## Integration check

Run `node backend/tests/neutrino_fyodor.mjs` with Neutrino installed.
This starts a disposable local HTTP model double, an actual Neutrino gateway
and a temporary Tau workspace. It verifies authenticated streaming, roleplay,
simulation, workspace persistence and shutdown without loading a GPU model.

For a second pass with native Fyodor, supply the two built executables.
The test trains a tiny byte model, starts an isolated CPU server, loads the
exported GGUF and checks that the roleplay receives an assistant reply.

```powershell
node backend/tests/neutrino_fyodor.mjs --backend build/fyodor-backend.exe --trainer build/fyodor-train.exe
```
