# Fyodor desktop, terminal and command line

On the test PC open [the workbench folder](E:/fyodor-run/workbench). The [desktop launcher](E:/fyodor-run/workbench/Start-Fyodor-Split.cmd) enables the optional CUDA fork. The [terminal launcher](E:/fyodor-run/workbench/Start-Fyodor-TUI.cmd) opens the resource browser with a local `workspace.db` beside the launchers. It uses the `local` namespace. Select the same store and namespace from the CLI to share the data. The desktop manages its own database.

Open [the command-line launcher](E:/fyodor-run/workbench/Start-Fyodor-CLI.cmd) or open PowerShell in [the backend directory](E:/fyodor-run/workbench/backend) to use the CLI.

```powershell
.\fyodor.exe doctor
.\fyodor.exe help workspace
.\fyodor.exe --store ../workspace.db --namespace local overview
.\fyodor.exe tui --store ../workspace.db --namespace local
.\fyodor.exe train --backends
.\fyodor.exe train --backend pytorch --capabilities
.\fyodor.exe train --backend tensorflow --capabilities
.\fyodor.exe agent --help
.\fyodor.exe neutrino doctor
.\fyodor.exe monitor --metrics train.csv --snapshot --chart loss
```

See [the command guide](../backend/RESOURCE_CLIENT.md), [terminal navigation](../backend/TUI.md), [training monitor](../backend/docs/tui.md) and [training providers](../backend/training/README.md). Store operations use the shared C dispatcher. Top-level tools use fixed paths next to the executable. The launcher passes arguments without a shell.

## Companion and roleplay

Start a local model with `fyodor serve`, then open [Companion](E:/fyodor-run/workbench/Start-Fyodor-Companion.cmd). It can also use a hosted chat API. Choose a workspace with `-Workspace` and use a model ID with `-Model`. Use the [assistant guide](agent.md) for approvals, voice input and direct window actions. The [SillyTavern guide](sillytavern.md) explains authenticated streaming. The [Neutrino guide](neutrino.md) connects the local story and physics engine to Fyodor.

## Alternative llama.cpp mode

Terminal chat uses the pinned upstream llama.cpp libraries directly. The model loads once per interactive session. A new turn reprocesses the conversation and checks that the requested output still fits. Greedy text generation streams to the terminal. Press Ctrl+C during generation to stop. Use `/clear`, `/stats` and `/quit`. Use `--raw` for independent completions. A one-shot prompt prints the generated text to stdout and optional timing information to stderr.

```powershell
$model = 'E:/models/Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf'
.\fyodor.exe inspect $model
.\fyodor.exe chat --engine llama.cpp --model $model --device host-ffn --tokens 128 --stats
.\fyodor-tui.exe chat --model $model --device host-ffn --prompt 'What makes a useful validation set?'
```

For the desktop, start the optional local server in its own terminal and leave it running. Avoid loading another copy of the same large weights while it runs.

```powershell
.\fyodor.exe serve --model $model --device host-ffn --context 4096 --port 8080
```

In Settings select **llama.cpp**, use `http://127.0.0.1:8080/v1`, discover models, choose the ID and save. The server listens on loopback. Other local programs can access that port. Stop the server with Ctrl+C when finished. The managed desktop native runtime remains available by switching back to the local provider. The app keeps the hosted provider key separate from local server credentials.

The terminal client supports CPU by default and an optional CUDA attention split with host FFNs and tied embeddings. The server is a separate upstream Windows distribution (b10809) in its own directory. Server placement uses upstream options. The [four-model 64K measurements](FOUR_MODEL_PARITY.md) use a separate, fixed driver against the pinned control and optimized fork. Those measurements do not establish a speed or a context limit for interactive chat.

## Local build

Build the ordinary CMake targets `fyodor`, `fyodor-tui`, `fyodor-train`, `fyodor-plan`, `fyodor-bench` and `fyodor-backend`. For the optional training adapters use [setup_training.py](../scripts/setup_training.py) with the directory containing the trainer. The [packaging helper](../scripts/package_workbench.py) also expects this PC's completed [CUDA split](SPLIT_64K.md), [stock control](../integration/llama/stock/README.md) and upstream server distribution. It builds the [terminal chat executable](../integration/llama/chat.cpp) with the Windows GCC kit. Use a new destination for a new set of binaries. Supply `--desktop` with a matching release Tauri executable. The local package is unsigned.
