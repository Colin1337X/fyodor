# Fyodor

A local AI workspace with a C model engine, a terminal workspace and a native GTK 4 desktop.

Run **`fyodor`** in a terminal to choose an interface. Enter `1`, `2` or `3`, type the interface name, or use a direct command.

| Command | What opens |
| --- | --- |
| `fyodor cli` | Interactive command prompt with `help`, `overview` and `menu` |
| `fyodor tui` | Terminal library with filtering, previews and revision history |
| `fyodor gui` | [Native desktop](gui/README.md) for chat, models, writing, datasets, training, evaluation and workflows |

Use `fyodor gui --page chat`, `fyodor gui --page models`, `fyodor gui --page inference` or `fyodor gui --page training` to open a workspace directly. Press **Ctrl+K** to search pages.

Choose a device in **Models** or use `fyodor gui --model ./model.gguf --device cuda` with a CUDA build. Check **Inference** for the actual execution path. The [native desktop](gui/README.md) also includes benchmark reports, Tavern scene and sampling presets, and optional [daily release checks](docs/UPDATES.md).

The three interfaces share a default workspace. Direct commands such as `fyodor doctor` and `fyodor train --capabilities` still run immediately. The native desktop links the C engine and SQLite store directly. The optional [browser client](frontend/README.md) runs separately.

## Installation and builds

For a desktop build, install GTK 4.6+, pkg-config and a C toolchain. See [platform dependencies and shortcuts](gui/README.md). With Ninja installed, build from the repository root.

```sh
cmake -S . -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DFYODOR_GUI=ON
cmake --build build-native --parallel
ctest --test-dir build-native --output-on-failure
./build-native/fyodor
```

Use `-DFYODOR_GUI=OFF` to build the terminal tools without GTK. The default `AUTO` enables the desktop when GTK is detected. Install the executables together with `cmake --install build-native --prefix PATH` and put the resulting `bin` directory on PATH.

[Download Fyodor](https://github.com/Colin1337X/fyodor/releases/latest) for Windows, Linux, macOS or Android. The [Windows installer](scripts/installer/README.md) can compile Fyodor for your CPU or install the prebuilt version. A portable ZIP is also available. For Android, install the signed APK and run the optional remote gateway on the computer hosting your models. See the [Linux and Mac installation guide](scripts/release/README.md) for architecture choices, desktop requirements and the separate CLI and terminal tools.

The [Linux and macOS source installers](scripts/source-install/README.md) check your CPU and compile Fyodor locally. Choose the full desktop or just the command-line tools. Use `--check` to preview the build settings.

## Models and tools

**Taffy** is Fyodor’s optional llama.cpp engine. Use `fyodor chat --engine taffy` with a packaged runtime to combine a 3-bit or 4-bit TurboQuant cache with a compatible draft model or a matching Gemma 4 MTP assistant. Taffy supports CPU and CUDA split execution. [Inference settings](docs/INFERENCE.md#configuring-taffy) explain how to combine these features and check which engine ran. The native nya engine remains the desktop default. The previous `llama-fyodor` name still works.

The Windows and Linux source installers check the NVIDIA GPU and CUDA toolkit and build a CUDA split module alongside the CPU engine when supported. For split inference, run `fyodor chat --engine taffy --device cuda --model model.gguf --prompt "Hello"`. Use `--device cpu` for CPU inference. See [Taffy builds](integration/llama/README.md) for requirements and diagnostics.

The [four-model llama.cpp comparison](docs/FOUR_MODEL_PARITY.md) covers the 31B model, MTP, image projector and Nomic embeddings running together at 65,536 input tokens. It checks output parity and speed against upstream separately from the 30 tok/s goal.

See the [31B CPU/CUDA split and 64K measurements](docs/SPLIT_64K.md) for the optional CUDA build of Taffy, Windows launch instructions and reproducible hardware benchmark.

The backend is written in C, with CPU execution and an optional Vulkan provider. Both compile without a CUDA directory or toolkit.

In the optional browser client, use **Models** to configure [KV compression, CUDA offloading, speculative decoding and a separate text encoder](docs/INFERENCE.md). Open [Tavern](docs/TAVERN.md) to import character cards, build world info and branch conversations. Under **Settings → Appearance → Customize appearance**, preview text and code fonts separately. Six font families ship with the app.

For remote chat, set up the [HTTPS and WSS gateway](scripts/remote/README.md) and [Android client](android/README.md). The gateway is optional. Model loading and workspace operations stay local.

See [backend/README.md](backend/README.md) for the architecture, supported models, CPU/Vulkan builds, API, configuration, ownership rules, tests, and current limitations.

Open **Settings → Advanced options → Function atlas** in the browser client to explore the codebase by language, follow callers and callees, and inspect dependencies. The [atlas guide](scripts/function_atlas/README.md) covers live updates and the standalone HTML report.

[Native Fyodor](backend/training/README.md) powers command-line training. Run `fyodor train --capabilities` to check CPU and CUDA availability. Train a small decoder from scratch or adapt a supported GGUF with continued pretraining, SFT, DPO or LoRA.

[Native QLoRA](backend/training/QLORA.md) trains a standalone GGUF adapter over a frozen quantized base on CUDA. Set separate GPU and host budgets for packed weights. Use a native `.ckpt` checkpoint to resume training.

Use [Companion](docs/agent.md) for local and hosted chat, reviewed workspace edits, terminal commands and one-shot Windows voice and desktop actions. Connect [SillyTavern](docs/sillytavern.md) to the streaming API or run a physics-backed [Neutrino](docs/neutrino.md) roleplay workspace.

The [command line](backend/RESOURCE_CLIENT.md) and [terminal workspace](backend/TUI.md) share resource management, filtering and revision history. Run `fyodor doctor` to check installed tools or `fyodor help` to find commands for training, model inspection, benchmarking and [llama.cpp chat](docs/WORKBENCH.md).

The browser [Resources library](backend/RESOURCE_HTTP.md) can access the same local store through authenticated HTTP. Set `FYODOR_STORE_PATH` when starting the standalone backend.

---
support me:

XMR: `84tKeiZnQmR5wyrL7DDnbTNmZcCQTDmrnjVjc9agtBeTAmHedC7B7beh3JtQb7vT1qbWtqjspUZfSc3LUDeXHShe4hSuddT`
