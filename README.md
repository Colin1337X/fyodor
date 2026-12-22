# Fyodor

A desktop AI workspace with an independent native model backend.

[Download Fyodor](https://github.com/Colin1337X/fyodor/releases/latest) for Windows, Linux, macOS or Android. The [Windows installer](scripts/installer/README.md) can compile Fyodor for your CPU or install the prebuilt version. A portable ZIP is also available. For Android, install the signed APK and run the optional remote gateway on the computer hosting your models. See the [Linux and Mac installation guide](scripts/release/README.md) for architecture choices, desktop requirements and the separate CLI and terminal tools.

The [Linux and macOS source installers](scripts/source-install/README.md) check your CPU and compile Fyodor locally. Choose the full desktop or just the command-line tools. Use `--check` to preview the build settings.

**Taffy** is Fyodor’s bundled llama.cpp engine. Select it in **Models** to combine a 3-bit or 4-bit TurboQuant cache with a compatible draft model or a matching Gemma 4 MTP assistant. Taffy supports CPU and CUDA split execution. [Inference settings](docs/INFERENCE.md#configuring-taffy) explain how to combine these features and check which engine ran. The native nya engine remains the desktop default. The previous `llama-fyodor` name still works.

The Windows and Linux source installers check the NVIDIA GPU and CUDA toolkit and build a CUDA split module alongside the CPU engine when supported. For split inference, run `fyodor chat --engine taffy --device cuda --model model.gguf --prompt "Hello"`. Use `--device cpu` for CPU inference. See [Taffy builds](integration/llama/README.md) for requirements and diagnostics.

Open **Settings → Updates → Check for updates** to find the latest desktop release. Fyodor checks GitHub on request, selects the package for this installation and verifies the download before showing its location. [Update instructions](docs/UPDATES.md) cover regular, portable and source installations.

The [four-model llama.cpp comparison](docs/FOUR_MODEL_PARITY.md) covers the 31B model, MTP, image projector and Nomic embeddings running together at 65,536 input tokens. It checks output parity and speed against upstream separately from the 30 tok/s goal.

See the [31B CPU/CUDA split and 64K measurements](docs/SPLIT_64K.md) for the optional CUDA build of Taffy, Windows launch instructions and reproducible hardware benchmark.

The backend is written in C, with CPU execution and an optional Vulkan provider. Both compile without a CUDA directory or toolkit. Tauri can launch the backend while the frontend communicates directly over authenticated local HTTP.

Use **Models** to configure [KV compression, CUDA offloading, speculative decoding and a separate text encoder](docs/INFERENCE.md). Open [Tavern](docs/TAVERN.md) to import character cards, build world info and branch conversations. Under **Settings → Appearance → Customize appearance**, preview text and code fonts separately. Six font families ship with the app.

For remote chat, set up the [HTTPS and WSS gateway](scripts/remote/README.md) and [Android client](android/README.md). The gateway is optional. Model loading and workspace operations stay local.

See [backend/README.md](backend/README.md) for the architecture, supported models, CPU/Vulkan builds, API, configuration, ownership rules, tests, and current limitations.

Open **Settings → Advanced options → Function atlas** in Fyodor to explore the codebase by language, follow callers and callees, and inspect dependencies. The [atlas guide](scripts/function_atlas/README.md) covers live updates and the standalone HTML report.

[Native Fyodor](backend/training/README.md) powers desktop and command-line training. Run `fyodor train --capabilities` to check CPU and CUDA availability. Train a small decoder from scratch or adapt a supported GGUF with continued pretraining, SFT, DPO or LoRA.

[Native QLoRA](backend/training/QLORA.md) trains a standalone GGUF adapter over a frozen quantized base on CUDA. Set separate GPU and host budgets for packed weights. Use a native `.ckpt` checkpoint to resume training.

Use [Companion](docs/agent.md) for local and hosted chat, reviewed workspace edits, terminal commands and one-shot Windows voice and desktop actions. Connect [SillyTavern](docs/sillytavern.md) to the streaming API or run a physics-backed [Neutrino](docs/neutrino.md) roleplay workspace.

The [command line](backend/RESOURCE_CLIENT.md) and [terminal workspace](backend/TUI.md) share resource management, filtering and revision history. Run `fyodor doctor` to check installed tools or `fyodor help` to find commands for training, model inspection, benchmarking and [llama.cpp chat](docs/WORKBENCH.md).

The desktop [Resources library](backend/RESOURCE_HTTP.md) uses the same native
store for documents, notes and resource packages through authenticated local HTTP.

See [frontend/README.md](frontend/README.md) for the pure vanilla HTML/CSS/JS desktop interface, C sidecar integration, and cross-platform installers.

Quick CPU build:

```sh
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu --config Release --parallel
ctest --test-dir build-cpu -C Release --output-on-failure

cmake -S . -B build-cuda-c23 -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda-c23 --config Release --parallel
ctest --test-dir build-cuda-c23 -C Release --output-on-failure
```

---
support me:

XMR: `84tKeiZnQmR5wyrL7DDnbTNmZcCQTDmrnjVjc9agtBeTAmHedC7B7beh3JtQb7vT1qbWtqjspUZfSc3LUDeXHShe4hSuddT`
