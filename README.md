# Fyodor

A desktop AI workspace with an independent native model backend.

The [four-model llama.cpp comparison](docs/FOUR_MODEL_PARITY.md) covers the 31B model, MTP, image projector and Nomic embeddings running together at 65,536 input tokens. It checks output parity and speed against upstream separately from the 30 tok/s goal.

See the [31B CPU/CUDA split and 64K measurements](docs/SPLIT_64K.md) for the optional llama-fyodor engine, Windows launch instructions and reproducible hardware benchmark.

The backend is written in C, with CPU execution and an optional Vulkan provider. Both compile without a CUDA directory or toolkit. Tauri can launch the backend while the frontend communicates directly over authenticated local HTTP.

See [backend/README.md](backend/README.md) for the architecture, supported models, CPU/Vulkan builds, API, configuration, ownership rules, tests, and current limitations.

Choose Native Fyodor, PyTorch or TensorFlow for [training](backend/training/README.md). All three providers support CPU and CUDA, scratch pretraining, continued pretraining, SFT, DPO and LoRA with GGUF export.

The [RTX 5060 Ti training results](backend/training/BENCHMARK.md) compare 21 CUDA jobs using the same small decoder and datasets.

[QLoRA with CPU/GPU offload](backend/training/QLORA.md) trains adapters directly on a packed GGUF in PyTorch CUDA. The guide includes Gemma 4 31B Q4_K_M measurements on a 16 GiB RTX 5060 Ti.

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
