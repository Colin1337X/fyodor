# Fyodor desktop

The frontend is pure vanilla HTML, CSS, and JavaScript. Tauri 2 only supplies the cross-platform window, native file picker, installers, and C sidecar supervision. Inference requests travel directly from the webview to the authenticated loopback HTTP API.

## Function atlas

Open **Settings → Advanced options → Function atlas** or search for **Function atlas** in the quick switcher. Closing the graph takes you back to the same workspace and preserves unsaved settings. The app loads the bundled graph on demand, even when no model or source checkout is available.

The [checkout watcher](../scripts/function_atlas/README.md) updates an open graph when source files change. A desktop build outside the repository can follow a checkout using the absolute path in `FYODOR_ATLAS_ROOT`. The Vite development server provides updates only to a local, same-origin browser tab.

## Development

```sh
cmake -S .. -B ../build-cpu -DCMAKE_BUILD_TYPE=Release
cmake --build ../build-cpu --config Release --parallel
npm install
npm run desktop:dev
```

`prepare:sidecar` selects `build-cuda`, then `build-vulkan`, then `build-cpu`, and copies the backend and trainer into Tauri resources. Set `FYODOR_BACKEND_BIN` and `FYODOR_TRAIN_BIN` to use explicit executables. CUDA packaging includes the matching NVRTC/builtins DLLs and their license when available; CPU packaging has no CUDA dependency.

Use `npm run dev` for browser-only UI work. Set `VITE_FYODOR_URL` and `VITE_FYODOR_TOKEN` to connect it to an already running backend.

Set `NYA_CUDA_CUTLASS_LIBRARY` to a standalone `fyodor-cutlass.dll` to bundle it
and its adjacent `CUTLASS-LICENSE.txt`. Omitting this setting removes previous
generated CUTLASS copies. cuBLAS retains priority; CUTLASS is used when cuBLAS is
unavailable. `NYA_CUDA_CUTLASS=0` disables it; `=1` forces it for comparison. See
the [removable adapter documentation](../CUDA/cutlass/README.md).

## Installers

On Windows, `npm run desktop:build` builds the desktop executable with Tauri bundling disabled. The [custom Windows installer](../scripts/installer/README.md) packages the complete portable distribution for one user. It includes the desktop, terminal, CLI and trainer. Build on each target platform with its matching C executable. macOS and Linux use the native Tauri bundle formats for those platforms.

On Windows, the backend and trainer are supervised child processes with `CREATE_NO_WINDOW`; they do not open separate console windows. Launch the desktop with `--verbose` or `FYODOR_VERBOSE=1` to capture detailed backend diagnostics in the Logs view. The child readiness line and authentication token are consumed internally. Closing the desktop requests a safe training stop, waits for checkpoint/model saving, then shuts down the inference sidecar. A failed training save keeps the window open with the error log.

## Workspace

The workspace shows loaded models, runtime capabilities, and explicit CPU/CUDA/Vulkan controls. Provider selection is validated by the backend. Dense CUDA inference can use resident plans; selecting CUDA alone does not guarantee every architecture is accelerated. The API panel links the native, OpenAI-compatible and Anthropic-compatible routes. See [the backend API documentation](../backend/README.md#http-api-version-1) for request examples and compatibility limits.

Inspect opens reported model metadata and native execution shape without changing
the active model. Its raw tokenizer tool shows actual counts/IDs and downloads
complete validated results. See [model inspection](docs/MODEL_INSPECTION.md) for
bounds, observation lifetime and remaining registry contracts.

Chat preserves conversation history and supports bounded JSON import/export. Playground exposes sampling and speculative-decoding settings. Training uses the bundled trainer and local files. Native C supports random-init pretraining, CPT, SFT and DPO with full weights or LoRA where applicable. The native trainer accepts Unicode paths for datasets, base models, checkpoints, resume files and output models on Windows, including Korean and emoji filenames.

“Sequences per update” controls gradient accumulation (1–1024, default
1). Graph memory holds one sequence, or a chosen/rejected DPO pair, while
gradients accumulate before one optimizer update. Unequal sequences are weighted
by supervised token count; DPO averages pairs. Resume requires the same setting.
The loss trace reports the group objective, and live throughput includes all
processed input tokens. **Stop & save** finishes the current complete optimizer
update, writes the optional checkpoint and output GGUF, and exits. The UI shows
SAVING / STOPPING and disables repeat requests while the child remains alive.
Closing the window waits for the same save; a failed save leaves the app open.
Supply a new checkpoint path to preserve optimizer state for exact resume.
Without it, stopping still exports the model but cannot preserve AdamW moments.
Large merged exports may take time; there is no automatic timeout that kills
the trainer. OS force termination and power loss are not graceful stops.

### Use a local llama.cpp server

1. Start `llama-server` with a model on this computer. Open **Settings** and select **llama.cpp · local server** under **Chat and Playground provider**.
2. Enter the loopback base URL, normally `http://127.0.0.1:8080/v1`. Enter a key only if that server requires one. Choose **Find models** to request `/v1/models`, select an advertised ID and save.
3. Use the header to switch between discovered model IDs. Chat and Playground stream from `/v1/chat/completions`. **Stop** closes the request and retains partial text. Server-side cleanup depends on the server. Changing the server or key requires discovery again. The selected ID survives a restart. Reopen Settings to refresh the list.

The local server profile accepts loopback addresses only and refuses redirects. It keeps a separate key from both the native sidecar and the OpenAI-compatible provider. Endpoint keys stay in memory unless you explicitly opt into local storage, which stores them as plaintext. Agent tools use the OpenAI-compatible provider. Models, the memory inspector and the short benchmark still use the native sidecar. The optional llama-fyodor engine runs through that sidecar and has its own placement settings.

## Current interface

Agents saves endpoint profiles with explicit read-only tool choices and execution
limits. Runs show actual observations and reported usage, support Stop, and can
be saved/reloaded through the native resource store. Profiles start with no tools
enabled. See [the workflow, record formats, permission boundary and native service
handoff](docs/AGENTS.md); canonical native agents/workflows remain pending.

Workflows connects ordered text, native generation, output checks and saved Agent
steps with explicit input links. Saved runs retain actual outputs, reported
counters and pinned revisions; Stop prevents further scheduling. See [the workflow
guide and native service handoff](docs/WORKFLOWS.md). Execution currently lives in
the window; durable jobs, nodes and canonical workflow services remain pending.

Navigation groups Overview/Chat/Models under Use; Writing, Explore, Resources,
Datasets, Context, Playground and Training under Create; Agents/Workflows/Evaluations/Benchmarks/Logs under Run; and API access under Serve. The sidebar
collapses to icons; Ctrl/Cmd+backslash toggles it. Narrow windows use a keyboard
accessible navigation overlay, with Escape to close it. The header preserves
the selected model; the footer reports its actual compute provider and activity.

The header search button or Ctrl/Cmd+K opens a keyboard quick switcher for
workspaces, conversations and common actions. Explicit saved-title search opens
exact resource revisions with existing edit protection. See the
[workflow, bounds and verification](docs/QUICK_SWITCHER.md).

Settings offers the named Fyodor, Strawberry, Mint, Lavender and Catppuccin
palettes, system selection and retained legacy palettes. Claymorphic panels,
controls and recessed fields share semantic CSS tokens. Radius, fonts, spacing,
colors, density, motion, shadows and borders remain customizable.
The small local `public/appearance.js` script applies the palette before first
paint and stores appearance separately from sessions or credentials. No remote
fonts or frontend framework is required.

Writing supports projects/folders, characters, notes, revision previews and
linked world lore. Generation remains a preview until applied and saved; native
receipts record executed context and accepted output. Context grants remain
explicit. Resources supports local package import/export and generic editing.
Writing also imports UTF-8 Markdown/plain text into new drafts and exports current
drafts as `.md`/`.txt`; saved JSON packages remain a separate format. Ctrl/Cmd+S
saves from the editor, and explicit saved-version reload handles concurrent edits.
Generated prose has a wide review panel with exact proposed-text comparison,
actual counters/source attribution, raw preview download and draft-safe discard.
Receipt refresh and acceptance guards preserve the native permission/CAS boundary.

Writing, Resources and Explore revision previews offer a bounded read-only
comparison against the current editor, including unsaved text. See
[revision comparison](docs/REVISION_COMPARISON.md).

Explore now authors worlds and their lore through the existing native resource
store. It includes title/text editing, revision previews, conflict recovery,
export and deletion confirmation. Gameplay, canonical state, saves and branches
still need separate native contracts; the authoring view creates no mock state.

Maintenance and integration documentation:

- [Frontend architecture](docs/ARCHITECTURE.md): module ownership, lifecycle,
  persistence, writes, clay tokens, accessibility and test setup.
- [Explore authoring and API handoff](docs/EXPLORE.md): user flows, exact existing
  APIs, conflict/paging behavior and backend-owned gameplay requirements.
- [Writing UX reference and adaptation](docs/WRITING_UX.md): Snep-inspired editor
  composition, implemented controls and remaining native contract requirements.
- [Writing generation review](docs/WRITING_REVIEW.md): exact baseline/output,
  readable receipts, permission refresh, acceptance/provenance and review bounds.
- [Dataset Studio](docs/DATASET_STUDIO.md): formats, validation, reproducible
  transformations, provenance, split recovery and the explicit file handoff to
  Training. Direct dataset-resource training remains open.
- [Dataset sources](docs/DATASET_SOURCES.md): Writing/Explore revision selection,
  local chat snapshots, explicit corpus/SFT mapping, hashes and native Context
  ingestion requirements.
- [Context receipt inspection and ingestion](docs/CONTEXT_RECEIPTS.md): readable
  source usage, exact UTF-8/revision handling, permission-checked receipt sources
  and remaining full-resource/materialization requirements.
- [Evaluations](docs/EVALUATIONS.md): persisted test definitions/results, local
  model comparisons, actual counters, bounded checks and human review. Request
  timing remains distinct from native benchmarks and Training validation loss.
- [Evaluation datasets](docs/EVALUATION_DATASETS.md): reusable paged cases, UTF-8
  JSON interchange, exact training/test dataset revisions, explicit mappings,
  consecutive ranges and seeded sampling with construction provenance.
- [Frontend delivery map](docs/ROADMAP.md): implemented coverage, remaining work
  and contract checklist.

Choose a model file on Overview to preview a local GGUF before loading it.
The drawer shows a fresh-load estimate, current free capacity when available
and the provider's explanation of unsupported configurations. Preview and Reset
compare memory requirements without changing the actual provider or context.
Select the provider in Models. The most recent three GGUF paths are stored
locally. Use **Forget paths** in the recent list to clear them.

Chat and Playground use authenticated native streaming when the sidecar
advertises it. Stop requests cancellation of the active generation ID on
supporting backends and closes the stream. Earlier text stays visible.
Older sidecars retain complete responses. Remote OpenAI-compatible endpoints
can also stream, with Stop closing the client connection. Agent tool calls
continue to use complete responses. Both streams handle split UTF-8, multiline
records and bounded buffers. Stream updates touch one output node per animation
frame and respect manual scrolling. Set up to four local stop sequences in
Playground. Remote stop sequences are stored separately.

Editing or regenerating creates a new conversation and preserves the original.
Long chats initially render the latest 80 messages. Show earlier messages to
read more. The history button collapses desktop sessions. On narrow screens
the navigation drawer includes sessions. Memory shows last-request statistics
for this model in this window, including buffer allocations and execution
details when the engine reports them. These are not physical memory peaks.

Local generation defaults to nya. An available llama-fyodor companion can be
selected for this window in Models, Playground or Chat generation settings.
It uses CPU, greedy decoding, FP16 KV and no draft. Choosing nya restores
the sampling controls. Jobs in the footer opens current generation,
benchmark and training activity. Ctrl/Cmd+K also finds Jobs, Memory inspector
and Choose a local model. Stop & save remains in Training.

### Train with Native Fyodor

Open **Create → Training**. **Check devices** asks the bundled native
`fyodor-train --capabilities` which devices are available. Choose CPU or CUDA.
The CPU threads setting accepts 0 for automatic selection or 1–64 for an
explicit limit. You can change the thread count on resume.
See the [execution and correctness report](../backend/benchmarks/TRAINING_EXECUTION_20260925.md).

For a new model, select **Pretrain** and choose a UTF-8 text file. For continued
pretraining (CPT), supervised fine-tuning (SFT) and preference tuning (DPO),
choose a base GGUF. Use rank 0 for full training or a positive rank for LoRA.
SFT accepts tab-separated prompts and responses. DPO takes a prompt, chosen
response and rejected response on each tab-separated line.

For a frozen quantized base, select **Base weights → QLoRA**. This selects CUDA
and trains a separate GGUF adapter for use with the original model. QLoRA needs
a GPU with compute capability 8.0 or later and cuBLAS. **Check devices** queries
the native trainer. Older trainers report only CPU and CUDA availability, so
the desktop uses their CUDA status when the QLoRA flag is absent. Rank must
be 1–256. The initial settings use rank 4, context 96 and learning rate 0.00003.
The frozen GPU cache starts at 7,168 MiB within a 12,288 MiB total GPU budget.
Set the cache to at least 1 MiB and below the total budget to leave room
for activations and optimizer updates. The frozen CPU budget starts
at 12,288 MiB and the training memory budget at 4,096 MiB.
**Activations → Auto** leaves the choice to the trainer. It recomputes Gemma 4
activations to save VRAM and keeps LLaMA activations for backward. Choose
**Keep for backward** to disable recomputation or **Recompute** for Gemma 4.
Changing the base weight mode
clears save and resume paths to keep adapters and full models separate.

Choose a new `.gguf` output path and, optionally, new paths for a native
`.ckpt` checkpoint and metrics CSV. To resume, select the previous native
checkpoint and use the same model, data, objective, optimizer settings and
accumulation. The trainer validates checkpoint contents. Older framework
checkpoints cannot be converted by changing the extension. When opening a
workspace saved with another trainer, the desktop restores its native draft
if available. Otherwise it retains shared inputs and clears the old run paths.
**Stop & save** uses the trainer's control pipe. The status panel shows
progress and exit status.

An optional validation dataset enables held-out loss before training, at the
selected optimizer-update interval and at the end. The record limit selects a
fixed prefix (0 means all); data uses the current mode's format. Validation loss
shows its own step and record count separately from training loss. Evaluation
can be changed on resume and never updates weights or optimizer state. Stop
interrupts a validation pass between records and discards its partial result.
See [evaluation behavior and evidence](../backend/benchmarks/TRAINING_EVALUATION_20260925.md).

Training shows actual trainer log lines and a loss trace from reported
`step=... loss=...` values. Status polling updates telemetry without replacing
the configuration form. Launching training requires the desktop app. Logs have
source filtering, copy/clear and pause/resume automatic scrolling. The bounded
log text updates without replacing the toolbar.

Benchmarks imports `fyodor-bench` schema-1 JSON and runs a short greedy
diagnostic on a loaded model. It supports repeat trials, cancel, comparison
and JSON export. The diagnostic reports native decode timing and client
text-delivery gaps separately. Results stay in the current window unless
exported. This shorter diagnostic cannot qualify the 64K release target.

Choose **Run → Benchmarks → Import result** and select `comparison.json` or
`original.json` from the [four-model audit](../docs/FOUR_MODEL_PARITY.md).
The comparison recomputes median rates and speed ratios, shows reported
sequence and MTP group matches, and separates baseline parity from the
30 tok/s goal. Enable **Show the 30 tok/s goal** to rescale the bars. Expand
the timing and placement sections for trial values, acceptance, the four
filenames and SHA-256 values. A screened comparison also shows the original
medians and exclusion counts. The smaller `report.json` opens as a table.
Neither import authenticates the hardware or establishes a local release pass.

For a browser smoke test on Windows with Chrome or Edge, run
`node frontend/tests/native-browser.mjs build-c23/fyodor-backend.exe path/to/tinyllama-q4_k_m.gguf`
from the repository root. The script starts a private CPU sidecar, a
loopback Vite instance and a disposable browser profile. It checks the
preview, streamed generation, cancellation, drafts, benchmark lifecycle,
unload and mobile layouts. It uses TinyLlama Q4_K_M as the fixture and
expects enough continuation tokens to cancel the second request. Set
`FYODOR_QA_OUTPUT` to choose the capture directory.

Set `FYODOR_QA_PARITY` to the full audit JSON to add a responsive import
check, loopback model selection and streaming against a temporary HTTP
fixture, and training controls against a simulated Tauri command bridge.
The bridge exercises UI state and command payloads without launching a
trainer. Set `FYODOR_TEST_TRAINER` to the native trainer executable to include
process integration checks in the Rust supervisor tests.

With `FYODOR_QA_PARITY` set, you can also set `FYODOR_QA_LLAMA` to an
existing local server URL such as `http://127.0.0.1:8080/v1`. This adds
live model discovery and a short streamed chat in a disposable browser
profile. The server must already have a chat model loaded and allow
requests without a key. The test leaves this server running.

Optional cuBLAS packaging: set `NYA_CUDA_BLAS_LIBRARY` to an installed
`cublas64_13.dll` or `cublas64_12.dll` before `prepare:sidecar`. Its matching
cuBLASLt DLL is copied too. They are optional; the backend discovers adjacent
DLLs at runtime and retains native CUDA kernels if they are removed. This adds
substantial installer size, so builds without that variable omit them.

Validation: `node --test tests/ui.test.mjs` checks SSE framing, truncation and
size limits, inert model text, benchmark input and existing session bounds.
The September 11 browser pass exercised all eight screens across six palettes,
390px layouts, persistence, native generation/error recovery and remote
streaming/cancellation. [Screenshots and recorded checks](qa/stage3/results.json).
