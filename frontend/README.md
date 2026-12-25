# Fyodor browser client

This standalone web client uses HTML, CSS and JavaScript. The [native C desktop](../gui/README.md) has its own build and UI. The browser client retains the broader browser workflows and their existing local storage. Native process management and OS file pickers are unavailable in the browser.

## Development

Start `fyodor-backend` separately and set `VITE_FYODOR_URL` and `VITE_FYODOR_TOKEN` in the environment of a local development server. Keep this server private. The token is available to the browser. For resource operations, set `FYODOR_STORE_PATH` before starting the backend.

Run the following from `frontend`.

```sh
npm ci
npm run dev
```

Use `npm run build` for a browser build. The optional `prepare:sidecar` script stages backend tools in `build-browser/backend` for separate testing. Use `FYODOR_BACKEND_BIN` and `FYODOR_TRAIN_BIN` to override the build locations.

Open **Settings → Advanced options → Function atlas** in the browser. See the [checkout watcher](../scripts/function_atlas/README.md) for live updates.

## Workspace

The workspace shows loaded models, runtime capabilities, and explicit CPU/CUDA/Vulkan controls. Provider selection is validated by the backend. Dense CUDA inference can use resident plans; selecting CUDA alone does not guarantee every architecture is accelerated. The API panel links the native, OpenAI-compatible and Anthropic-compatible routes. See [the backend API documentation](../backend/README.md#http-api-version-1) for request examples and compatibility limits.

Inspect opens reported model metadata and native execution shape without changing
the active model. Its raw tokenizer tool shows actual counts/IDs and downloads
complete validated results. See [model inspection](docs/MODEL_INSPECTION.md) for
bounds, observation lifetime and remaining registry contracts.

Chat preserves conversation history and supports bounded JSON import/export. Playground exposes sampling and speculative-decoding settings. For training, use [the native CLI](../backend/training/README.md).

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

Local generation defaults to nya. The bundled Taffy CPU engine can be
selected in Models, Playground or Chat generation settings.
It uses CPU, greedy decoding, FP16 KV and no draft. Choosing nya restores
the sampling controls. Jobs in the footer opens current generation,
benchmark and training activity. Ctrl/Cmd+K also finds Jobs, Memory inspector
and Choose a local model. Stop & save remains in Training.

### Training and benchmarks

Use `fyodor train --capabilities` to check supported devices. The browser can display training settings and metrics. Start the trainer from the [command line](../backend/training/README.md).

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
fixture, and training controls against a simulated host. This check exercises UI state and command payloads without launching a trainer.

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
