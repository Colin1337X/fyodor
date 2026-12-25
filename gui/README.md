# Fyodor desktop

The desktop is a C17/C23 application using GTK 4.6 or newer. It links the same SQLite store and generation engine as the terminal tools. It runs locally by default. The desktop requires no browser, JavaScript runtime or Rust toolchain.

The prebuilt [Windows downloads](../scripts/installer/README.md) and [Mac apps](../scripts/release/README.md) include a private GTK runtime starting with Fyodor 0.5.1. Keep the Windows DLLs and `gtk` folder beside the desktop executable. On macOS copy the entire `Fyodor.app` bundle. Both resolve resources relative to the installed program, even when launched from a different directory.

## Build from the repository root

Install CMake 3.25+, a C compiler, pkg-config and the GTK development package. On Linux, Debian and Ubuntu provide `pkg-config libgtk-4-dev`. On macOS use `brew install pkgconf gtk4`. In MSYS2 UCRT64 on Windows, use the packages below and keep the UCRT64 bin directory on PATH when running the app.

```sh
pacman -S --needed mingw-w64-ucrt-x86_64-{gcc,gtk4,pkgconf,cmake,ninja}
```

```sh
cmake -S . -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DFYODOR_GUI=ON
cmake --build build-native --parallel
cmake --install build-native --prefix "$HOME/.local"
```

Use a different generator if Ninja is unavailable. Put the installation's `bin` on PATH, or run `build-native/fyodor` directly. Keep the launcher and both UI executables together. GTK runtime libraries and data files must remain available. CMake defaults to `FYODOR_GUI=AUTO` and builds the GUI when GTK is detected. Use `ON` to require it or `OFF` for a headless build.

Release builds discard unused code. GCC and Clang also optimize the desktop, terminal interface and SQLite for size while keeping the usual compute optimizations. Set `-DFYODOR_COMPACT_RELEASE=OFF` to compare with the compiler's default release settings. Debug and sanitizer builds skip these size options.

## Open a workspace

```sh
fyodor
fyodor gui
fyodor gui --store ./notes.db --namespace local
fyodor gui --model ./model.gguf
fyodor gui --page chat --model ./model.gguf
fyodor gui --page playground --model ./model.gguf --device cuda
fyodor gui --page chat --model ./model.gguf --engine taffy --device cuda
fyodor gui --page training
```

The CLI prompt, terminal and desktop share the **workspace** namespace by default. An explicit store wins over `FYODOR_STORE_PATH`. The parent of a custom path must exist. The standard desktop path stays the same across upgrades.

For local inference, `--device` selects a provider built into this copy of Fyodor (`cpu`, `cuda`, `vulkan`, `rocm` or `mlx`). A device argument alone selects the native nya engine. With the optional Taffy companion, use `--engine taffy` and either `--device cpu` or `--device cuda`. Explicit options override the corresponding preferences for that launch.

Choose the default nya device for future model loads in **Inference**. You can also pick a device in **Models** before loading a file, or use **Apply provider** on a loaded model. The header shows its selected provider. **Inference → Last generation** shows how a generation actually ran, including any fallback reason. The training device is separate.

| Platform | Default store |
| --- | --- |
| Windows | `%APPDATA%\ai.fyodor.desktop\workspace.db` |
| Linux | `$XDG_DATA_HOME/ai.fyodor.desktop/workspace.db` or `~/.local/share/ai.fyodor.desktop/workspace.db` |
| macOS | `~/Library/Application Support/ai.fyodor.desktop/workspace.db` |

## Desktop workspaces

Choose a page from the sidebar or press **Ctrl+K** to search. Searching for **updates**, **appearance** or **connections** also finds Settings. The desktop remembers the last page, window size and appearance for each workspace. At narrow widths, the menu and writing library open separately. Use the menu button or **Esc** to return.

Open any view directly with `fyodor gui --page NAME`. The page names below match the command line.

| Page | What you can do |
| --- | --- |
| `overview` | See the active local model, loaded model count, latest activity and last local generation's device, latency and throughput. |
| `models` | Open or drop model files, preview memory needs, load, unload and switch models. Inspect GGUF, SafeTensors and ONNX metadata, choose available compute providers, test a tokenizer or use a compatible CPU embedding encoder. A file can be inspected even when it cannot generate text. |
| `chat` | Search saved conversations, edit titles, branch or retry a turn, copy highlighted code, and import or export conversation JSON. **System** sets instructions and chat formatting. Enter sends and Shift+Enter adds a line. |
| `inference` | Choose Greedy, Balanced or Creative sampling, or tune the token limit, temperature, top P, top K, penalties, seed and up to four stop strings. Configure KV precision, a compatible loaded draft, GPU feed-forward layers or an available Taffy module. Inspect the last local generation's timing and cache use. |
| `playground` | Run a single prompt. **Insert draft** adds selected writing or the whole draft. Copy output, append to a draft or use it as a new note. These writing changes require an explicit save. |
| `writing` | Create notes, documents and projects. Browse folders, import and export text and review revisions. Generate, continue or rewrite a saved draft with local sources and lore. Preview, export, discard or apply the result before saving. If a revision changed elsewhere, **Save a copy** preserves your draft in a fresh note. |
| `resources` | Browse and edit local resources, compare revisions, restore a revision into a draft and transfer resource packages. |
| `explore` | Organize worlds, lore and saved states. |
| `context` | Select a principal, manage grants, preview retrieval under a byte budget, run permission-checked local generation and inspect receipts. |
| `tavern` | Choose Alpine, Midnight, Rose, Plain or a local image. Customize text, avatars and sampling, manage character cards, alternate greetings, personas, replies and lore. Import and export cards and JSONL stories. Generation runs locally. |
| `datasets` | Create a dataset from files, selected saved chats or workspace material, validate records, deduplicate or split them and send an exported file to Training. |
| `training` | Run pretraining, continued pretraining (CPT), supervised fine-tuning (SFT) or preference optimization (DPO). Select CPU or an available CUDA device, set adapter and validation options, follow loss and logs, and save or resume checkpoints. **Stop & save** finishes the current update first. |
| `evaluations` | Save test cases and checks, evaluate local models, inspect generated results and record manual reviews. |
| `agents` | Save an endpoint profile with turn and tool limits. The profile and task appear side by side when space allows. Permitted observations are runtime status, loaded model names and local time. Expand **Run trace** to inspect the result and select **Save run** to keep it. |
| `workflows` | Connect text, local generation, checks and saved agent revisions. Inspect step outputs and save runs. |
| `benchmarks` | Run the Moon decode diagnostic, launch `fyodor-bench`, compare reports or time a custom prompt. Import native, decode matrix and multi-model comparison JSON, inspect individual trials and export normalized results. |
| `logs` | Filter, pause, copy or clear the latest 500 desktop events. The training console holds detailed training output. |
| `api` | Start or stop a separate authenticated loopback backend. Its model registry is independent. Library sharing requires explicit opt-in. Keep the token private, including when using clipboard history. |
| `settings` | Change theme, spacing, accent, font and corners. Review [updates](../docs/UPDATES.md), inspect workspace paths, configure an endpoint and search the bundled Function atlas snapshot. |

### Local and connected use

Daily checks and automatic downloads are both off by default. Enable either daily checks alone or both options in **Settings → Updates**. Checks run while Fyodor is open. Manual checks always let you review the release before downloading. Fyodor verifies the package size and SHA-256 digest before you install it.

The desktop starts in local mode. The optional **Connections** section in Settings uses the `curl` executable on PATH. Select llama.cpp on loopback or an OpenAI-compatible base URL, provide a model ID or search the endpoint’s model list, then choose **Use endpoint**. Use HTTPS for remote hosts. **Test and list models** sends a request to the selected server. You can save or forget a profile without connecting. API keys and the enabled connection last only for this process. The connection applies to Chat and Playground, including conversation history when sending a message. An agent also requires a matching endpoint. **Return to local** switches back.

Local model selection and generation settings are shared across Chat and Playground. Settings take effect on the next request. Stop keeps already streamed text. Use `--model PATH` to select a local model on launch. It loads on first generation. To enable Taffy install a compatible module beside the binaries in `taffy/`. A process-level `FYODOR_SPLIT` overrides the next-launch CUDA preference. Training uses the bundled `fyodor-train` and the optional API service uses `fyodor-backend`.

Writing previews use the local context permissions. Choose the reader and grant access to the sources before generating. The workspace keeps the prompt, sources and output in a receipt even if you discard the preview. Applying a preview checks the original draft and receipt. Save to commit the revision. Lore selections persist, while story guidance lasts for the open dialog.

Writing and resource management are trusted local views of the workspace. Back up the library and its adjacent `.chats.db` and per-namespace `.ini` files while Fyodor is closed. Conversation history and Tavern data are in the chat database. Preferences include local paths and literal stop strings. For existing browser chats, export the conversation JSON and import it in Chat. The [browser client](../frontend/README.md) has separate browser storage.

| Shortcut | Action |
| --- | --- |
| Ctrl+K | Search pages, then press Enter to open |
| Ctrl+1 / Ctrl+2 / Ctrl+3 | Writing / Playground / Chat |
| Ctrl+N | New conversation in Chat, new note elsewhere |
| Ctrl+S / Ctrl+F | Save or search in Writing |
| Ctrl+B | Toggle navigation or the writing library |
| Ctrl+Enter / Esc | Send or generate / stop |

On macOS, Command works in place of Ctrl.

## Verification

`fyodor gui --smoke-test` exercises the desktop using temporary databases, including competing revisions, report round trips, Tavern preferences, update metadata, permission checks, dataset transformations, training options and the embedded code index. It leaves the API server and external connections off. Add `--model PATH` for short local generations in Playground and Chat. With a model and `--device`, it also runs the native benchmark helper and checks the execution paths. GPU tests fail on CPU fallback. A compiled GPU provider that cannot initialize during the initial probe returns 77. Run `ctest --test-dir build-native -R fyodor-gui --output-on-failure` on a graphical build. On headless Linux, use `xvfb-run -a build-native/fyodor gui --smoke-test`.
