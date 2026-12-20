# Fyodor function atlas

In Fyodor, open **Settings → Advanced options → Function atlas** or use the quick switcher. Select a language, then a function to follow its callers, callees and callbacks. Press `/` to search or `Esc` to go back. The desktop includes an offline graph. For the standalone browser version, generate `fyodor-function-atlas.html` in the repository root using the commands below.

## Automatic updates

While the watcher runs, a local Vite session or a desktop app launched from the checkout follows the latest graph. To connect a separately installed desktop app, set `FYODOR_ATLAS_ROOT` to the absolute checkout directory before launching it. The app accepts compressed graph data from the watcher and keeps its own viewer code. Closing the atlas stops update checks. Stopping the watcher leaves the current view available until you close it.

On this Windows machine, double-click [Start-Function-Atlas.cmd](../Start-Function-Atlas.cmd) to start the watcher and open the graph. Running the launcher again reuses the same watcher. The process stays active until you stop it or sign out. No service, login task or web server is installed.

The watcher groups saves, reindexes changed language groups and atomically replaces the HTML. Visible tabs check a local status stylesheet every two seconds. The page restores the selected function by path, name, kind and nearest line. A background reconciliation checks optional library sources and missed events every 90 seconds.

### Standalone mirror

To publish a second live HTML file on another drive, choose an existing folder and an unused filename matching the example. Move any earlier manual copy aside first.

```powershell
node scripts/function_atlas/atlas.mjs mirror E:\fyodor-function-atlas.html
```

This starts or reuses the same watcher. It records the destination in the checkout’s ignored `.tools/function-atlas/mirror.json` and keeps both HTML files up to date across watcher restarts. Open the mirror directly in a browser. The map, search and exports work offline. Source links point to this checkout. If the drive disconnects, the desktop and repository page keep updating and the watcher retries the mirror on its next heartbeat.

After signing in again, start the watcher from the launcher or run `node scripts/function_atlas/atlas.mjs start`. Use `node scripts/function_atlas/atlas.mjs mirror off` to stop publishing the second file and keep its last snapshot. A copy moved to another location stays offline. The mirror includes the absolute checkout path and can include untracked sources, so keep it local.

The repository contains the viewer and scanners, so their functions also appear in the graph. Edits to the watcher itself take effect after a restart. Use the watcher only with a trusted checkout. The watcher runs the scanner scripts in this directory as your user.

## Setup and controls

A fresh checkout needs Git, Node.js 22 or later, npm and PowerShell. The scanners read C, C++, C#, CUDA, JavaScript and Rust as text through precompiled WebAssembly grammars. From the repository root, install the local dependencies once and start the watcher.

```powershell
npm ci --prefix scripts/function_atlas --ignore-scripts
node scripts/function_atlas/atlas.mjs start --open
```

| Command after `atlas.mjs` | Action |
| --- | --- |
| `status` | Check the local process and last build |
| `stop` | Stop the watcher and retain the latest graph |
| `watch` | Watch in the foreground until stopped |
| `build` | Force a full rebuild, including when the watcher is already active |

If a build fails, the previous HTML stays available and the watcher retries. The background log is in `.tools/function-atlas/watch.log`. The same directory holds generated indexes and the status stylesheet. Installed packages stay inside the ignored `scripts/function_atlas/node_modules` directory.

## Updating the bundled graph

The app builds from the checked-in `snapshot.json.gz` and the shared viewer. A normal frontend build needs no scanner installation. The standalone HTML is local and can include untracked work. To publish a refreshed graph, stage the intended source changes first. From the repository root run

```sh
node scripts/function_atlas/atlas.mjs snapshot
git add scripts/function_atlas/snapshot.json.gz
```

The snapshot command scans an isolated copy of the Git index and records its source fingerprint. It uses locally available dependency sources for external call details. It leaves the live graph and watcher running independently.

## Coverage

The scanners read tracked and non-ignored working-tree sources in the supported formats listed in [atlas.mjs](atlas.mjs). Tests, archives and vendored SQLite can be hidden independently. File-scope calls have their own nodes. Links are static estimates. Conditional compilation, callbacks, macros and dynamically resolved methods can produce uncertain or missing links. The help panel lists parsing issues and the source fingerprint.

Library tracing includes SQLite source and direct calls in matching entry points from available llama.cpp, GGML, MTMD and Tauri or Rust sources. Set `FYODOR_LLAMA_SRC` before starting the watcher to select a local llama.cpp checkout. Otherwise the scanner checks the control path in `FYODOR_INTEGRATION_CONFIG`, defaulting to `E:/fyodor-run/integration.json`. JavaScript packages come from `frontend/node_modules` and Rust packages from the local Cargo registry using the locked versions. An unavailable body ends at its API symbol.
