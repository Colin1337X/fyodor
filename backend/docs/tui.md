# Native terminal monitor

`fyodor monitor` opens the training and model dashboard. The equivalent entry
point is `fyodor-tui --monitor`. Running `fyodor-tui` by itself opens the
[resource workspace](../TUI.md). Both views use the shared terminal palettes.

## Follow a training run

Run Native Fyodor in one terminal. Check which devices the trainer can use,
then choose a fresh model and metrics filename for the run.

```powershell
fyodor train --capabilities
fyodor train --data corpus.txt --output model.gguf --metrics run.csv
```

Open the same metrics file in a second terminal. If the writer has yet to
create it, the dashboard will keep checking. The monitor only reads files.
Freezing the display or exiting leaves the training job running.

```powershell
fyodor monitor --metrics run.csv
fyodor monitor --metrics run.csv --chart validation --theme catppuccin-mocha
fyodor monitor --metrics run.csv --chart loss --snapshot --size 100x28
fyodor monitor --metrics run.csv --chart loss --zoom --snapshot --size 48x16
fyodor monitor --model model.gguf --metrics run.csv --view overview
```

The header shows Native Fyodor and the compute device. The optional `backend`
column may contain `native` or be empty. If omitted, the monitor assumes native
metrics. Recognized historical framework tags appear as **Archived CSV** for
read-only viewing. The monitor skips unrecognized tags. A change in source or
a repeated or decreasing step starts a fresh history so earlier validation
scores and graph points stay with their original run.

The summary shows the latest completed step, its loss and tokens per second.
The rolling panel uses up to ten completed updates. It shows the arithmetic
mean of their individual rates, their minimum training loss with its step
number, and the direction of change between the first and last loss in
that window. A short run also shows a recent step table when space allows.
Narrow windows prioritize the current values and use a compact summary.
Press `z` or launch with `--zoom` to keep the latest step, loss and throughput
above an expanded graph. This makes the graph available even at 48×16.
Press `z` again to restore the details. Long paths keep the filename visible.

Validation stays visible with the step at which it was measured. Learning
rate, gradient norm and device usage, capacity and peak appear when available.
Capacity is the trainer's reported budget. Missing values leave gaps on the
graph, and zeroes remain visible. Graphs use one column per update, scaled
to the visible values. Use `g` and `G` to cycle in either direction, or choose
`--chart loss|rate|gradient|memory|validation|learning` at launch.

The monitor reads at most the last 64 KiB of rows and retains the latest 192
samples. It waits for complete lines, rejects malformed or nonfinite metrics
and clears old samples if the file disappears. A one-second monotonic timer
drives refreshes independently of input. Explicit refresh and file selection
take effect immediately. Pausing suspends metric reads.

## Inspect a model

```powershell
fyodor inspect model.gguf
fyodor monitor --model model.gguf --view model
fyodor-tui --monitor --model model.gguf --snapshot
```

Inspection validates the container and shows its size, architecture,
tensor and metadata counts, format version and data offset. It reads
metadata synchronously without loading weights into a model context.
Failures clear previous details and distinguish unreadable files, malformed
containers, unsupported formats or versions and inspection resource limits.
A failed inspection in snapshot mode prints the error and exits with code 1.
Invalid arguments return 2. A missing metrics file is a waiting state.

## Navigation and output

| Keys | Action |
| --- | --- |
| `1`, `2`, `3` | Show overview, model or training |
| Tab, arrows, `h j k l` | Cycle views |
| `m`, `o` | Start editing a metrics or model path |
| `g`, `G` | Next or previous graph |
| `z` | Toggle the expanded training graph |
| Space, `r` | Freeze or resume updates, refresh |
| `t` | Cycle themes |
| `:`, `/` | Edit a command |
| `?`, Escape | Show help, dismiss help or cancel an edit |
| `q`, Ctrl-C | Exit |

The command bar accepts `open PATH`, `metrics PATH`, `overview`, `model`,
`training`, `pause`, `refresh`, `chart NAME`, `theme ID` and `quit`. Enter paths
literally, including spaces. Commands never invoke a shell. Tab completes
built-in words and displays ambiguous matches. Enter runs the command.
Up and Down recall the last 16 submitted commands and restore the draft
on returning past the most recent one. History is held in memory for this
session. Ctrl-W deletes a word and Ctrl-U clears the active edit.
The end of long input stays visible with a `<` marker for a clipped prefix.
Unicode width uses a CJK and emoji approximation with placeholders for
combining marks. Incomplete Windows UTF-16 pairs are discarded on navigation.

Choose a startup view with `--view overview|model|training`. Without that
option, `--chart` or `--zoom` opens training, otherwise the last file option chooses the
view. Snapshots use plain UTF-8 at 100×28 by default. The optional
`--snapshot --size COLSxROWS` accepts 48×16 through 240×80. Interactive
terminals resize within those limits and show a notice when too small.
The monitor restores terminal modes and the alternate screen on normal
exit and handled interruption.

`FYODOR_THEME` selects the initial palette. `--theme ID` overrides it.
Use `--themes` to list IDs or `--licenses` for attribution.
`--color auto|truecolor|256|16|none` selects terminal color support.
Auto checks `COLORTERM`, `TERM` and `NO_COLOR`. An explicit mode overrides
detection. Snapshots always omit escape sequences.

## Design provenance

Original Fyodor C implementation, without copied project source. Interaction
inspiration: [lazygit](https://github.com/jesseduffield/lazygit) keyboard panels;
[btop](https://github.com/aristocratos/btop) compact telemetry and graphs;
[Bubble Tea](https://github.com/charmbracelet/bubbletea) state/event/view separation;
[Lip Gloss](https://github.com/charmbracelet/lipgloss) styled layout; and
[k9s](https://github.com/derailed/k9s) command and help navigation.

## Validation

`tui-state-render` checks navigation, Unicode command editing, overflow handling,
CSV partial writes, malformed/nonfinite rows, pause/restart, bounded large-file
tailing, terminal control sanitization, and thousands of dimension/view
combinations including extreme finite graph values. Theme tests cover palette switching, invalid
IDs, all shared palettes at 16/256/true color, and plain-output sanitization.
`tui-monitor-theme-cli` checks shared palette and license listings, compact
snapshots, option validation, archived CSV compatibility, rolling values, inspection
failures and environment overrides through the executable. `tui-snapshot`
checks the plain executable path.

## Earlier validation records

The original executable and theme tests passed in GCC C17 CPU and GCC C23
CUDA/Vulkan-enabled builds. The state/render test additionally passes under
Clang ASan/UBSan on Windows. ConPTY checks cover initial
render, help, idle rendering, q, and Ctrl-C cleanup. A real Gemma4 12B GGUF
inspection reports 667 tensors and 43 metadata entries.

The physical-removal build also passes all 79 registered tests (four expected
ROCm/MLX hardware skips) with optcpp and CUDA template directories absent,
including the monitor theme CLI test and training/export/inference workflows.

POSIX input keeps one byte of lookahead: a character immediately after Escape,
or a new key after malformed UTF-8, is preserved for the next event. Common
CSI/SS3 key sequences are consumed through their final byte (bounded to 64 bytes);
unsupported Delete/Home/function-key suffixes are not inserted as command text.
The plain C decoder has byte-stream regression coverage under C17 and C23,
including Unicode bounds, malformed input recovery and modified arrow keys.
The byte-stream checks run on Windows too. On Unix, CTest also registers
`tui-monitor-posix-pty`: it launches the actual monitor in a private PTY, sends
rapid Escape/command input, malformed UTF-8 before Enter, an unsupported Delete
sequence and a Unicode path, then verifies successful exit and exact terminal
mode restoration. Both C17 and C23 builds passed this PTY test and the state,
snapshot and CLI checks on Ubuntu 26.04 WSL with GCC 15.2.0, optional C++ and all
GPU backends disabled. The vendored SQLite build emitted a GCC string-overread
warning; the builds completed and Fyodor's strict-warning targets passed.

The resource browser (`fyodor-tui --store PATH --namespace NAME`) also decodes
POSIX CSI/SS3 arrow sequences, including modified arrows. Unsupported complete
sequences such as Delete are consumed without inserting their suffix into a
command. A normal key immediately after Escape is retained for the next event.
Decoding is bounded to 64 bytes and pending input resets on terminal entry.
`application-tui-posix-pty` exercises actual resource selection with Down/Up,
command editing, rapid Escape recovery, and terminal restoration. It reproduced
wrong-resource selection in the original executable and passes with the fix
under Linux C17/C23. The parser, workflow and Windows ConPTY checks also pass.
This does not add training start/cancel/resume or asynchronous generation.

The resource browser's Windows console adapter combines valid UTF-16 surrogate
pairs before UTF-8 encoding, so supplementary characters can be entered in
commands. Cancellation, navigation, and ordinary intervening characters clear
incomplete pairs; orphaned low surrogates are ignored. The private Windows
console regression covers emoji entry, cancellation and arrow interruption.
Display remains ASCII-escaped as documented for the resource browser.

### Resource browser page navigation

Page Up and Page Down move by the visible content height within the current
resource page or detail/command output. Home and End jump to its beginning or
end. `n` still fetches the next resource page; these keys do not issue additional
store requests. While editing, Up/Down recalls command history; other navigation
key codes are ignored rather than inserted as escape-sequence suffixes. POSIX CSI/SS3 Home/End and numeric tilde
variants are supported, alongside Windows console virtual keys.

Linux C17/C23 parser, workflow and real-PTY checks pass, including a long resource
and list boundary movement. Windows parser, workflow and private-console checks
also pass, including Home/End and Page Up/Down in detail output. No Go or Rust
runtime is introduced.

Command entry keeps the cursor visible when the escaped line exceeds the
terminal width. A `<` or `>` marks a hidden prefix or suffix. The full command
stays intact. Clipping respects complete printable byte escapes, and Backspace
updates the visible tail. Linux C17/C23 PTY tests and the Windows private-console test
cover long input, editing and cancellation; parser tests cover exact widths,
small widths and escaped control/non-ASCII bytes.

### Resource browser command history

Up/Down in command entry recalls the last 16 submitted commands. Returning past
the newest entry restores the draft; recall does not execute anything. Enter
submits the recalled or edited line and Escape cancels. Consecutive duplicate
submissions collapse. Empty, cancelled and overlong discarded input is not saved.
Quoted input is retained before argument parsing, including commands with syntax
errors so they can be corrected. History is memory-only for the current session.

Ctrl-U clears the active line; Ctrl-W removes trailing spaces and the preceding
space-delimited word without splitting UTF-8 characters. Both controls recover
from overlong input and leave submitted history intact. Windows private-console
and Linux real-PTY tests cover clearing and Korean/emoji word removal; the PTY
test also checks clearing an overflowed line before submitting a new command.
While command entry is active, the bottom row shows a width-clipped shortcut
hint for submission, cancellation, history and line/word editing.

An overlong draft retains its rejection state when restored after history
navigation, preventing accidental execution of its truncated prefix. Windows
private-console checks cover recall, quoted input and draft restoration. Linux
C17/C23 real-PTY checks additionally cover duplicate suppression, bounded history,
cancellation and overflow recovery. Parser and workflow checks pass alongside
the interaction tests. This uses ordinary C without new runtime dependencies.
