# Fyodor terminal workspace

The native `fyodor-tui` executable provides resource browsing, local chat and a
[model and training monitor](docs/tui.md). The resource browser uses the
[shared CLI dispatcher](RESOURCE_CLIENT.md) and store directly. It runs in C
and keeps your commands and active search in memory for the session.

```powershell
fyodor-tui --help
fyodor-tui --store C:\work\workspace.db --namespace workspace --theme fyodor-dark
fyodor-tui --store C:\work\workspace.db --namespace workspace --filter draft
fyodor-tui chat --model E:\models\model.gguf --tokens 128 --engine taffy --device cpu
fyodor-tui --monitor --metrics training.csv
```

The store's parent directory must exist. The resource workspace has trusted
local administrator access. Choosing a namespace does not authenticate a
principal. Scoped `context` commands check the supplied principal's grants.

## Chat locally

The bundled [Taffy engine](README.md#taffy-inference-engine) runs inside the
terminal process. Use `/stats` to toggle timing, `/clear` to reset the
conversation and `/quit` to leave. Add `--prompt "Your question"` for a
single reply. With `--raw`, each prompt is independent and Fyodor skips
the chat template. Use `fyodor doctor` to verify the installation.

The CLI and TUI accept the same Taffy options. For example, to sample
reproducibly with a smaller cache, run

```sh
fyodor-tui chat --engine taffy --model model.gguf --temperature 0.7 --top-p 0.95 --top-k 40 --seed 42 --threads 6 --batch 256 --kv-type q8_0 --stats
```

Use `--gpu-ffn-layers N` to move the last N feed-forward layers to CUDA.
For speculative decoding, set `--draft-model FILE` to a tokenizer-compatible
text model or a matching Gemma 4 MTP assistant. `--speculative-tokens N`
sets the proposal window from 1 to 32 tokens. The default is 4.

To use a Gemma 4 assistant with a 4-bit TurboQuant cache on CUDA, replace
both paths with your local GGUF files. For CPU, change `--device cuda` to
`--device cpu`.

```sh
fyodor-tui chat --engine taffy --device cuda --model gemma4-12b.gguf --draft-model mtp-gemma-4-12B-it.gguf --speculative-tokens 2 --kv-type turboquant4 --stats
```

Leave `FYODOR_LLAMA_PAGE_SIZE` unset or set it to `0` for direct Taffy
speculation and TurboQuant. Both `turboquant3` and `turboquant4` work
with a draft or MTP. With a CUDA split the entire packed target cache
and the MTP assistant run on the GPU. An ordinary draft stays on CPU.
For FFN-only offload, leave `FYODOR_SPLIT` unset, omit `--device` and
pass `--gpu-ffn-layers N`. This keeps the cache and MTP on CPU.
A numeric `FYODOR_SPLIT` already controls FFN placement, so omit
`--gpu-ffn-layers` with that split.

Use `--stats` to check the actual engine, KV format, proposal acceptance
and verification batches. A compatible older library may route a request
to nya and print a notice. Omit `--threads` and `--batch` for delegated
runs. Direct Taffy speculation accepts `--presence-penalty` and
`--frequency-penalty`. Set both to zero for nya speculation.
See `fyodor help chat` for ranges.

If `fyodor doctor` reports the Taffy CUDA split as ready, use
`--engine taffy --device cuda` to move attention to the GPU while keeping
feed-forward projections on the CPU. A preconfigured `FYODOR_SPLIT` layer
count takes precedence. Use `--device host-ffn` to force the attention split
or `--device cpu` to keep the whole model on the CPU.

When a separate llama.cpp chat executable is installed, it remains the
default for terminal chat. Use `--engine taffy` to select Taffy explicitly
or `--engine llama.cpp` to select the separate executable.

## Follow native training

Use `fyodor train --capabilities` to check CPU and CUDA availability. Start a
Native Fyodor run with `--metrics training.csv` in a separate terminal. Open
`fyodor-tui --monitor --metrics training.csv` to view loss, throughput and
validation progress. The monitor reads completed CSV rows and leaves the
trainer running when you close it. See the [monitor guide](docs/tui.md) for
graphs, snapshots and archived metrics.

## Find and read a resource

The list shows each title, type and revision. At 95 columns by 14 rows or
larger, moving the highlight opens a live preview alongside the list. Smaller
screens keep the full list and open the reader with Enter. The minimum size is
45 by 8. The reader wraps long lines, including JSON, and shows the current row
and revision timestamp in UTC.

| Key | Action |
|---|---|
| `j`, `k` or arrows | Move between rows or scroll the reader |
| Page Up, Page Down, Home, End | Move by screen or jump to the first or last row |
| `n`, `p`, `r` | Next page, previous page or reload from page one |
| `/` | Edit the search string, then Enter to apply it or Esc to cancel |
| Enter or Right | Read the latest stored content |
| `h` | Show the 20 newest revisions |
| `[`, `]` | Step through older or newer revisions without modifying them |
| `m` | Switch between content and metadata with provenance |
| `e` | Prepare the selected revision's package export in the command line |
| `a` | Prepare a new note. Type a title and optional body, then Enter to create it |
| `b`, Left or Esc | Return to the list. Esc from the list clears the search |
| `:` | Open the native command line |
| `?`, `t`, `q` | Show keys, cycle themes or quit |

Search matches title, type or canonical URI across the entire namespace. It
ignores ASCII case and compares other UTF-8 bytes exactly. Search runs on
submission. It walks pages of summaries and stops when it knows whether a next
page exists. A sparse match can require scanning the whole namespace. Each
screen holds at most 20 matches in URI order. The browser saves cursors for
previous pages. Concurrent writes can change the list, so use `r` to refresh.

## Run commands

Press `:`, then type the command without the executable or workspace flags.

```text
overview
help resource
resource create note "Ideas" "First draft"
resource list
context search PRINCIPAL query
```

Tab inserts the selected URI at the cursor. Try typing `resource history `
with the trailing space and pressing Tab. Enter submits and Escape cancels.
Left, Right, Home and End move within a line. Ctrl-U clears the entry and Ctrl-W
erases the preceding word. Up and Down recall the latest 16 submitted commands
and restore the current draft including its cursor. Cancelled input and
oversized lines stay out of history.

Quoted arguments support spaces. Backslashes remain literal and there is no
shell expansion. Commands accept up to 8,191 bytes and 91 arguments. Overflow
discards the line. Run `resource import` through the CLI because it needs stdin.
Export and command results are previews capped at 64 KiB. Use the CLI for the
complete machine-readable package. Generation through `context` commands runs
synchronously.

## Snapshots and plain input

```powershell
fyodor-tui --store C:\work\workspace.db --namespace workspace --snapshot --size 120x28
"filter Ideas", "history 1", "open 1 1", "meta 1", "quit" |
    fyodor-tui --store C:\work\workspace.db --namespace workspace --plain
```

`--snapshot` uses the interactive layout without ANSI sequences and exits
after one frame. It defaults to 108 columns by 24 rows. Sizes may range from
1 by 1 to 300 by 100. The last column is reserved to prevent automatic wrapping.
Snapshots at wide sizes include the selected resource's contents.

`--plain`, redirected streams, `TERM=dumb` and unsupported console modes select
line input. Enter `help` to see the commands. Use `list`, `next`, `prev` or
`back` to print pages. Use `filter TEXT` or `/TEXT` to search and `clear` to
reset the search. Address a row with `open N [REVISION]`, `meta N [REVISION]`
or `history N`. Prefix native commands with `:`. EOF or `quit` exits.

The resource interface escapes controls and non-ASCII bytes as printable
`\xNN`, including terminal clipboard sequences. It preserves original UTF-8 in
storage and exports. It accepts UTF-8 input but currently renders escaped
non-ASCII text. Interactive mode uses the alternate screen and restores console
modes on ordinary exit, Ctrl-C and Ctrl-D. An abrupt process kill can bypass
cleanup. See [theme settings](../themes/README.md) for `--theme`, `--color`,
`--themes`, `--licenses`, `FYODOR_THEME` and `NO_COLOR`.

## Verification

```powershell
ctest --test-dir build-cpu -R application-tui --output-on-failure
```

The C tests cover escapes, quoted arguments, themes and input sequences.
The subprocess workflow uses a temporary store to exercise paging, filtering,
historical reads, metadata, narrow and wide snapshots, and malformed commands.
Windows runs a private hidden console test. POSIX uses a separate PTY test.
Neither test opens the user's terminal or writes to their workspace.
