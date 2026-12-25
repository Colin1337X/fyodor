# Fyodor command line

Run `fyodor` in a terminal and choose **1** for the CLI, **2** for the TUI or **3** for the GUI. Enter the interface name or use `fyodor cli`, `fyodor tui` or `fyodor gui` directly. At the CLI prompt, omit the executable name and use `menu` to switch interfaces or `exit` to leave. Quotes group arguments. Workspace commands there use the [shared desktop defaults](../gui/README.md#open-a-workspace).

For scripts, pass the command and any workspace arguments explicitly. With redirected input or output a bare invocation prints usage and returns 2 without waiting for input.

Run `fyodor help` for the command index, `fyodor help workspace` for a guided
first session or `fyodor help resource find` for one operation. Help does
not open a database or start a model. `fyodor doctor` lists installed
companion executables. Their availability depends on the local build.

## First session in PowerShell

From a folder containing the Fyodor binaries, choose an explicit path and
namespace. The parent directory must already exist. Opening a new local path
creates a workspace, including when the first command is `overview`.
Namespaces use 1–64 ASCII letters, digits, underscores or hyphens.

```powershell
$here = @('--store', '.\notes.db', '--namespace', 'local')
$note = .\fyodor.exe @here resource create note 'Field notes' 'Check the north trail.' | ConvertFrom-Json
.\fyodor.exe @here overview
.\fyodor.exe @here resource browse --kind note
.\fyodor.exe @here resource find 'field notes'
.\fyodor.exe @here resource show $note.uri
.\fyodor.exe tui @here
```

The [terminal workspace](TUI.md) accepts the same local commands after
`:`, without the executable or workspace options. Try `:overview`,
`:resource browse` or `:help context`. Import reads standard input and
is available only from the CLI.

**Access model.** The overview and resource commands are trusted local
administrator views of the selected namespace. A namespace separates data.
Principal-scoped operations under `context` enforce explicit grants. Use
`context search` to search permitted titles and content. See the
[context guide](CONTEXT.md) and [request receipts](REQUEST_RECEIPTS.md).

## Find and review resources

| Command after the workspace options | Result |
|---|---|
| `overview [--json]` | Counts by kind and the three most recently changed live resources |
| `resource browse [OPTIONS]` | One page of live resources with revision, title and full URI |
| `resource find QUERY [OPTIONS]` | Literal substring in title or URI, ASCII case-insensitive and exact for other UTF-8 bytes |
| `resource show URI [REVISION]` | Title, URI, revision, modification time in UTC, content size and bounded preview |
| `resource history URI [BEFORE_REVISION]` | Up to 20 revisions, newest first, including tombstones |
| `resource list` | Entire live collection as JSONL |
| `resource export URI [REVISION]` | Full JSON package of the current or selected historical revision |

Both `browse` and `find` support `--kind KIND`, `--limit 1..100`, `--after URI`
and `--json`. The default page size is ten. Continue with the last URI while
keeping the same filters. Matching is done in canonical URI order. The
overview scans summaries in bounded pages with a fixed three-item recent
list. Each database page uses one read snapshot, so concurrent writes may
be visible between pages.

```powershell
$page = @(.\fyodor.exe @here resource browse --limit 5 --json | ConvertFrom-Json)
if ($page.Count -eq 5) {
    .\fyodor.exe @here resource browse --limit 5 --after $page[-1].uri
}
.\fyodor.exe @here overview --json | ConvertFrom-Json
```

Human previews stop after 40 lines or 4 KiB of source bytes, preserving
complete UTF-8 scalars and marking truncation. Escape characters, C1 controls
and directional formatting are displayed as printable escapes. The original
text remains intact in storage and export. Machine output can contain user
text and should be parsed as data.

## Create, update and exchange

```text
fyodor resource kinds
fyodor resource id document
fyodor --store workspace.db --namespace local resource create KIND TITLE [TEXT]
fyodor --store workspace.db --namespace local resource import [EXPECTED_REVISION]
fyodor --store workspace.db --namespace local resource delete URI EXPECTED_REVISION
```

`kinds` and `id` run without a database. Both `id` and `create` allocate a new
canonical URI for a top-level kind. Only `create` saves a resource. It writes a
new revision 1 with empty metadata and provenance objects, and returns the URI
and revision as JSON. Use an import package for child resources, larger text or
custom metadata. Avoid putting secrets in command arguments, which a shell may
retain in history.

Import reads one complete UTF-8 JSON package from standard input, bounded to
8 MiB. Omit the expected revision or use zero to create. For an update,
supply the current revision from the last read. Deletion also requires an
observed revision and leaves history accessible. Stale updates fail with
exit code 4. Use `fyodor help resource` for folder, move and lore operations.

## Automation and exit codes

`list`, `browse --json`, `find --json`, `folder`, `history`, `context search`
and `context receipts` emit JSONL. An empty result has no output. `list`,
`browse --json` and `find --json` share the same URI, title and numeric revision
fields. `overview --json` emits one object with `namespace`, `total`, `kinds`
and `recent`. Human views use plain UTF-8 without ANSI styling. Errors go
to standard error and help for a malformed operation points to that command.

| Code | Workspace command result |
|---|---|
| 0 | Success |
| 1 | File, schema, allocation or runtime failure |
| 2 | Invalid input or command syntax |
| 3 | Missing resource or revision |
| 4 | Stale revision or parent conflict |
| 5 | Busy workspace |
| 6 | Principal denied access |

The native dispatcher `fyodor_command_run` accepts caller-owned streams.
Local resource operations call the shared `fyodor-app` service directly in C.
The Windows entry point converts UTF-16 arguments to UTF-8 and uses binary
stdin and stdout. Tool launchers run as the first argument and report the
child's status. Use `fyodor help tools` for model inspection, planning,
chat, serving, benchmarking, monitoring and training.

Run `fyodor train --capabilities` to check the CPU and CUDA devices available to
[Native Fyodor](training/README.md). The launcher runs the bundled `fyodor-train`
executable. [QLoRA](training/QLORA.md) uses CUDA and writes a separate GGUF
adapter. Resume with a native `.ckpt` file and fresh output paths. To watch a
training run that writes `--metrics train.csv`, use `fyodor monitor --metrics train.csv`.

## Version-1 package

```json
{
  "schema": 1,
  "uri": "fyodor://writing/documents/01234567-89ab-4cde-8f01-23456789abcd",
  "title": "A beginning",
  "content": "The first line.\n",
  "metadata": {"tags": ["draft"]},
  "provenance": {"source": "local"}
}
```

These six fields are required, with the exact types shown. Unknown fields,
future versions, duplicate decoded keys at any depth, embedded NULs, malformed
UTF-8/JSON and record-limit violations are rejected before mutation. Escaped
spellings of duplicate keys are also rejected. Namespace and expected revision
are chosen by the caller, never supplied by the package. Parent resources must
exist in the target namespace before importing children.

Packages carry user content and untrusted metadata/provenance. They neither
grant permissions nor prove source authenticity. They omit store namespace,
revision history and application credentials. Secrets included in content or
metadata remain in the exported data. Metadata such as
an arbitrary `permissions` property has no authority. Export/import preserves
JSON values. Whitespace can change. Imports use the same transactional
history and conflict checks as direct application writes.

## Validation

`backend/tests/resource_cli.mjs` drives the real native executable, including
Unicode paths and titles, help without database creation, preview escaping,
historical reads, URI pagination, filters, namespace boundaries, conflicts,
permissions and package limits. Pass a compatible fixture model as the
optional second argument to exercise generation with request receipts.
The CTest case `application-resource-cli` provides this fixture.

```powershell
node backend/tests/resource_cli.mjs .\build-cpu\fyodor.exe
```
