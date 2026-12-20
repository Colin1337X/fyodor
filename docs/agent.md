# Fyodor Companion

Use the floating Windows window or the terminal to work with a local model or an OpenAI-compatible chat API. The same assistant reviews tool requests in both interfaces. Start with one workspace and a model you trust. Session history lives in memory.

On Windows, open **Agents → Open Companion** and browse to your working folder. The default connection uses the model loaded in the current Fyodor desktop server. To use a different endpoint, select a compatible model in Settings and choose the Settings connection in the launch dialog. The model and token go to the child process through its environment. Companion asks again before contacting a hosted endpoint.

## Local start

Companion uses Node.js 22 or newer and the built-in Node modules. Install Node on `PATH` or set `FYODOR_COMPANION_NODE` to the absolute path of a trusted Node executable. A packaged copy at `backend\companions\node.exe` also works. Windows desktop control uses a local PowerShell process to load the Win32 helper.

The packaged commands below run from the workbench folder. Start a model in one PowerShell window. In a second window, launch Companion and choose the folder you want to edit.

```powershell
.\backend\fyodor.exe serve --model "E:\Models\my-model.gguf" --port 8080 --context 8192
.\Start-Fyodor-Companion.cmd -Workspace "E:\Projects\demo"
```

The default endpoint is `http://127.0.0.1:8080/v1`. The assistant uses the first model returned by the catalog unless you supply a model ID. The local JSON protocol accepts an ordinary text reply or one JSON tool request per turn. Use `-Protocol openai` with a server and model configured for native function calling. Both modes need a model that can follow the tool instructions. Sending a screenshot requires a vision-capable endpoint.

For terminal use, run these commands from the workbench folder.

```powershell
.\backend\fyodor.exe agent --list-models
.\backend\fyodor.exe agent --workspace "E:\Projects\demo" --desktop
.\backend\fyodor.exe agent --workspace "E:\Projects\demo" --prompt "Check the README and propose an edit"
```

Use `FYODOR_API_BASE`, `FYODOR_MODEL` and `FYODOR_API_KEY` to connect to a running Fyodor server with its current port, model and launch token. To connect a roleplay workspace see [Neutrino](neutrino.md). For the chat frontend see [SillyTavern](sillytavern.md).

## Hosted connections

Set the appropriate key through your existing credential manager or process environment. Arguments take the **name** of a variable, never the secret value. Presets use `OPENAI_API_KEY` or `OPENROUTER_API_KEY`. The assistant asks before using a remote endpoint. Requests include the conversation history and may incur charges. Tool results require separate approval before the assistant sends them to a remote endpoint. A local proxy can itself forward requests to another service.

```powershell
.\backend\fyodor.exe agent --provider openai --list-models
.\backend\fyodor.exe agent --provider openrouter --model "provider/model-id" --workspace .
.\Start-Fyodor-Companion.cmd -Provider openai -Model "your-model-id" -Workspace .
.\backend\fyodor.exe agent --endpoint "https://api.example.org/v1" --key-env MY_CHAT_KEY --model "your-model-id"
```

Use a chat completions endpoint. Remote connections require HTTPS. Redirects are refused. Use `--protocol json` for servers without function calling. A model that emits invalid tools may need a different chat template.

## Review actions

- **Files** — Review each directory listing or file read. An edit shows a diff and requires one unique literal match. Empty old text creates a new file. Existing files are rechecked after approval. These tools accept regular UTF-8 files up to 256 KiB in the selected workspace. Use forward slashes.
- **Terminal** — Review the exact command and directory. Commands run with your account privileges. They can access files outside the workspace, start programs and use the network. Only approve commands you understand. The 30-second timeout and reduced environment limit accidental exposure. They do not provide isolation.
- **Voice** — Choose Voice or enter `/voice` for one Windows dictation request. Review the transcript before sending. A working microphone and a compatible Windows speech recognizer are required.
- **Window actions** — Choose Target or enter `/target` and focus a window within three seconds. The selection pins its handle, process and title. After each action approval, return to the same window within eight seconds. If its title changes, select it again. Mouse coordinates use the window's client area. Screenshot capture requires approval and sending the resulting image requires another approval. Keep secrets out of the selected window. Some accelerated applications can return blank captures.
- **Control** — Decline any action to stop that sequence. Stop terminates the assistant process tree. Use Reset or `/reset` to clear the conversation and window selection. Already completed actions remain in effect. Close with `/quit` in the terminal. The default limit is eight model rounds per request.

## Verification

```powershell
node backend/tests/agent_workflow.mjs
node backend/tests/agent_workflow.mjs build/fyodor.exe
node backend/tests/desktop_tools.mjs
powershell.exe -NoProfile -STA -File scripts/Fyodor-Companion.ps1 -CheckUI
```

The tests use a loopback chat server, temporary files, synthetic input messages and mocked Windows controls. They do not need cloud credentials, microphone input or a visible target window.
