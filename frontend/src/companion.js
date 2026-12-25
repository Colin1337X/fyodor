import { redact } from "./activity.js";
import { chooseWorkspace, invokeDesktop } from "./platform.js";
import { endpointBase } from "./providers.js";

// The launcher's only connection source is the active Settings profile.
// Agent definitions, goals, tool output and chat history cannot set launch options.
export function companionProvider(profile) {
  if (profile?.type !== "openai") return null;
  const { model, apiKey = "" } = profile;
  if (typeof model !== "string" || !model.trim() || model !== model.trim() ||
      model.length > 512 || typeof apiKey !== "string" ||
      /[\x00-\x1f\x7f]/.test(model + apiKey)) return null;
  let endpoint;
  try {
    endpoint = endpointBase(profile);
  } catch {
    return null;
  }
  const { protocol, hostname } = new URL(endpoint);
  const loopback = hostname === "localhost" || hostname === "[::1]" || hostname.startsWith("127.") && /^127(?:\.\d+){3}$/.test(hostname);
  if (protocol !== "https:" && !loopback) return null;
  return { endpoint, model, token: apiKey };
}

export function companionArgs(workspace, choice, reviewed, active) {
  if (typeof workspace !== "string" || /[\0\r\n]/.test(workspace) ||
      !/^(?:[a-z]:[\\/]|\\\\[^\\/]+\\[^\\/]+)/i.test(workspace))
    throw Error("Choose a working folder using Browse.");
  if (choice === "local") return { workspace, hosted: null };
  const hosted = companionProvider(active);
  if (choice !== "settings" || !reviewed || !hosted ||
      hosted.endpoint !== reviewed.endpoint || hosted.model !== reviewed.model || hosted.token !== reviewed.token)
    throw Error("The Settings connection changed. Reopen Companion to review the current connection.");
  return { workspace, hosted };
}

export function showCompanion(getProvider, status) {
  if (document.querySelector("dialog[open]")) return;
  status.textContent = "";
  const windows = /^Win/i.test(navigator.userAgentData?.platform || navigator.platform);
  const available = windows && !!(import.meta.env.DEV && window.fyodorTestHost);
  const dialog = document.createElement("dialog");
  dialog.id = "companion-launch";
  dialog.setAttribute("aria-labelledby", "companion-title");
  dialog.innerHTML = `<header class="drawer-heading">
    <div><span class="eyebrow">DESKTOP ASSISTANT</span><h2 id="companion-title">Fyodor Companion</h2></div>
    <button class="icon-button" aria-label="Close Companion setup">×</button>
  </header>
  <div class="companion-body">
    <p>Type or dictate in a floating window. Review file edits, terminal commands and desktop actions before they run.</p>
    <div id="companion-options">
      <label for="companion-browse">Working folder</label>
      <div class="companion-folder">
        <output id="companion-path" aria-live="polite">Choose a folder</output>
        <button id="companion-browse" aria-describedby="companion-path">Browse</button>
      </div>
      <label for="companion-source">Model connection</label>
      <select id="companion-source" aria-describedby="companion-info">
        <option value="local">Local Fyodor server</option>
        <option value="settings">Active endpoint from Settings</option>
      </select>
      <p id="companion-info" class="fine-print"></p>
    </div>
    <p id="companion-error" role="alert"></p>
  </div>
  <footer><button id="companion-cancel">Cancel</button><button class="primary" id="companion-start" disabled>Open Companion</button></footer>`;
  const element = (selector) => dialog.querySelector(selector);
  const cancel = element("#companion-cancel");
  const close = element(".icon-button");
  const start = element("#companion-start");
  const problem = element("#companion-error");
  cancel.onclick = close.onclick = () => dialog.close();
  dialog.addEventListener("close", () => dialog.remove(), { once: true });
  document.body.append(dialog);
  if (!available) {
    element("#companion-options").hidden = true;
    problem.textContent = "Run fyodor agent --desktop on Windows to start Companion.";
    start.hidden = true;
    cancel.textContent = "Close";
    dialog.showModal();
    return;
  }

  const source = element("#companion-source");
  const info = element("#companion-info");
  const browse = element("#companion-browse");
  const path = element("#companion-path");
  const reviewed = companionProvider(getProvider());
  let workspace = "";
  let busy = false;
  const pending = (value) => {
    busy = value;
    cancel.disabled = close.disabled = source.disabled = browse.disabled = busy;
    start.disabled = busy || !workspace;
  };
  dialog.oncancel = (event) => { if (busy) event.preventDefault(); };
  source.options[1].disabled = !reviewed;
  source.onchange = () => {
    problem.textContent = "";
    if (source.value === "settings" && reviewed) {
      info.textContent = redact(
        [reviewed.model, reviewed.endpoint,
          reviewed.token ? "Companion will use your Settings API key for this session." : "This endpoint has no saved API key.",
          "The endpoint receives prompts and approved tool results."].join("\n"),
        [reviewed.token],
      );
    } else {
      info.textContent = reviewed ? "Use the running Fyodor server and its loaded model." :
        "To use an endpoint, select an HTTPS or loopback OpenAI-compatible connection and model in Settings.";
    }
  };
  source.onchange();
  browse.onclick = async () => {
    if (busy) return;
    pending(true);
    problem.textContent = "";
    try {
      const selected = await chooseWorkspace();
      if (selected && dialog.open) {
        companionArgs(selected, "local");
        workspace = selected;
        path.textContent = workspace;
      }
    } catch {
      problem.textContent = "Could not select a folder. Check the desktop installation and try again.";
    } finally {
      pending(false);
    }
  };
  start.onclick = async () => {
    if (busy || !workspace || !dialog.open) return;
    pending(true);
    problem.textContent = "";
    try {
      const args = companionArgs(workspace, source.value, reviewed, getProvider());
      await invokeDesktop("launch_companion", args);
      status.textContent = "Companion launch requested.";
      dialog.close();
    } catch (error) {
      const reason = redact(error?.message || error, [reviewed?.token, getProvider()?.apiKey]);
      problem.textContent = /not found|unknown command|not allowed/i.test(reason) ?
        "Companion is unavailable. Install Fyodor Desktop for Windows with the Companion tools." :
        reason || "Could not open Companion. Check the desktop installation.";
    } finally {
      pending(false);
    }
  };
  dialog.showModal();
  browse.focus();
}
