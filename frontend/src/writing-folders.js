import { escapeHtml as esc } from "./message.js";
import { isContextIdentity } from "./context-receipt.js";
const prefix = "fyodor://writing/projects/";
const encoder = new TextEncoder();
export const writingProjectUri = (value) =>
  typeof value === "string" &&
  value.startsWith(prefix) &&
  isContextIdentity(value.slice(prefix.length));
const revision = (value) =>
  typeof value === "string" &&
  /^[1-9][0-9]{0,18}$/.test(value) &&
  BigInt(value) <= 9223372036854775807n;
const namespace = (value) =>
  typeof value === "string" && /^[A-Za-z0-9_-]{1,64}$/.test(value);
function summary(value) {
  if (
    !writingProjectUri(value?.uri) ||
    !revision(value.revision) ||
    typeof value.title !== "string" ||
    value.title.includes("\0") ||
    encoder.encode(value.title).length > 1024
  )
    throw Error("The folder library returned an unsupported record.");
  return { uri: value.uri, title: value.title, revision: value.revision };
}
export async function writingProjectPage(api, space, after = "") {
  if (!namespace(space) || (after !== "" && !writingProjectUri(after)))
    throw Error("Choose a valid folder library.");
  const page = await api.resources(space, after, "projects");
  if (
    page?.ok !== true ||
    !Array.isArray(page.resources) ||
    page.resources.length > 100 ||
    typeof page.next !== "string" ||
    (page.next && !writingProjectUri(page.next))
  )
    throw Error("The folder library returned an unsupported page.");
  const resources = page.resources.map(summary);
  let previous = after;
  for (const item of resources) {
    if (item.uri <= previous)
      throw Error("The folder library returned a repeated or unordered page.");
    previous = item.uri;
  }
  if (page.next && (!resources.length || page.next !== resources.at(-1).uri))
    throw Error("The folder library returned a non-progressing cursor.");
  return { resources, next: page.next };
}

// Native list summaries have no metadata. Follow only the reserved parent link
// from each actual live project head; discard content/provenance immediately.
// These are administrative navigation reads, never context/model grants.
export async function writingFolderPath(api, space, uri) {
  if (!namespace(space) || !writingProjectUri(uri))
    throw Error("Choose a saved Writing folder.");
  const path = [],
    seen = new Set();
  while (uri) {
    if (seen.has(uri)) throw Error("The folder path contains a cycle.");
    if (path.length === 32)
      throw Error("The folder path exceeds the 32-level navigation limit.");
    seen.add(uri);
    const item = await writingProjectHead(api, space, uri);
    path.push({ uri: item.uri, title: item.title, revision: item.revision });
    uri = item.parent;
  }
  return path.reverse();
}
export async function writingProjectHead(api, space, uri) {
  if (!namespace(space) || !writingProjectUri(uri))
    throw Error("Choose a saved Writing folder.");
  const head = await api.resource(space, uri);
  if (
    head?.deleted ||
    head?.resource?.schema !== 1 ||
    head.resource.uri !== uri
  )
    throw Error(
      "A folder in this path is unavailable. Refresh or choose another folder.",
    );
  const record = head.resource,
    item = summary({ ...record, revision: head.revision });
  if (
    typeof record.content !== "string" ||
    encoder.encode(record.content).length > 1048576 ||
    !record.metadata ||
    typeof record.metadata !== "object" ||
    Array.isArray(record.metadata)
  )
    throw Error("The folder returned an unsupported resource.");
  const parent = Object.hasOwn(record.metadata, "writing_parent")
    ? record.metadata.writing_parent
    : null;
  if (parent !== null && !writingProjectUri(parent))
    throw Error("The folder has an invalid parent identity.");
  if (Object.hasOwn(record.metadata, "writing_parent") && parent === null)
    throw Error("The folder has an invalid parent identity.");
  return { ...item, parent };
}
// Paged picker rows plus the reviewed location/current parent retain selected
// identities even when they live outside this page. Never silently select Unfiled.
export function writingFolderChoices(state) {
  const values = new Map();
  for (const item of [
    ...state.projects,
    ...state.folderPath,
    ...(state.parentProject ? [state.parentProject] : []),
  ]) {
    const previous = values.get(item.uri);
    // A retained parent summary must not overwrite a newer catalog/path title.
    // Compare native decimal revisions exactly, never through JS Number.
    if (
      !previous ||
      (revision(item.revision) &&
        (!revision(previous.revision) ||
          BigInt(item.revision) >= BigInt(previous.revision)))
    )
      values.set(item.uri, item);
  }
  return [...values.values()];
}
export function writingFolderOptions(state, selected, exclude = "") {
  const choices = writingFolderChoices(state).filter(
    (item) => item.uri !== exclude,
  );
  if (selected && !choices.some((item) => item.uri === selected))
    choices.push({ uri: selected, title: "Current folder (not on this page)" });
  return `<option value="" ${selected === "" ? "selected" : ""}>Unfiled</option>${choices.map((item) => `<option value="${esc(item.uri)}" ${item.uri === selected ? "selected" : ""}>${esc(item.title || "Untitled folder")}</option>`).join("")}`;
}
export function writingFolderControls(state) {
  return `<nav class="writing-folder-path" aria-label="Writing folder navigation"><div class="resource-toolbar"><button data-writing-folder="*" ${state.folder === null ? 'aria-current="location"' : ""}>All Writing</button><button data-writing-folder="" ${state.folder === "" ? 'aria-current="location"' : ""}>Unfiled</button></div>${state.folderPath.length ? `<ol>${state.folderPath.map((item) => `<li><button data-writing-folder="${esc(item.uri)}" ${item.uri === state.folder ? 'aria-current="location"' : ""} title="${esc(item.uri)}">${esc(item.title || "Untitled folder")}</button></li>`).join("")}</ol><div class="resource-toolbar"><button data-writing-folder="${esc(state.folderPath.at(-2)?.uri || "")}">Up one folder</button><button data-resource="folder-edit">Edit folder text</button></div>` : ""}</nav>
  <details class="writing-folder-picker"><summary>Jump to folder</summary><label>Browse folder<select id="writing-folder"><option value="*" ${state.folder === null ? "selected" : ""}>All Writing</option>${writingFolderOptions(state, state.folder)}</select></label><div class="resource-toolbar"><button data-resource="folders-first">First folders</button><button data-resource="folders-next" ${state.projectNext ? "" : "disabled"}>Next folders</button></div><p class="muted">${state.projects.length} folders on this page${state.projectNext ? " · More folders available" : ""}.</p></details>`;
}
