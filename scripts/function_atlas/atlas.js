"use strict";

const embedded = window.parent !== window || new URLSearchParams(location.search).get("embedded") === "1";
const mirror = document.querySelector('meta[name="fyodor-mirror"]');
const sourceRoot = mirror?.content || "./";
document.documentElement.classList.toggle("embedded", embedded);
function tellHost(event, details = {}) {
  // A sandboxed frame can have an opaque origin. Only send public graph metadata,
  // never symbol selections, search text or clipboard data.
  if (window.parent !== window) window.parent.postMessage({ type: "fyodor:atlas:" + event, ...details }, "*");
}
const $ = (s) => document.querySelector(s),
  $$ = (s) => Array.from(document.querySelectorAll(s));
const enc = (x) =>
  String(x ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
const fmt = (x) => x.toLocaleString("en-US"),
  pi = Math.PI,
  TAU = pi * 2;
const shapes = {
  map: "M8 6h8M7 8l4 8m6-8-4 8 M8 5a3 3 0 1 1-6 0 3 3 0 0 1 6 0M22 5a3 3 0 1 1-6 0 3 3 0 0 1 6 0M15 19a3 3 0 1 1-6 0 3 3 0 0 1 6 0",
  index: "M4 5h16v14H4z M4 10h16M4 14.5h16M10 5v14",
  deps: "M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5M12 12v10M7.5 4.5l9 5",
  search: "M18 10a7.5 7.5 0 1 1-15 0 7.5 7.5 0 0 1 15 0M15.5 15.5 21 21",
  download: "M12 2v13m-5-5 5 5 5-5M4 15v5h16v-5",
  help: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 11v6M12 7v.6",
  menu: "M3 6h18M3 12h18M3 18h18",
  tick: "M4 12l5 5L20 6",
  back: "M20 12H4m7-7-7 7 7 7",
  forward: "M4 12h16m-7-7 7 7-7 7",
  left: "M14 5l-7 7 7 7",
  right: "M10 5l7 7-7 7",
  plus: "M4 12h16M12 4v16",
  minus: "M4 12h16",
  fit: "M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5",
  all: "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
  close: "M5 5l14 14M19 5 5 19",
  copy: "M8 8h12v13H8zM4 16H3V3h12v2",
  file: "M5 3h9l5 5v13H5zM14 3v6h5M8 13h8M8 17h5",
  link: "M14 4h6v6m0-6-9 9M18 14v6H4V6h6",
  branch:
    "M8 5a2 2 0 1 1-4 0 2 2 0 1 1 4 0M20 5a2 2 0 1 1-4 0 2 2 0 1 1 4 0M8 19a2 2 0 1 1-4 0 2 2 0 1 1 4 0M6 7v10M18 7q0 7-12 7",
  eye: "M2 12Q12-3 22 12Q12 27 2 12M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
  hide: "M3 3l18 18M8 6Q16 3 22 12l-3 4M5 8 2 12q6 9 13 6",
  sort: "M5 9l4-4 4 4M9 5v14M13 15l4 4 4-4M17 19V5",
};
const ic = (k) =>
  '<svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="' + shapes[k] + '"/></svg>';
const colors = {
  C: "#65b8ff",
  JavaScript: "#ffd36b",
  CUDA: "#a5de78",
  "C++": "#9d9aff",
  "C#": "#f296ae",
  Rust: "#ff876b", // Older bundled snapshots contain Rust nodes.
  PowerShell: "#ce96ff",
  CMake: "#7196ed",
  SASS: "#f898c1",
  PTX: "#37cadd",
  GLSL: "#dcabea",
  External: "#ffae70",
  Unresolved: "#9ba7ba",
  Batch: "#99bcd8",
};
const C = (k) => colors[k] || "#9bb5ce",
  dot = (k) => '<i class="dot" style="--c:' + C(k) + '"></i>',
  tag = (x, c) => '<span class="badge" style="--c:' + c + '">' + enc(x) + "</span>";
const btn = (a, text, cls = "btn", attributes = "") =>
  '<button class="' + cls + '" data-act="' + a + '" ' + attributes + ">" + text + "</button>";
const ctrl = (a, icon, title, more = "") =>
  btn(a, ic(icon), "iconbtn pctrl", 'title="' + enc(title) + '" aria-label="' + enc(title) + '" ' + more);
const num = (x) => '<span class="num">' + fmt(x) + "</span>",
  info = (t) => '<span class="bullet">·</span>' + t,
  stat = (n, t) => "<span><b>" + fmt(n) + "</b> " + t + "</span>";
const empty = (t) =>
  '<div class="empty"><div><b>' + enc(t) + "</b>" + btn("home", "Reset view") + "</div></div>";
let D,
  F,
  N,
  E,
  L,
  types,
  rel,
  scopeCounts,
  archiveOnly,
  counts,
  defIds,
  edgeIds,
  active,
  pkgMap,
  hist = [],
  frame = 0,
  toastTimer,
  moveIdx = 0;
const scopes = ["Project", "Tests", "Archive", "Vendored"];
const defaultState = () => ({
  tab: "map",
  lang: "",
  pkg: "",
  file: -1,
  id: -1,
  q: "",
  mask: 15,
  external: true,
  kind: "definitions",
  sort: "n",
  desc: false,
  page: 0,
  apiFilter: "",
  depMode: "usage",
  input: 0,
  output: 0,
  sites: 0,
  rel: "all",
});
let S = defaultState();
const textLoc = (n) =>
  n.f >= 0
    ? F[n.f].p + (n.s ? ":" + n.s : "")
    : D.foreign[n.i]
      ? D.foreign[n.i][0] + ":" + D.foreign[n.i][1]
      : n.pkg;
const pack = (n) => n.pkg || (n.scope === 3 ? "SQLite" : "");
const language = (n) => (n.f >= 0 ? n.l : n.kind === "unresolved" ? "Unresolved" : "External");
const category = (n) => (n.f < 0 ? n.pkg : n.s ? scopes[n.scope] + " · " + n.kind : "file scope");
const local = (n) => n.f >= 0 && n.s > 0;
function note(t) {
  $("#msg").hidden = false;
  $("#msg").textContent = t;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => ($("#msg").hidden = true), 1900);
}
async function unpack(payload) {
  if (typeof payload !== "string" || payload.length > 24 * 1024 ** 2) throw new Error("Invalid payload");
  const raw = atob(payload);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  let size = 0;
  const bounded = new TransformStream({
    transform(chunk, output) {
      size += chunk.byteLength;
      if (size > 64 * 1024 ** 2) throw new Error("Graph exceeds the size limit");
      output.enqueue(chunk);
    },
  });
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip")).pipeThrough(bounded);
  const data = await new Response(stream).json();
  // Updates from the embedded viewer's host contain graph data only. Reject malformed links
  // and locations before replacing a graph that is already open.
  const index = (value, array) => Number.isSafeInteger(value) && value >= 0 && value < array.length;
  const string = (value) => typeof value === "string";
  const location = ([p, a, b]) => string(p) && Number.isSafeInteger(a) && Number.isSafeInteger(b);
  if (
    !data.files.every(
      ([p, lang, scope]) => string(p) && Object.hasOwn(colors, lang) && scopes.includes(scope),
    ) ||
    !data.nodes.every(
      ([name, file, start, end, kind, pkg]) =>
        (file === -1 || index(file, data.files)) &&
        location([name, start, end]) &&
        string(kind) &&
        string(pkg),
    ) ||
    !data.kinds.every(string) ||
    !data.edges.every(
      ([a, b, line, t]) =>
        index(a, data.nodes) && index(b, data.nodes) && Number.isSafeInteger(line) && index(t, data.kinds),
    ) ||
    !Object.values(data.foreign).every(location) ||
    !Object.values(data.sites).every((i) => index(i, data.files)) ||
    !Object.values(data.routes).every(string) ||
    !data.issues.every(([path, note]) => string(path) && string(note)) ||
    ![data.snapshot, data.rev, data.branch].every(string)
  )
    throw new Error("Invalid function graph");
  return data;
}
async function init() {
  const data = await unpack($("#data").textContent.trim());
  $("#data").remove();
  install(data);
  if (embedded) watchHost();
  else startLive();
}
function install(data, state) {
  D = data;
  graph = null;
  window.rowsForCSV = [];
  F = D.files.map(([p, l, z], i) => ({ p, l, z: scopes.indexOf(z), i, n: p.split("/").pop() }));
  E = D.edges;
  types = D.kinds;
  N = D.nodes.map(([n, f, s, e, kind, pkg], i) => {
    const file = F[f];
    return {
      n,
      f,
      s,
      e,
      kind,
      pkg,
      i,
      l: file?.l,
      scope: file?.z ?? -1,
      in: [],
      out: [],
      a: 0,
      b: 0,
      key: (n + " " + (file?.p || pkg) + " " + (file?.l || "") + " " + kind).toLowerCase(),
    };
  });
  scopeCounts = scopes.map((s, i) => N.filter((n) => n.s && n.scope === i).length);
  L = Object.keys(colors)
    .filter((k) => N.some((n) => n.l === k && n.s))
    .sort((a, b) => N.filter((n) => n.l === b && n.s).length - N.filter((n) => n.l === a && n.s).length);
  archiveOnly = new Set(L.filter((l) => !N.some((n) => n.l === l && n.s && scopes[n.scope] !== "Archive")));
  E.forEach(([a, b], i) => {
    N[a].out.push(i);
    N[b].in.push(i);
  });
  for (const k of ["menu", "help", "download"]) $("#" + k).innerHTML = ic(k);
  $("#searchicon").innerHTML = ic("search");
  $("#foot").innerHTML =
    '<div class="r" data-status="stopped"><i class="led"></i><span id="liveState">Offline snapshot</span></div><div class="ftpath ell" title="' +
    enc(D.branch) +
    '">' +
    ic("branch") +
    " " +
    enc(D.branch) +
    '</div><div class="ftpath ell">' +
    (D.rev === D.snapshot ? "Source " : "Base ") +
    enc(D.rev) +
    (D.rev === D.snapshot ? "" : " · working tree") +
    "</div>";
  const saved = resume(state);
  recalc();
  if (!saved) {
    const match = location.hash.match(/^#symbol-(\d+)$/);
    if (match && N[+match[1]]) S.id = +match[1];
  }
  if (S.lang && !counts[S.lang]) S.lang = "";
  render();
  if (saved) {
    if ($(".tableWrap")) $(".tableWrap").scrollTop = saved.top;
    if (saved.modal) help();
    if (["search", "apiFilter"].includes(saved.field)) {
      const input = document.getElementById(saved.field);
      input?.focus();
      input?.setSelectionRange(saved.caret, saved.caret);
    }
    note("Graph updated");
  }
  if (embedded)
    tellHost("ready", {
      version: activeVersion,
      count: scopeCounts.reduce((a, b) => a + b, 0),
      references: E.length,
      revision: D.rev,
    });
}
function recalc() {
  active = new Uint8Array(N.length);
  rel = new Uint8Array(E.length);
  edgeIds = [];
  counts = {};
  defIds = [];
  pkgMap = new Map();
  for (const n of N) {
    n.a = n.b = 0;
    if (n.f >= 0 && (1 << n.scope) & S.mask) {
      active[n.i] = 1;
      if (n.s) {
        defIds.push(n.i);
        counts[n.l] = (counts[n.l] || 0) + 1;
      }
    }
  }
  for (let j = 0; j < E.length; j++) {
    const [a, b, , t] = E[j];
    if (types[t] === "dependency" || (N[a].f >= 0 && !active[a]) || (N[b].f >= 0 && !active[b])) continue;
    if (N[a].f >= 0 || N[b].f >= 0) {
      rel[j] = 1;
      active[a] = active[b] = 1;
    }
  }
  for (let j = 0; j < E.length; j++) {
    const [a, b, , t] = E[j];
    if (types[t] === "dependency" && active[a]) {
      rel[j] = 1;
      active[b] = 1;
    }
    if (!rel[j]) continue;
    edgeIds.push(j);
    N[a].b++;
    N[b].a++;
  }
  for (const n of N) {
    const key = pack(n);
    if (!active[n.i] || !key || n.kind === "unresolved" || n.kind === "file scope") continue;
    if (!pkgMap.has(key)) pkgMap.set(key, { name: key, ids: [], usage: 0, inside: 0, callbacks: 0 });
    pkgMap.get(key).ids.push(n.i);
  }
  for (const j of edgeIds) {
    const [a, b, , t] = E[j],
      src = pkgMap.get(pack(N[a])),
      dest = pkgMap.get(pack(N[b]));
    if (types[t] === "dependency" || (src && src === dest)) {
      if (src) src.inside++;
      continue;
    }
    if (dest) dest.usage++;
    if (src && types[t] === "callback") src.callbacks++;
  }
}
function route(next, save = true) {
  if (save) {
    hist.push({ ...S });
    if (hist.length > 100) hist.shift();
  }
  S = { ...S, ...next };
  $("#tooltip").style.display = "none";
  $("aside").classList.remove("show");
  if (!hist.length || hist.at(-1)?.mask !== S.mask) recalc();
  render();
}
function jump(i) {
  if (!N[i]) return;
  route({ id: i, q: "", input: 0, output: 0, sites: 0, rel: "all" });
}
function tab(key, extra = {}) {
  route({ ...defaultState(), mask: S.mask, external: S.external, tab: key, ...extra });
}
function back() {
  if (hist.length) {
    const state = hist.pop();
    S = state;
    recalc();
    render();
  } else tab("map");
}
function fil(i) {
  const f = F[i];
  tab("index", { file: i, lang: f.l, sort: "s", kind: "file" });
}
function languages(l) {
  if (!l) tab("map");
  else if (S.tab === "index" && S.id < 0) tab("index", { lang: l });
  else tab("map", { lang: l });
}
function render() {
  if (!D) return;
  frame++;
  $("#tooltip").style.display = "none";
  $("#search").value = S.q;
  if (!embedded) {
    try {
      history.replaceState(null, "", S.id >= 0 ? "#symbol-" + S.id : "#");
    } catch {}
  }
  const which = S.id < 0 ? S.tab : S.tab === "deps" ? "deps" : "map";
  $("#tabs").innerHTML = [
    ["map", "Map"],
    ["index", "Functions"],
    ["deps", "Dependencies"],
  ]
    .map(([k, t]) => btn(k, ic(k) + t, "", 'aria-selected="' + (k === which) + '"'))
    .join("");
  let selected = S.id < 0 ? S.lang : N[S.id].l;
  $("#side").innerHTML =
    '<div class="r heading micro">Languages</div>' +
    btn(
      "all",
      ic("all") + "All languages" + num(defIds.length),
      "sideitem " + (!selected && S.tab !== "deps" ? "on" : ""),
    ) +
    L.map((l) =>
      btn(
        "lang",
        dot(l) +
          enc(l) +
          (archiveOnly.has(l) ? '<span class="archive-only">Archive</span>' : "") +
          num(counts[l] || 0),
        "sideitem " + (l === selected ? "on" : ""),
        'data-lang="' + l + '" ' + (!counts[l] ? "disabled" : ""),
      ),
    ).join("") +
    '<div class="line"></div><div class="heading micro r">Source sets<span class="sp"></span>' +
    btn("allsets", "All", "", 'title="Include all source sets"') +
    "</div>" +
    scopes
      .map((v, i) => {
        let b = !!(S.mask & (1 << i));
        return btn(
          "scope",
          '<span class="ck ' +
            (b ? "yes" : "") +
            '">' +
            (b ? ic("tick") : "") +
            "</span>" +
            v +
            num(scopeCounts[i]),
          "sideitem",
          'role="checkbox" aria-checked="' +
            b +
            '" data-i="' +
            i +
            '" title="' +
            [
              "Product, integrations and scripts",
              "Automated test sources",
              "Saved benchmark scripts and snapshots",
              "Bundled SQLite implementation",
            ][i] +
            '"',
        );
      })
      .join("") +
    '<div class="line"></div>' +
    btn(
      "unresolved",
      ic("branch") + "Unresolved" + num(N.filter((n) => active[n.i] && n.kind === "unresolved").length),
      "sideitem " + (S.kind === "unresolved" ? "on" : ""),
      'title="Dynamic, indirect or ambiguous call targets"',
    );
  if (S.id >= 0) detail();
  else if (S.tab === "index") directory();
  else if (S.tab === "deps") dependencies();
  else overview();
}
function bar(title, sub, actions = "", showBack = false) {
  $("#bar").innerHTML =
    (showBack ? btn("back", ic("back"), "iconbtn back", 'aria-label="Go back" title="Back (Esc)"') : "") +
    '<div class="title"><h1 class="ell" title="' +
    enc(title) +
    '">' +
    enc(title) +
    '</h1><div class="subtitle">' +
    sub +
    "</div></div>" +
    actions;
}
function pageUI(n, page, size, prefix = "", unit = "items") {
  let pages = Math.max(1, Math.ceil(n / size));
  return (
    '<div class="pager"><span>' +
    fmt(n ? page * size + 1 : 0) +
    "–" +
    fmt(Math.min(n, (page + 1) * size)) +
    " of " +
    fmt(n) +
    " " +
    unit +
    '</span><span class="pageinfo">' +
    (page + 1) +
    " / " +
    pages +
    "</span>" +
    ctrl(prefix + "prev", "left", "Previous page", page ? "" : "disabled") +
    ctrl(prefix + "next", "right", "Next page", page + 1 < pages ? "" : "disabled") +
    "</div>"
  );
}
function sortRows(rows) {
  const val = (n, k) =>
    k === "path" ? textLoc(n) : k === "lang" ? language(n) : k === "total" ? n.a + n.b : n[k];
  let sign = S.desc ? -1 : 1;
  return rows.sort((i, j) => {
    const x = val(N[i], S.sort),
      y = val(N[j], S.sort);
    return sign * (typeof x === "number" ? x - y : x.localeCompare(y, "en", { numeric: true })) || i - j;
  });
}
const pageSize = 80,
  siteSize = 45;
function table(rows, compact = false) {
  if (!rows.length) return empty("No matching symbols");
  let page = (S.page = Math.min(S.page, Math.floor((rows.length - 1) / pageSize)));
  sortRows(rows);
  const columns = compact
    ? [
        ["n", "Symbol", 46],
        ["a", "Incoming", 18],
        ["b", "Outgoing", 18],
        ["total", "Total", 18],
      ]
    : [
        ["n", "Name", 33],
        ["path", "Source", 33],
        ["lang", "Language", 15],
        ["a", "In", 9],
        ["b", "Out", 10],
      ];
  return (
    '<div class="tableWrap"><table><thead><tr>' +
    columns
      .map(
        ([k, v, w]) =>
          '<th style="width:' +
          w +
          '%">' +
          btn("sort", v + (S.sort === k ? (S.desc ? " ↓" : " ↑") : ""), "", 'data-sort="' + k + '"') +
          "</th>",
      )
      .join("") +
    "</tr></thead><tbody>" +
    rows
      .slice(page * pageSize, (page + 1) * pageSize)
      .map((i) => {
        let n = N[i],
          l = language(n),
          loc = textLoc(n),
          path = n.f >= 0 ? F[n.f].n + (n.s ? ":" + n.s : "") : loc;
        return (
          '<tr data-act="node" data-i="' +
          i +
          '"><td><button title="' +
          enc(n.n) +
          '">' +
          enc(n.n) +
          '</button><small class="ell">' +
          enc(compact ? (n.f >= 0 ? path : D.foreign[i] ? "Source traced" : category(n)) : category(n)) +
          "</small></td>" +
          (compact
            ? ""
            : '<td title="' +
              enc(loc) +
              '">' +
              (n.f >= 0
                ? btn("file", enc(path), "pathlink", 'data-i="' + n.f + '"')
                : "<span>" + enc(path) + "</span>") +
              '<small class="ell">' +
              enc(
                n.f >= 0
                  ? F[n.f].p.slice(0, -F[n.f].n.length)
                  : D.foreign[i]
                    ? "Dependency source"
                    : "Symbol reference",
              ) +
              "</small></td><td>" +
              tag(l, C(l)) +
              "</td>") +
          '<td class="code">' +
          fmt(n.a) +
          '</td><td class="code">' +
          fmt(n.b) +
          "</td>" +
          (compact ? '<td class="code">' + fmt(n.a + n.b) + "</td>" : "") +
          "</tr>"
        );
      })
      .join("") +
    "</tbody></table></div>" +
    pageUI(rows.length, page, pageSize, "", "symbols")
  );
}
function selector(id, options, value) {
  return (
    '<select id="' +
    id +
    '" aria-label="' +
    id +
    '">' +
    options
      .map(([k, v]) => '<option value="' + k + '" ' + (k === value ? "selected" : "") + ">" + v + "</option>")
      .join("") +
    "</select>"
  );
}
function directory() {
  const q = S.q.toLowerCase().trim().split(/\s+/).filter(Boolean);
  let rows = N.filter(
    (n) =>
      active[n.i] &&
      (!S.lang || S.lang === n.l) &&
      (S.file < 0 || n.f === S.file) &&
      (S.kind === "all" ||
        S.kind === "file" ||
        (S.kind === "definitions" && local(n)) ||
        (S.kind === "external" && n.kind === "API") ||
        (S.kind === "files" && n.kind === "file scope") ||
        (S.kind === "unresolved" && n.kind === "unresolved")) &&
      q.every((v) => n.key.includes(v)),
  ).map((n) => n.i);
  const opts = [
    ["definitions", "Definitions"],
    ["files", "Source files"],
    ["external", "External APIs"],
    ["unresolved", "Unresolved"],
    ["all", "All symbols"],
  ];
  const f = F[S.file],
    title = f
      ? f.n
      : S.q
        ? "Search results"
        : (S.lang ? S.lang + " · " : "") +
          {
            definitions: "Function index",
            files: "Source files",
            external: "External APIs",
            unresolved: "Unresolved targets",
            all: "All symbols",
          }[S.kind];
  bar(
    title,
    stat(rows.length, "matches") +
      info(
        f
          ? enc(f.p)
          : S.kind === "unresolved"
            ? "Ambiguous and indirect calls"
            : "Select a row to trace its connections",
      ),
    (S.file < 0 ? selector("kind", opts, S.kind) : "") +
      btn(
        "csv",
        ic("download") + '<span class="desk">CSV</span>',
        "btn",
        'title="Export listed symbols as CSV"',
      ),
    true,
  );
  $("#content").innerHTML = table(rows);
  window.rowsForCSV = rows;
}
function dependencies() {
  const all = Array.from(pkgMap.values()).sort(
    (a, b) =>
      b.usage - a.usage || b.inside - a.inside || b.callbacks - a.callbacks || a.name.localeCompare(b.name),
  );
  const matches = all.filter((p) => p.name.toLowerCase().includes(S.apiFilter.toLowerCase()));
  const pkg = matches.find((p) => p.name === S.pkg) || matches[0];
  bar(
    "External dependencies",
    stat(all.length, "packages & API groups") +
      info(
        stat(
          all.reduce((s, x) => s + x.usage, 0),
          "references",
        ),
      ) +
      info(
        stat(
          all.reduce((s, x) => s + x.callbacks, 0),
          "callbacks",
        ),
      ),
    ctrl("help", "help", "How are dependencies counted?"),
    true,
  );
  let ids = [],
    detail = "";
  if (pkg) {
    S.pkg = pkg.name;
    let within = (i, t) =>
      N[i].out.some(
        (k) =>
          rel[k] &&
          (types[E[k][3]] === t || (t === "dependency" && N[i].scope === 3 && N[E[k][1]].scope === 3)),
      );
    ids = pkg.ids.filter(
      (i) =>
        S.depMode === "all" ||
        (S.depMode === "callbacks" && within(i, "callback")) ||
        (S.depMode === "inside" && within(i, "dependency")) ||
        (S.depMode === "usage" &&
          (within(i, "callback") ||
            N[i].in.some((k) => rel[k] && pack(N[E[k][0]]) !== pkg.name && types[E[k][3]] !== "dependency"))),
    );
    if (!ids.length && S.depMode === "usage" && pkg.usage + pkg.callbacks === 0) ids = pkg.ids.slice();
    detail =
      '<div class="r"><h2 class="ell">' +
      enc(pkg.name) +
      '</h2><span class="sp"></span>' +
      selector(
        "depMode",
        [
          ["usage", "API boundary"],
          ["inside", "Calls within library"],
          ["callbacks", "Calls into Fyodor"],
          ["all", "All symbols"],
        ],
        S.depMode,
      ) +
      '<div class="desc">' +
      fmt(pkg.usage) +
      " references · " +
      fmt(pkg.callbacks) +
      " callbacks · " +
      fmt(pkg.inside) +
      " internal references</div></div>" +
      table(ids, true);
  }
  $("#content").innerHTML =
    '<div class="deps"><div class="packages"><div class="pfilter"><label class="search">' +
    ic("search") +
    '<input id="apiFilter" placeholder="Filter libraries…" type="search" aria-label="Filter libraries" value="' +
    enc(S.apiFilter) +
    '"></label></div><section>' +
    matches
      .map((p) =>
        btn(
          "pkg",
          '<div class="r"><b class="ell">' +
            enc(p.name) +
            "</b>" +
            num(p.usage) +
            '</div><div class="meter"><i style="width:' +
            Math.max(1, Math.sqrt(p.usage / Math.max(all[0].usage, 1)) * 100) +
            "%;--c:" +
            C("External") +
            '"></i></div><small>' +
            fmt(p.ids.length) +
            " symbols" +
            (p.inside ? " · source calls" : "") +
            (p.callbacks ? " · " + fmt(p.callbacks) + " callbacks" : "") +
            "</small>",
          "pkg " + (p === pkg ? "selected" : ""),
          'data-pkg="' + enc(p.name) + '"',
        ),
      )
      .join("") +
    '</section></div><div class="inside">' +
    (detail || empty("No matching libraries")) +
    "</div></div>";
  const item = $(".pkg.selected");
  if (item) {
    let u = item.parentElement;
    if (item.offsetTop > u.clientHeight || innerWidth <= 710)
      item.scrollIntoView({ block: "nearest", inline: "nearest" });
  }
}

let graph = null;
function overview() {
  const lens = S.lang,
    ids = lens ? defIds.filter((i) => N[i].l === lens) : defIds;
  const totalFiles = F.filter((f) => active[f.i] && (!lens || f.l === lens)).length;
  const apis = N.filter((n) => active[n.i] && n.kind === "API");
  const label = lens ? (archiveOnly.has(lens) ? "Archived " : "") + lens + " functions" : "Language map";
  const refCt = lens
    ? edgeIds.filter((j) => N[E[j][0]].l === lens || N[E[j][1]].l === lens).length
    : edgeIds.length;
  bar(
    label,
    stat(ids.length, "functions") + info(stat(totalFiles, "files")) + info(stat(refCt, "references")),
    lens
      ? btn("langlist", ic("index") + "<span>List functions</span>")
      : btn(
          "toggleExt",
          ic(S.external ? "eye" : "hide") + '<span class="desk">External APIs</span> ' + fmt(apis.length),
          "btn " + (S.external ? "on" : ""),
          'aria-pressed="' + S.external + '" title="Show or hide external API groups"',
        ),
    !!lens,
  );
  $("#content").innerHTML =
    '<div id="mapArea"><canvas id="viz" role="img" aria-label="Interactive ' +
    enc(label) +
    " showing " +
    ids.length +
    ' functions. The Functions tab provides the full interactive list."></canvas><div id="key"><span>' +
    dot("C") +
    "Function</span>" +
    (!lens && S.external ? '<span><i class="diamond"></i>API</span>' : "") +
    '<span><svg viewBox="0 0 24 12"><path d="M0 9 Q11 1 21 6 M17 2l5 4-6 2" stroke="#8499b4" stroke-width="1.6" fill="none"/></svg>' +
    (lens ? "Call" : "References") +
    '</span><span class="more">' +
    (lens ? "Select a dot to trace calls" : "Select a language to explore") +
    '</span></div><div class="zoom">' +
    ctrl("minus", "minus", "Zoom out") +
    '<button id="ratio" class="ratio" data-act="fit" title="Reset zoom">100%</button>' +
    ctrl("plus", "plus", "Zoom in") +
    ctrl("fit", "fit", "Fit map") +
    "</div></div>";
  const canvas = $("#viz"),
    ctx = canvas.getContext("2d", { alpha: true });
  let w,
    h,
    base,
    ox,
    oy,
    z = 1,
    tx = 0,
    ty = 0,
    hover = null,
    drag = null,
    changed = false;
  let groups = [],
    bundle = [],
    points = [],
    coords = new Map(),
    inside = [],
    nameLabels = [];
  const byName = new Map();
  const specs = {
    C: [207, 251, 159],
    JavaScript: [539, 162, 124],
    CUDA: [274, 531, 83],
    External: [672, 419, 128],
    "C++": [437, 385, 60],
    "C#": [983, 111, 44],
    Rust: [813, 145, 74],
    PowerShell: [944, 382, 69],
    PTX: [94, 495, 51],
    CMake: [850, 571, 43],
    GLSL: [511, 557, 38],
    SASS: [126, 601, 37],
    Batch: [455, 642, 35],
  };
  const portrait = {
    C: [151, 186, 125],
    JavaScript: [413, 151, 99],
    CUDA: [99, 477, 70],
    External: [326, 432, 108],
    "C++": [172, 366, 46],
    "C#": [181, 797, 38],
    Rust: [508, 318, 50],
    PowerShell: [410, 647, 71],
    PTX: [72, 623, 47],
    CMake: [281, 788, 42],
    GLSL: [452, 818, 35],
    SASS: [76, 752, 36],
    Batch: [207, 613, 33],
  };
  const links = new Map(),
    wires = new Map();
  const degree = (i) => N[i].a + N[i].b;
  const rand = (i) => {
    let v = Math.imul(i ^ 725813, 0x45d9f3b);
    v = Math.imul(v ^ (v >>> 16), 0x45d9f3b);
    return ((v ^ (v >>> 16)) >>> 0) / 4294967296;
  };
  let cw = 0,
    ch = 0,
    small = false;
  function build() {
    groups = [];
    bundle = [];
    points = [];
    inside = [];
    nameLabels = [];
    coords.clear();
    byName.clear();
    links.clear();
    wires.clear();
    small = w / h < 0.91;
    if (!lens) {
      cw = small ? 580 : 1110;
      ch = small ? 900 : 650;
      for (let lang of L.concat(S.external ? ["External"] : [])) {
        const pt = lang === "External" ? apis.map((n) => n.i) : ids.filter((i) => N[i].l === lang);
        if (!pt.length) continue;
        const [x, y, r] = (small ? portrait : specs)[lang];
        const g = { x, y, r, l: lang, c: C(lang), pt, a: 0, b: 0, internal: 0 };
        groups.push(g);
        byName.set(lang, g);
        const inner =
          r *
          (lang === "PowerShell"
            ? 0.68
            : lang === "GLSL" || lang === "CMake" || lang === "SASS"
              ? 0.6
              : lang === "JavaScript"
                ? 0.52
                : 0.396);
        pt.sort((a, b) => N[a].f - N[b].f || a - b);
        for (let j = 0; j < pt.length; j++) {
          let i = pt[j],
            a = j * 2.39996323 + rand(i) * 0.066,
            t = (j + 0.48) / pt.length;
          let rad = Math.sqrt(inner * inner * (1 - t) + (r - 5) ** 2 * t);
          const p = {
            i,
            x: x + Math.cos(a) * rad,
            y: y + Math.sin(a) * rad,
            g,
            t,
            rad,
            a,
            sz:
              Math.max(0.95, Math.min(3.65, (r / Math.sqrt(pt.length)) * 0.49)) *
              (0.86 + Math.min(0.7, Math.log1p(degree(i)) * 0.115)),
          };
          points.push(p);
          coords.set(i, p);
        }
      }
      for (let k of edgeIds) {
        let [a, b] = E[k],
          ga = byName.get(language(N[a])),
          gb = byName.get(language(N[b]));
        if (!ga || !gb) continue;
        if (ga === gb) {
          ga.internal++;
          continue;
        }
        ga.b++;
        gb.a++;
        const key = ga.l + "/" + gb.l;
        if (!wires.has(key)) wires.set(key, { a: ga, b: gb, v: 0 });
        wires.get(key).v++;
      }
      bundle = Array.from(wires.values()).sort((a, b) => b.v - a.v);
    } else {
      cw = w;
      ch = h - 40;
      const count = ids.length,
        rx = cw * 0.428,
        ry = ch * 0.423,
        rr = Math.min(rx, ry);
      let sorted = ids.slice().sort((a, b) => N[a].f - N[b].f || a - b);
      let cl = { c: C(lens), l: lens };
      const size = Math.min(5, Math.max(1.4, Math.sqrt((rx * ry) / count) * 0.47));
      for (let j = 0; j < count; j++) {
        let i = sorted[j],
          a = j * 2.39996322973,
          rad = Math.sqrt((j + 0.5) / count);
        const p = {
          i,
          x: cw / 2 + Math.cos(a) * rx * rad,
          y: ch / 2 + Math.sin(a) * ry * rad,
          g: cl,
          sz: size * (0.85 + Math.min(1, Math.log1p(degree(i)) * 0.14)),
        };
        points.push(p);
        coords.set(i, p);
      }
      for (let p of points)
        for (let k of N[p.i].out) {
          let b = coords.get(E[k][1]);
          if (b && rel[k]) inside.push([p, b]);
        }
      let high = points.slice().sort((a, b) => degree(b.i) - degree(a.i));
      const base = Math.min(20, Math.floor(Math.max(4, (w * h) / 44000)));
      for (let p of high) {
        if (nameLabels.length >= base) break;
        let text = N[p.i].n;
        let len = Math.min(27, text.length) * 6.8 + 12,
          x = Math.min(cw - len - 8, p.x + 6),
          y = p.y - 11;
        if (!nameLabels.some((l) => l.x < x + len + 15 && x < l.x + l.len + 15 && Math.abs(y - l.y) < 32)) {
          nameLabels.push({ x, y, len, text, p });
        }
      }
    }
  }
  function resize() {
    const box = canvas.getBoundingClientRect();
    if (box.width < 32 || box.height < 60) return;
    w = box.width;
    h = box.height;
    const dpr = Math.min(devicePixelRatio || 1, 2);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    build();
    base = Math.min((w - (lens ? 0 : 16)) / cw, (h - 40) / ch);
    ox = w / 2;
    oy = (h - 38) / 2;
    paint();
  }
  function circle(x, y, r) {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, TAU);
  }
  function glow(g) {
    let gr = ctx.createRadialGradient(g.x, g.y, g.r * 0.16, g.x, g.y, g.r * 1.35);
    gr.addColorStop(0, g.c + "0a");
    gr.addColorStop(0.6, g.c + "12");
    gr.addColorStop(1, g.c + "00");
    ctx.fillStyle = gr;
    circle(g.x, g.y, g.r * 1.35);
    ctx.fill();
    circle(g.x, g.y, g.r);
    ctx.strokeStyle = g.c + (hover?.g === g ? "d0" : "50");
    ctx.lineWidth = hover?.g === g ? 1.7 : 1;
    ctx.stroke();
  }
  function planWire({ a, b }) {
    const dx = b.x - a.x,
      dy = b.y - a.y,
      d = Math.hypot(dx, dy),
      vx = dx / d,
      vy = dy / d;
    let best = Infinity,
      pick;
    for (const bend of [
      0.16, 0.1, 0.21, 0.055, 0.26, 0, -0.11, -0.19, 0.34, -0.28, 0.45, -0.4, 0.6, -0.55, 0.75, -0.72,
    ])
      for (const shift of [0, 0.12, -0.12, 0.23, -0.23]) {
        const along = (d + a.r - b.r) / 2 + shift * d,
          curve = d * bend;
        const cx = a.x + vx * along - vy * curve,
          cy = a.y + vy * along + vx * curve;
        const q = Math.atan2(cy - a.y, cx - a.x),
          r = Math.atan2(cy - b.y, cx - b.x);
        const x = a.x + Math.cos(q) * (a.r + 2),
          y = a.y + Math.sin(q) * (a.r + 2),
          u = b.x + Math.cos(r) * (b.r + 3),
          v2 = b.y + Math.sin(r) * (b.r + 3);
        let score = Math.abs(bend - 0.16) * 80 + Math.abs(shift) * 22;
        if (Math.hypot(cx - a.x, cy - a.y) < a.r + 8 || Math.hypot(cx - b.x, cy - b.y) < b.r + 14) continue;
        for (const other of bundle) {
          if (!other.path) continue;
          for (const [px, py] of [
            [other.path.x, other.path.y],
            [other.path.u, other.path.v2],
          ]) {
            score += Math.max(0, 19 - Math.hypot(px - x, py - y), 19 - Math.hypot(px - u, py - v2)) * 6;
          }
        }
        for (let j = 0; j <= 25 && score < best; j++) {
          const t = j / 25,
            h = 1 - t,
            px = x * h * h + 2 * cx * h * t + u * t * t,
            py = y * h * h + 2 * cy * h * t + v2 * t * t;
          score += Math.max(0, 5 - px, px - cw + 5, 5 - py, py - ch + 5);
          for (let g of groups) {
            if (g === a || g === b) continue;
            const near = (g.r + 12) ** 2 - (g.x - px) ** 2 - (g.y - py) ** 2;
            if (near > 0) score += near / g.r;
          }
        }
        if (score < best) {
          pick = { x, y, u, v2, r, cx, cy };
          best = score;
        }
      }
    return pick;
  }
  function wire(o) {
    const { a, b, v } = o;
    const { x, y, u, v2, r, cx, cy } = (o.path ??= planWire(o));
    let grad = ctx.createLinearGradient(x, y, u, v2);
    grad.addColorStop(0, a.c);
    grad.addColorStop(1, b.c);
    const weight = Math.log10(1 + v);
    ctx.globalAlpha =
      hover && hover.g !== a && hover.g !== b
        ? 0.09
        : hover?.g === a || hover?.g === b
          ? 0.91
          : 0.42 + weight * 0.052;
    ctx.lineWidth = 0.8 + weight * 0.72;
    ctx.strokeStyle = grad;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.quadraticCurveTo(cx, cy, u, v2);
    ctx.stroke();
    ctx.save();
    ctx.translate(u, v2);
    ctx.rotate(r);
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(8 + weight, 4 + weight * 0.3);
    ctx.lineTo(8 + weight, -4 - weight * 0.3);
    ctx.fillStyle = b.c;
    ctx.fill();
    ctx.restore();
    ctx.globalAlpha = 1;
  }
  function paint() {
    if (!canvas.isConnected) return;
    $("#ratio").textContent = Math.round(z * 100) + "%";
    ctx.clearRect(0, 0, w, h);
    ctx.save();
    ctx.translate(ox + tx, oy + ty);
    ctx.scale(base * z, base * z);
    ctx.translate(-cw / 2, -ch / 2);
    if (lens) {
      ctx.strokeStyle = C(lens);
      ctx.globalAlpha = Math.max(0.016, Math.min(0.26, 25 / Math.max(1, inside.length)));
      ctx.lineWidth = 0.65;
      for (const [p, b] of inside) {
        if (z > 1.9 || inside.length < 8000 || rand(p.i + b.i) < 0.26) {
          ctx.beginPath();
          ctx.moveTo(p.x, p.y);
          ctx.lineTo(b.x, b.y);
          ctx.stroke();
        }
      }
      ctx.globalAlpha = 1;
    } else {
      for (let o of bundle) wire(o);
      for (let g of groups) {
        circle(g.x, g.y, g.r);
        ctx.fillStyle = "#0b1320";
        ctx.fill();
        glow(g);
      }
    }
    let peers = new Set();
    if (hover?.i != null) {
      let p = hover;
      ctx.lineWidth = 1.1 / Math.sqrt(z);
      for (let lk of [...N[p.i].out, ...N[p.i].in]) {
        let [a, b] = E[lk],
          to = a === p.i ? b : a,
          q = coords.get(to);
        if (!rel[lk] || !q || peers.has(to)) continue;
        peers.add(to);
        ctx.strokeStyle = a === p.i ? "#ffd28aaf" : "#b2e4ffaf";
        ctx.beginPath();
        ctx.moveTo(p.x, p.y);
        ctx.lineTo(q.x, q.y);
        ctx.stroke();
      }
    }
    for (let p of points) {
      const g = p.g,
        focused = hover?.i === p.i || peers.has(p.i);
      ctx.globalAlpha = focused
        ? 1
        : hover?.i != null
          ? 0.19
          : hover && hover.g !== g
            ? 0.48
            : 0.56 + 0.41 * rand(p.i + 1);
      const rad = focused ? p.sz * 1.7 : p.sz;
      ctx.fillStyle = focused ? "#fff" : g.c;
      if (g.l !== "External") {
        circle(p.x, p.y, rad);
        ctx.fill();
      } else {
        ctx.beginPath();
        ctx.moveTo(p.x - rad, p.y);
        ctx.lineTo(p.x, p.y - rad);
        ctx.lineTo(p.x + rad, p.y);
        ctx.lineTo(p.x, p.y + rad);
        ctx.fill();
      }
    }
    ctx.globalAlpha = 1;
    if (!lens) {
      for (let g of groups) {
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        const text = g.l === "External" ? "External APIs" : g.l;
        let font = Math.min(23, Math.max(15, g.r * 0.2), (g.r * 1.6) / (text.length * 0.52));
        if (small) font = Math.max(font, g.l === "PowerShell" ? 18 : 21);
        // Keep small language names legible in short desktop windows.
        const scale = Math.max(0.36, base * z);
        font = Math.max(font, 11 / scale);
        const countFont = Math.max(13, 10 / scale, font * 0.77);
        const height = font + countFont + 15;
        ctx.font = "600 " + font + 'px "Segoe UI",system-ui,sans-serif';
        const width = Math.max(ctx.measureText(text).width, fmt(g.pt.length).length * countFont * 0.63) + 15;
        ctx.fillStyle = g.r < 56 && scale > 0.7 ? "#0b132080" : "#0b1320e5";
        ctx.beginPath();
        ctx.roundRect(g.x - width * 0.5, g.y - height * 0.5, width, height, 10);
        ctx.fill();
        ctx.fillStyle = "#edf4ff";
        ctx.fillText(text, g.x, g.y - countFont / 2 - 2);
        ctx.font = "600 " + countFont + 'px "Cascadia Code",Consolas,monospace';
        ctx.fillStyle = g.c;
        ctx.fillText(fmt(g.pt.length), g.x, g.y + font / 2 + 2);
      }
    } else {
      for (const l of nameLabels) {
        let p = l.p;
        ctx.save();
        ctx.translate(p.x, p.y);
        ctx.scale(1 / Math.sqrt(z), 1 / Math.sqrt(z));
        let x = l.x - p.x,
          y = l.y - p.y;
        ctx.fillStyle = "#121f30f2";
        ctx.strokeStyle = C(lens) + "61";
        ctx.lineWidth = 0.7;
        ctx.beginPath();
        ctx.roundRect(x, y, l.len, 22, 5);
        ctx.fill();
        ctx.stroke();
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillStyle = "#e8f3ff";
        ctx.font = "11px Consolas,monospace";
        ctx.fillText(l.text.length > 27 ? l.text.slice(0, 25) + "…" : l.text, x + 6, y + 11, l.len - 10);
        ctx.restore();
      }
    }
    ctx.restore();
  }
  function hit(u, v) {
    let x = (u - ox - tx) / base / z + cw / 2,
      y = (v - oy - ty) / base / z + ch / 2;
    if (lens)
      for (const a of nameLabels) {
        let px = (x - a.p.x) * Math.sqrt(z) + a.p.x,
          py = (y - a.p.y) * Math.sqrt(z) + a.p.y;
        if (px > a.x && px < a.x + a.len && py > a.y && py < a.y + 22) return a.p;
      }
    let g = groups.find((p) => Math.hypot(p.x - x, p.y - y) < p.r + 4);
    if (!lens && (!g || z < 1.35)) return g;
    let best = null,
      dist = Infinity;
    for (let p of points) {
      let d = (p.x - x) ** 2 + (p.y - y) ** 2;
      if (d < dist && d < (p.sz + 6 / base / z) ** 2) {
        dist = d;
        best = p;
      }
    }
    return best || g;
  }
  function hint(e, p) {
    const tip = $("#tooltip");
    if (!p) {
      tip.style.display = "none";
      return;
    }
    if (p.i != null) {
      let n = N[p.i];
      tip.innerHTML =
        "<b>" +
        enc(n.n) +
        '</b><span class="muted">' +
        enc(textLoc(n)) +
        '</span><span class="muted">' +
        fmt(n.a) +
        " in · " +
        fmt(n.b) +
        " out</span>";
    } else {
      tip.innerHTML =
        '<b style="color:' +
        p.c +
        '">' +
        enc(p.l) +
        "</b> · " +
        fmt(p.pt.length) +
        (p.l === "External" ? " APIs" : " functions") +
        '<span class="muted">' +
        fmt(p.internal) +
        " internal · " +
        fmt(p.a) +
        " in · " +
        fmt(p.b) +
        ' out</span><span class="muted">' +
        (p.l === "External" ? "Explore dependencies" : "Explore functions") +
        "</span>";
    }
    tip.style.display = "block";
    tip.style.left = Math.max(6, Math.min(innerWidth - tip.offsetWidth - 8, e.clientX + 15)) + "px";
    tip.style.top = Math.max(6, Math.min(innerHeight - tip.offsetHeight - 8, e.clientY + 16)) + "px";
  }
  const zoom = (factor, u = ox, v = oy) => {
    let next = Math.min(18, Math.max(0.43, z * factor)),
      ratio = next / z;
    tx = (tx + ox - u) * ratio + u - ox;
    ty = (ty + oy - v) * ratio + v - oy;
    z = next;
    hover = null;
    $("#tooltip").style.display = "none";
    paint();
  };
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      zoom(Math.exp(-e.deltaY * 0.00135), e.offsetX, e.offsetY);
    },
    { passive: false },
  );
  canvas.onpointerdown = (e) => {
    drag = { x: e.clientX, y: e.clientY, tx, ty };
    changed = false;
    canvas.setPointerCapture(e.pointerId);
    $("#tooltip").style.display = "none";
  };
  canvas.onpointermove = (e) => {
    if (drag) {
      let dx = e.clientX - drag.x,
        dy = e.clientY - drag.y;
      if (Math.hypot(dx, dy) > 4) changed = true;
      if (changed) {
        tx = drag.tx + dx;
        ty = drag.ty + dy;
        hover = null;
        canvas.style.cursor = "grabbing";
        paint();
      }
      return;
    }
    let p = hit(e.offsetX, e.offsetY);
    if (p !== hover) {
      hover = p;
      paint();
    }
    hint(e, p);
    canvas.style.cursor = p ? "pointer" : "grab";
  };
  canvas.onpointerup = (e) => {
    if (!drag) return;
    drag = null;
    canvas.style.cursor = "grab";
    if (changed) return;
    let p = hit(e.offsetX, e.offsetY);
    if (!p) return;
    if (p.i != null) jump(p.i);
    else if (p.l === "External") tab("deps");
    else languages(p.l);
  };
  canvas.onpointercancel = () => {
    drag = null;
  };
  canvas.onpointerleave = () => {
    hover = null;
    $("#tooltip").style.display = "none";
    paint();
  };
  graph = {
    resize,
    zoom,
    fit() {
      tx = ty = 0;
      z = 1;
      paint();
    },
  };
  resize();
}

const buildId = "%%VERSION%%";
let activeVersion = buildId;
const storageKey = "fyodor-atlas:" + location.pathname;
function saveView(s) {
  const n = N[s.id];
  return { ...s, filePath: F[s.file]?.p, ref: n ? [F[n.f]?.p ?? null, n.n, n.pkg, n.kind, n.s] : null };
}
function readView({ filePath, ref, ...state }) {
  const next = { ...state, id: -1, file: -1 };
  if (filePath) {
    next.file = F.findIndex((f) => f.p === filePath);
    if (next.file < 0) return { ...defaultState(), mask: state.mask, tab: "index" };
  }
  if (ref) {
    const [path, name, pkg, kind, start] = ref;
    let best = Infinity;
    for (const n of N)
      if ((F[n.f]?.p ?? null) === path && n.n === name && n.pkg === pkg && n.kind === kind) {
        const delta = Math.abs(n.s - start);
        if (delta < best) {
          next.id = n.i;
          best = delta;
        }
      }
  }
  if (state.lang && !L.includes(state.lang)) next.lang = "";
  return next;
}
function resume(current) {
  try {
    const saved = embedded ? current : JSON.parse(sessionStorage.getItem(storageKey));
    if (!embedded) sessionStorage.removeItem(storageKey);
    if (!saved || saved.at < Date.now() - 60000) return null;
    hist = saved.stack.map(readView);
    S = readView(saved.view);
    return saved;
  } catch {
    return null;
  }
}
function liveStatus(phase) {
  const label = $("#liveState");
  if (!label) return;
  label.textContent =
    {
      ready: "Auto-update on",
      building: "Updating graph…",
      error: "Update failed",
      stopped: "Offline snapshot",
    }[phase] || "Offline snapshot";
  label.parentNode.dataset.status = phase;
  label.parentNode.title =
    embedded && phase === "stopped"
      ? "Showing the snapshot bundled with Fyodor."
      : phase === "error"
        ? "Showing the previous graph. See .tools/function-atlas/watch.log."
        : phase === "ready"
          ? "Watching this checkout for source changes."
          : phase === "building"
            ? "Scanning changed sources."
            : "Run scripts/Start-Function-Atlas.cmd to enable auto-update.";
}
function captureView() {
  // Keep source identities across scans. Array indices shift as files and calls change.
  return {
    at: Date.now(),
    view: saveView(S),
    stack: hist.slice(-25).map(saveView),
    top: $(".tableWrap")?.scrollTop || 0,
    field: document.activeElement?.id,
    caret: document.activeElement?.selectionStart,
    modal: $("#about").open,
  };
}
function reloadAtlas() {
  try {
    sessionStorage.setItem(storageKey, JSON.stringify(captureView()));
  } catch {}
  history.replaceState(null, "", "#");
  location.reload();
}
function watchHost() {
  liveStatus("stopped");
  let request = 0;
  window.addEventListener("message", async (event) => {
    if (event.source !== window.parent || window.parent === window) return;
    const { type, phase, version, payload } = event.data ?? {};
    if (type === "fyodor:atlas:refresh") {
      const id = ++request;
      liveStatus("building");
      try {
        if (typeof version !== "string" || !/^[a-f0-9]{16}$/.test(version))
          throw new Error("Invalid atlas version");
        const next = await unpack(payload);
        if (id !== request) return;
        activeVersion = version;
        install(next, captureView());
        liveStatus("ready");
      } catch {
        if (id !== request) return;
        liveStatus("error");
        tellHost("error");
      }
    }
    if (type === "fyodor:atlas:status" && ["ready", "building", "stopped", "error"].includes(phase))
      liveStatus(phase);
  });
}
function startLive() {
  // A small local stylesheet is readable in a file URL without a server or a network request.
  if (location.protocol !== "file:" || !location.pathname.endsWith("/fyodor-function-atlas.html")) return;
  if (mirror && mirror.dataset.target !== new URL(location.pathname, location.href).href) return;
  const status = sourceRoot + ".tools/function-atlas/" + (mirror?.dataset.status || "live.css");
  let checking = false,
    timer;
  function check() {
    if (checking || document.hidden) return;
    checking = true;
    const sheet = document.createElement("link");
    sheet.rel = "stylesheet";
    sheet.href = status + "?t=" + Date.now();
    const finish = (delay) => {
      sheet.remove();
      checking = false;
      clearTimeout(timer);
      timer = setTimeout(check, delay);
    };
    sheet.onerror = () => {
      liveStatus("stopped");
      finish(30000);
    };
    sheet.onload = () => {
      const css = getComputedStyle(document.documentElement);
      const get = (k) => css.getPropertyValue("--atlas-" + k).trim();
      const ver = get("build"),
        age = Date.now() / 1000 - Number(get("time"));
      const phase = get("phase");
      const fresh = age >= -5 && age < (phase === "building" ? 150 : 32);
      liveStatus(fresh ? phase : "stopped");
      if (
        fresh &&
        /^v[a-f0-9]{16}$/.test(ver) &&
        ver !== "v" + buildId &&
        (phase === "ready" || phase === "stopped")
      ) {
        reloadAtlas();
        return;
      }
      finish(fresh && phase !== "stopped" ? 2000 : 7500);
    };
    document.head.appendChild(sheet);
  }
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) check();
  });
  check();
}

const typename = (t) =>
  ({
    external: "External",
    dispatch: "Dispatch",
    call: "Call",
    indirect: "Indirect",
    unresolved: "Unresolved",
    ambiguous: "Ambiguous",
    HTTP: "HTTP route",
    callback: "Callback",
    dependency: "In library",
  })[t] || t;
const typecolor = (t) =>
  ({
    external: "#ffc580",
    dispatch: "#a6c5ff",
    call: "#8ad3fd",
    indirect: "#9eafc9",
    ambiguous: "#c4b6fb",
    unresolved: "#9eafc9",
    callback: "#ce9cff",
    dependency: "#ffbc81",
    HTTP: "#6ee2c0",
  })[t] || "#b8cbe5";
function groupSites(sites, from) {
  const map = new Map();
  for (const k of sites)
    if (rel[k]) {
      const id = E[k][from ? 0 : 1];
      let g = map.get(id);
      if (!g) {
        g = { id, sites: [], types: new Set() };
        map.set(id, g);
      }
      g.sites.push(k);
      g.types.add(types[E[k][3]]);
    }
  return [...map.values()].sort(
    (a, b) => b.sites.length - a.sites.length || N[a.id].n.localeCompare(N[b.id].n),
  );
}
const fpath = (f, s) => enc(F[f].p) + (s ? ":" + s : "");
function detail() {
  const n = N[S.id],
    f = F[n.f],
    foreign = D.foreign[n.i],
    l = language(n),
    col = C(l);
  const sub =
    tag(l, col) +
    '<span class="ell">' +
    enc(category(n)) +
    "</span>" +
    info(stat(n.a, "incoming")) +
    info(stat(n.b, "outgoing"));
  let buttons = btn(
    "copy",
    ic("copy") + '<span class="desk">Copy location</span>',
    "btn",
    'title="Copy symbol location"',
  );
  if (f)
    buttons += btn(
      "file",
      ic("file") + '<span class="desk">File</span>',
      "btn",
      'data-i="' + n.f + '" title="Show functions in this file"',
    );
  if (pack(n) && n.kind !== "unresolved")
    buttons += btn(
      "pkgDetail",
      ic("deps") + '<span class="desk">Library</span>',
      "btn",
      'title="Browse library"',
    );
  bar(n.n, sub, buttons, true);
  const ins = groupSites(n.in, true),
    outs = groupSites(n.out, false);
  const height = $("#content").clientHeight;
  const rowHeight = innerWidth <= 710 ? 84 : 64;
  const flowHeight = height - Math.max(100, height * 0.3) - 58;
  const size = Math.min(10, Math.max(1, Math.floor(flowHeight / rowHeight)));
  function head(array, key, title) {
    const pages = Math.max(1, Math.ceil(array.length / size));
    S[key] = Math.min(S[key], pages - 1);
    return (
      '<div class="r"><h3>' +
      title +
      "<span>" +
      fmt(array.length) +
      "</span></h3>" +
      (pages > 1
        ? ctrl(key + "-", "left", "Previous " + title, S[key] ? "" : "disabled") +
          '<span class="smallpage">' +
          (S[key] + 1) +
          "/" +
          pages +
          "</span>" +
          ctrl(key + "+", "right", "More " + title, S[key] + 1 < pages ? "" : "disabled")
        : "") +
      "</div>"
    );
  }
  function boxes(array, key) {
    return (
      '<div class="flowcol">' +
      (array.length
        ? array
            .slice(S[key] * size, (S[key] + 1) * size)
            .map((g) => {
              const tgt = N[g.id],
                h = language(tgt),
                c = C(h),
                label = Array.from(g.types).map(typename).join(" · ");
              return btn(
                "node",
                (h === "External" ? '<i class="diamond"></i>' : dot(h)) +
                  '<div class="sym"><b class="ell">' +
                  enc(tgt.n) +
                  '</b><small class="ell">' +
                  enc(tgt.pkg || F[tgt.f].n) +
                  " · " +
                  enc(label) +
                  "</small></div><strong>×" +
                  fmt(g.sites.length) +
                  "</strong>",
                "flowbox " + key,
                'data-i="' +
                  g.id +
                  '" data-style="' +
                  (g.types.has("indirect") || g.types.has("ambiguous") || g.types.has("unresolved")
                    ? "dash"
                    : "") +
                  '" style="--c:' +
                  c +
                  '" title="' +
                  enc(tgt.n + "\n" + textLoc(tgt) + "\n" + label) +
                  '"',
              );
            })
            .join("")
        : '<div class="empty">' +
          (key === "input"
            ? "No indexed callers"
            : n.kind === "API" && !foreign
              ? "External boundary"
              : "No indexed calls") +
          "</div>") +
      "</div>"
    );
  }
  const source = f
    ? n.s
      ? fpath(n.f, n.s) + (n.e !== n.s ? "–" + n.e : "")
      : enc(f.p)
    : foreign
      ? enc(foreign[0]) + ":" + foreign[1] + "–" + foreign[2]
      : n.kind === "unresolved"
        ? "Target could not be uniquely resolved."
        : "API reference only. No body indexed.";
  let mid =
    '<div class="flowcol center"><div class="fcenter" style="--c:' +
    col +
    '">' +
    tag(f ? l : foreign ? "Library source" : l, col) +
    "<h2>" +
    enc(n.n) +
    "</h2><p>" +
    source +
    "</p>" +
    (f && !embedded
      ? '<a class="btn" href="' + enc(sourceRoot) +
        f.p.split("/").map(encodeURIComponent).join("/") +
        '" target="_blank" rel="noopener">' +
        ic("link") +
        "Source</a>"
      : "") +
    "</div></div>";
  const all = Array.from(new Set([...n.in, ...n.out])).filter((k) => rel[k]);
  const avail = Array.from(new Set(all.map((k) => types[E[k][3]])));
  const shown = all.filter((k) => S.rel === "all" || types[E[k][3]] === S.rel);
  S.sites = Math.min(S.sites, Math.max(0, Math.ceil(shown.length / siteSize) - 1));
  function site(k) {
    let [a, b, line, t] = E[k],
      src = N[a],
      dst = N[b],
      ty = types[t],
      link = a === n.i ? b : a;
    let fname =
      F[D.sites[k]]?.p ??
      (src.f >= 0 ? F[src.f].p : ty === "dependency" ? D.foreign[a]?.[0] : dst.f >= 0 ? F[dst.f].p : src.pkg);
    const label = (fname || "").split("/").pop() + ":" + line;
    return btn(
      "node",
      '<span class="ell">' +
        enc(src.n) +
        "</span>" +
        ic("forward") +
        '<span class="ell">' +
        enc(dst.n) +
        "</span>" +
        tag(typename(ty), typecolor(ty)) +
        '<span class="ell code">' +
        enc(D.routes[k] || label) +
        "</span>",
      "site",
      'data-i="' +
        link +
        '" title="' +
        enc(src.n + " → " + dst.n + "\n" + fname + ":" + line + (D.routes[k] ? " · " + D.routes[k] : "")) +
        '"',
    );
  }
  $("#content").innerHTML =
    '<div id="detail"><div class="detailbody"><div class="flowhead">' +
    head(ins, "input", "Callers") +
    '<div class="sp micro desk">Call graph</div>' +
    head(outs, "output", "Callees") +
    "</div>" +
    '<div id="flow"><svg aria-hidden="true"></svg>' +
    boxes(ins, "input") +
    mid +
    boxes(outs, "output") +
    '</div></div><div class="sites"><header><b>References <span class="muted">' +
    fmt(shown.length) +
    '</span></b><div class="sp"></div>' +
    selector("rel", [["all", "All types"], ...avail.map((k) => [k, typename(k)])], S.rel) +
    (shown.length > siteSize
      ? ctrl("sites-", "left", "Previous references", S.sites ? "" : "disabled") +
        "<span>" +
        (S.sites + 1) +
        " / " +
        Math.ceil(shown.length / siteSize) +
        "</span>" +
        ctrl("sites+", "right", "Next references", (S.sites + 1) * siteSize >= shown.length ? "disabled" : "")
      : "") +
    "</header><section>" +
    (shown.length
      ? shown
          .slice(S.sites * siteSize, (S.sites + 1) * siteSize)
          .map(site)
          .join("")
      : '<p style="padding:14px 20px" class="muted">No references found in the current source sets.</p>') +
    "</section></div></div>";
  drawFlow();
}
function drawFlow() {
  const main = $("#flow");
  if (!main) return;
  let r = main.getBoundingClientRect(),
    box = $(".fcenter").getBoundingClientRect(),
    html = "";
  for (const item of main.querySelectorAll(".flowbox")) {
    let a = item.getBoundingClientRect(),
      left = item.classList.contains("input"),
      color = left ? "#73bbf5" : "#59d5b4";
    let x = (left ? a.right : box.right) - r.left,
      y = (left ? a : box).top - r.top + (left ? a : box).height / 2;
    let u = (left ? box.left : a.left) - r.left,
      v = (left ? box : a).top - r.top + (left ? box : a).height / 2,
      m = (x + u) / 2;
    html +=
      '<path d="M' +
      x +
      " " +
      y +
      " C" +
      m +
      " " +
      y +
      " " +
      m +
      " " +
      v +
      " " +
      u +
      " " +
      v +
      '" stroke="' +
      color +
      '" stroke-opacity=".68" fill="none" stroke-width="1.6" ' +
      (item.dataset.style ? 'stroke-dasharray="4 4"' : "") +
      '/><path d="M' +
      u +
      " " +
      v +
      'l-6 -3 v6z" fill="' +
      color +
      '"/>';
  }
  $("#flow svg").innerHTML = html;
}
function help() {
  let exact = defIds.length,
    foreign = Object.keys(D.foreign).length;
  $("#about").innerHTML =
    '<div class="r"><h2>Reading the atlas</h2><span class="sp"></span>' +
    ctrl("close", "close", "Close") +
    "</div>" +
    "<p>The overview groups definitions by source language. Each dot represents one definition, including methods and anonymous functions. Orange diamonds represent external symbols. Arrows show reference direction and thicker links indicate more sites. Same-language calls appear inside language views. Large groups sample lines at low zoom. Select a symbol to see all of its connections.</p>" +
    "<h3>Navigation</h3><p>Pick a language to inspect its graph. Zoom or drag to move around. Hover over a dot to highlight related functions. In the graph, the left side calls the center, which calls the right side. Select a neighbor to follow it. Press <kbd>/</kbd> to search and <kbd>Esc</kbd> to go back.</p>" +
    "<h3>Source coverage</h3><p>" +
    fmt(N.filter(local).length) +
    " definitions in " +
    fmt(F.length) +
    " source files from the working tree, including tests, archived benchmark sources and vendored SQLite. Git-ignored build folders, tools, binary artifacts, inactive patch text and installed dependency trees are excluded from the definition count. File-scope calls have their own source nodes. The scope filters apply to both ends of repository calls.</p>" +
    "<p>Tree-sitter reads source text using precompiled WebAssembly grammars. PowerShell supplies its syntax tree. CMake, shaders and assembly use language-specific matching. Conditional paths, generated variants, overloaded methods and symbol references are static estimates. Reference counts reflect source locations. The unresolved list keeps indirect or ambiguous dispatch visible. It is excluded from the overview links. A lack of indexed references does not prove code is unused.</p>" +
    "<h3>External calls and callbacks</h3><p>The dependencies tab includes APIs, runtimes, builtins and libraries. Choose “Calls into Fyodor” for recognized callbacks. “Calls within library” shows vendored SQLite internals and the first layer of calls in matched library bodies. " +
    fmt(foreign) +
    " external symbols have source locations from available llama.cpp, GGML or MTMD sources. Matched source code can differ from a compiled library. Unavailable bodies end at the named API. HTTP routes connect API calls to native handlers. GTK signals link to their C callbacks.</p>" +
    (embedded
      ? "<h3>Updates</h3><p>The web interface includes an offline snapshot. During development, the local watcher refreshes this view as the source changes. Use Copy location to find a definition in your checkout.</p>"
      : "<h3>Automatic updates</h3><p>Run <code>scripts/Start-Function-Atlas.cmd</code> in the checkout to start the local file watcher. It refreshes the repository page and its configured mirror. Visible tabs check for changes and restore your selection. If an update fails, check <code>.tools/function-atlas/watch.log</code>.</p><p>Source links open files in the checkout. The graph and search work offline even if the watcher stops.</p>") +
    "<p>Download the data to inspect every node, edge type and call site.</p><details><summary>Parser notes (" +
    D.issues.length +
    ")</summary>" +
    D.issues.map((i) => "<p><b>" + enc(i[0]) + "</b> " + enc(i[1]) + "</p>").join("") +
    '</details><p class="code">Source fingerprint ' +
    enc(D.snapshot) +
    (D.rev === D.snapshot ? "" : " · " + enc(D.rev)) +
    "</p>";
  $("#about").showModal();
}
function save(name, body, mime) {
  const url = URL.createObjectURL(new Blob([body], { type: mime })),
    a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}
function exportCSV() {
  const safe = (v) => {
    let t = String(v);
    if (/^[=+\-@\t\r]/.test(t)) t = "'" + t;
    return '"' + t.replaceAll('"', '""') + '"';
  };
  save(
    "fyodor-symbols.csv",
    "\ufeff" +
      [
        ["Symbol", "Kind", "Language", "Source", "Start", "End", "Package", "Incoming", "Outgoing"],
        ...window.rowsForCSV.map((i) => {
          const n = N[i];
          return [
            n.n,
            n.kind,
            language(n),
            F[n.f]?.p || D.foreign[i]?.[0] || "",
            n.s || D.foreign[i]?.[1] || "",
            n.e || D.foreign[i]?.[2] || "",
            pack(n),
            n.a,
            n.b,
          ];
        }),
      ]
        .map((row) => row.map(safe).join(","))
        .join("\r\n"),
    "text/csv;charset=utf-8",
  );
}
function clearFilters() {
  const mask = S.mask;
  S = defaultState();
  S.mask = mask;
  recalc();
  render();
}
document.addEventListener("click", (e) => {
  const t = e.target.closest("[data-act]");
  if (!t || !D) return;
  const a = t.dataset.act,
    i = Number(t.dataset.i);
  if (a === "home") route(defaultState());
  if (a === "all") tab("map");
  if (a === "back") back();
  if (a === "menu") $("aside").classList.toggle("show");
  if (a === "help") help();
  if (a === "close") $("#about").close();
  if (a === "download")
    save(
      "fyodor-graph.json",
      JSON.stringify({
        ...D,
        schema: {
          files: ["path", "language", "scope"],
          nodes: ["name", "fileIndex", "start", "end", "kind", "package"],
          edges: ["sourceIndex", "targetIndex", "line", "kindIndex"],
          foreign: ["path", "start", "end"],
          sites: "edge index to callback registration file index",
          routes: "edge index to literal path",
        },
      }),
      "application/json",
    );
  if (a === "csv") exportCSV();
  if (a === "scope" || a === "allsets") {
    let mask = a === "allsets" ? 15 : S.mask ^ (1 << i);
    if (!mask) {
      note("Keep at least one source set selected");
      return;
    }
    route({ mask, page: 0, id: -1, lang: "", file: -1, kind: S.kind === "file" ? "definitions" : S.kind });
  }
  if (["map", "deps", "index"].includes(a)) tab(a, a === "deps" ? { sort: "total", desc: true } : {});
  if (a === "unresolved") tab("index", { kind: "unresolved", sort: "a", desc: true });
  if (a === "toggleExt") route({ external: !S.external });
  if (a === "lang") languages(t.dataset.lang);
  if (a === "langlist") tab("index", { lang: S.lang });
  if (a === "node") jump(i);
  if (a === "file") fil(i);
  if (a === "pkgDetail") tab("deps", { pkg: pack(N[S.id]), sort: "total", desc: true, depMode: "all" });
  if (a === "pkg") route({ pkg: t.dataset.pkg, page: 0, depMode: "usage" });
  if (a === "sort") {
    const key = t.dataset.sort;
    S.desc = S.sort === key ? !S.desc : ["a", "b", "total"].includes(key);
    S.sort = key;
    S.page = 0;
    render();
  }
  if (a === "next" || a === "prev") {
    S.page += a === "next" ? 1 : -1;
    render();
  }
  if (/^(sites|input|output)[+-]$/.test(a)) {
    let key = a.slice(0, -1);
    S[key] += a.endsWith("+") ? 1 : -1;
    detail();
  }
  if (a === "plus" || a === "minus") graph?.zoom(a === "plus" ? 1.32 : 1 / 1.32);
  if (a === "fit") graph?.fit();
  if (a === "copy") {
    let n = N[S.id],
      v = n.f >= 0 || D.foreign[n.i] ? textLoc(n) : n.pkg + " · " + n.n;
    if (embedded) {
      // Sandboxed frames do not get the async Clipboard API. Keep the fallback
      // directly in the click handler so user activation is still available.
      const input = document.createElement("textarea");
      input.value = v;
      input.style.cssText = "position:fixed;left:-100vw";
      document.body.append(input);
      input.select();
      let copied = false;
      try {
        copied = document.execCommand("copy");
      } finally {
        input.remove();
        t.focus({ preventScroll: true });
      }
      note(copied ? "Location copied" : v);
    } else if (navigator.clipboard)
      navigator.clipboard
        .writeText(v)
        .then(() => note("Location copied"))
        .catch(() => note(v));
    else note(v);
  }
});
document.addEventListener("change", (e) => {
  if (["kind", "rel", "depMode"].includes(e.target.id)) {
    let k = e.target.id;
    route({
      [k]: e.target.value,
      page: 0,
      sites: 0,
      ...(k === "kind" && !["definitions", "files"].includes(e.target.value) ? { lang: "" } : {}),
    });
  }
});
document.addEventListener("input", (e) => {
  if (e.target.id === "search") {
    let value = e.target.value;
    if (!value && S.q) {
      back();
      return;
    }
    const first = !S.q;
    if (first) {
      hist.push({ ...S });
      S = { ...defaultState(), mask: S.mask, tab: "index", kind: "all" };
    }
    S.q = value;
    S.page = 0;
    render();
  } else if (e.target.id === "apiFilter") {
    S.apiFilter = e.target.value;
    S.page = 0;
    const pos = e.target.selectionStart;
    dependencies();
    $("#apiFilter").focus();
    $("#apiFilter").setSelectionRange(pos, pos);
  }
});
document.addEventListener("keydown", (e) => {
  if (!D || $("#about").open) return;
  if (e.key === "Escape") {
    e.preventDefault();
    if ($("aside").classList.contains("show")) return $("aside").classList.remove("show");
    if (e.target.id === "apiFilter") {
      S.apiFilter = "";
      dependencies();
      return;
    }
    if (e.target.tagName === "INPUT") e.target.blur();
    if (hist.length) back();
    else if (embedded && S.id < 0 && S.tab === "map" && !S.lang) tellHost("close");
    else clearFilters();
    return;
  }
  if (e.target.matches("input,select,textarea")) {
    if (e.key === "Enter" && e.target.id === "search" && window.rowsForCSV?.length) {
      e.target.blur();
      jump(window.rowsForCSV[0]);
    }
    return;
  }
  if (e.key === "/") {
    e.preventDefault();
    $("#search").focus();
    $("#search").select();
  }
  if (!e.ctrlKey && !e.metaKey && S.tab === "map" && S.id < 0) {
    if (e.key === "+" || e.key === "=") graph?.zoom(1.32);
    if (e.key === "-") graph?.zoom(1 / 1.32);
    if (e.key === "0") graph?.fit();
  }
});
let resizeTimer;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    if (!D) return;
    if (S.id >= 0) detail();
    else if (S.tab === "map") graph?.resize();
  }, 90);
});
init().catch((e) => {
  tellHost("error");
  $("#content").innerHTML =
    '<div class="empty">Unable to open the atlas. Use a current browser that supports gzip decompression.<br>' +
    enc(e.message) +
    "</div>";
  console.error(e);
});
