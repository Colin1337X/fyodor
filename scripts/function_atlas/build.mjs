// Merge per-language references and pack the complete graph into a single offline HTML page.
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { basename, dirname, extname, join } from 'node:path';
import { gzipSync } from 'node:zlib';
import { read } from './syntax.mjs';

const labels = {
  '.js': 'JavaScript',
  '.mjs': 'JavaScript',
  '.c': 'C',
  '.cpp': 'C++',
  '.cs': 'C#',
  '.h': 'C',
  '.inc': 'C',
  '.cu': 'CUDA',
  '.py': 'Python',
  '.rs': 'Rust',
  '.ps1': 'PowerShell',
  '.cmake': 'CMake',
  '.txt': 'CMake',
  '.cmd': 'Batch',
  '.sass': 'SASS',
  '.ptx': 'PTX',
  '.comp': 'GLSL',
};
function describe(p) {
  const lang = p.startsWith('integration/llama/') && p.endsWith('.inc') ? 'C++' : labels[extname(p)];
  const scope = p.includes('/vendor/')
    ? 'Vendored'
    : /^(backend\/benchmarks|saved-results)\//.test(p)
      ? 'Archive'
      : p.includes('/tests/') || basename(p).startsWith('test_')
        ? 'Tests'
        : 'Project';
  return [p, lang, scope];
}
const routeNames = {
  '/model/info': 'nya_handle_model_info',
  '/model/compute': 'nya_handle_model_compute',
  '/runtime': 'nya_handle_runtime',
  '/model/load': 'nya_handle_model_load',
  '/model/unload': 'nya_handle_model_unload',
  '/model/run': 'nya_handle_model_run',
  '/generate': 'nya_handle_generate',
  '/resources/': 'nya_handle_resources',
  '/context/': 'nya_handle_context',
};
function match(catalog, pkg, name) {
  const symbol = name.split('::').at(-1).split('.').at(-1);
  if (!symbol || /Url(\.|::)/.test(name)) return;
  if (['tauri', 'tauri_plugin_dialog', 'serde_json'].includes(pkg) && name.slice(1).includes('.')) return;
  const key = pkg === '@tauri-apps/api/core' ? '@tauri-apps/api' : pkg;
  const entries = catalog[key]?.[symbol];
  if (!Array.isArray(entries)) return;
  const candidates = entries.filter(([file, start]) => {
    if (pkg === 'tauri' && symbol === 'spawn_blocking')
      return file.endsWith('async_runtime.rs') && start > 200;
    if (pkg === 'tauri_plugin_dialog' && symbol === 'init') {
      const module = /^(desktop|mobile)::/.exec(name)?.[1] || 'lib';
      return file.endsWith('/' + module + '.rs');
    }
    if (
      pkg === 'serde_json' &&
      /^(to_string|to_value|to_writer|to_vec|from_value|from_str|from_slice|from_reader)$/.test(symbol)
    )
      return /\/(ser|de|value\/mod)\.rs$/.test(file);
    return true;
  });
  if (candidates.length === 1) return candidates[0];
}
function library(name, pkg, src) {
  if (name.startsWith('llama_')) return 'llama.cpp';
  if (name.startsWith('ggml_')) return 'GGML';
  if (name.startsWith('mtmd_')) return 'MTMD';
  if (name.startsWith('std::')) return src.endsWith('.rs') ? 'Rust std' : 'C++ standard library';
  if (
    /^(memcmp|free|malloc|calloc|realloc|memcpy|memset|strlen|strncpy|strcmp|strstr|memmove|printf|snprintf|fopen|fclose|fread|fwrite|abort|assert|strcpy|qsort)$/.test(
      name,
    )
  )
    return 'C standard library';
  if (name === 'invoke' && pkg === '@tauri-apps/plugin-dialog') return '@tauri-apps/api/core';
  if (
    [
      'setTimeout',
      'console.warn',
      'Object.entries',
      'Array.isArray',
      'Object.create',
      'Promise.resolve',
    ].includes(name)
  )
    return 'ECMAScript';
  if (name.includes('->') || name.startsWith('.') || name.includes('.__TAURI')) return pkg + ' · dispatch';
  return pkg;
}
export function assemble({ files, branch, rev, snapshot }, load) {
  const fi = new Map(files.map((p, i) => [p, i]));
  const nodes = files.map((p, i) => [basename(p), i, 0, 0, 'file scope', '']);
  const edges = [],
    kinds = [],
    issues = [],
    foreign = {},
    sites = {},
    routes = {},
    external = new Map(),
    paths = [];
  function endpoint(pkg, name) {
    if (!pkg || !name) throw new Error('Invalid API endpoint ' + JSON.stringify([pkg, name]));
    const key = JSON.stringify([pkg, name]);
    if (!external.has(key)) {
      external.set(key, nodes.length);
      const kind = /^(indirect|ambiguous|unresolved|dynamic|unknown)$/i.test(pkg) ? 'unresolved' : 'API';
      nodes.push([name, -1, 0, 0, kind, pkg]);
    }
    return external.get(key);
  }
  function edge(from, to, line, kind) {
    if (!nodes[from] || !nodes[to] || !Number.isInteger(line) || line < 1)
      throw new Error('Invalid reference at ' + line);
    if (!kinds.includes(kind)) kinds.push(kind);
    edges.push([from, to, line, kinds.indexOf(kind)]);
  }
  for (const group of ['c', 'web', 'py', 'pwsh', 'extra', 'cs']) {
    const d = load(group),
      offset = nodes.length;
    for (const [p, start, end, name, kind] of d.defs) {
      if (!fi.has(p) || start < 1 || end < start || !name)
        throw new Error('Invalid definition ' + p + ' at ' + start);
      nodes.push([name, fi.get(p), start, end, kind, '']);
    }
    const id = (x) => (Array.isArray(x) ? endpoint(...x) : typeof x === 'string' ? fi.get(x) : offset + x);
    issues.push(...d.issues);
    for (const [i, file] of Object.entries(d.sites ?? {})) sites[edges.length + Number(i)] = fi.get(file);
    for (const [a, b, line, kind] of d.edges) edge(id(a), id(b), line, kind);
    for (const [src, line, path] of d.routes ?? []) paths.push([id(src), line, path]);
  }
  // The Windows bridges compile a sibling C# source from JavaScript. Match
  // the filename and PowerShell entry point without executing either script.
  for (const cs of files.filter((p) => p.endsWith('.cs'))) {
    const methods = new Map();
    nodes.forEach(([name, file, , , kind], id) => {
      if (file === fi.get(cs) && kind === 'method') methods.set(name, id);
    });
    for (const js of files.filter((p) => p.endsWith('.mjs') && dirname(p) === dirname(cs))) {
      const source = read(js);
      if (!source.includes('./' + basename(cs))) continue;
      for (const [row, line] of source.split('\n').entries()) {
        const call = line.match(/\[(\w+)\]::(\w+)\s*\(/);
        const target = call
          ? methods.get(call[1] + '.' + call[2])
          : line.includes('-OutputType ConsoleApplication')
            ? [...methods].find(([name]) => name.endsWith('.Main'))?.[1]
            : undefined;
        if (target == null) continue;
        let owner = fi.get(js);
        nodes.forEach(([, file, start, end], id) => {
          if (file === fi.get(js) && start && start <= row + 1 && end >= row + 1 && start >= nodes[owner][2])
            owner = id;
        });
        edge(owner, target, row + 1, 'dispatch');
      }
    }
  }
  const serverFile = 'backend/core/server.c';
  if (fi.has(serverFile)) {
    const source = read(serverFile),
      handlers = new Map();
    nodes.forEach(([name, i, start], id) => {
      if (start && files[i].startsWith('backend/core/server')) handlers.set(name, id);
    });
    for (const [from, line, raw] of paths) {
      const path = raw.replace(/^\/api\/v1/, '').split('?')[0];
      const route = path.match(/^\/(context|resources)\//)?.[0] ?? path;
      const dest = handlers.get(routeNames[route]) ?? handlers.get('nya_http_dispatch_request');
      if (dest == null || !source.includes('"' + route + '"')) continue;
      routes[edges.length] = raw;
      edge(from, dest, line, 'HTTP');
    }
  }
  // One level of library internals. Only use uniquely matched source bodies.
  const catalog = load('foreign');
  for (const i of [...external.values()]) {
    const [name, , , , , pkg] = nodes[i],
      rec = match(catalog, pkg, name);
    if (!rec) continue;
    foreign[i] = rec.slice(0, 3);
    for (const [called, line] of rec[3]) {
      const sub = library(called, pkg, rec[0]),
        dest = endpoint(sub, called);
      edge(i, dest, line, 'dependency');
      const body = match(catalog, sub, called);
      if (body) foreign[dest] = body.slice(0, 3);
    }
  }
  const raw = JSON.stringify({
    files: files.map(describe),
    nodes,
    edges,
    kinds,
    issues,
    foreign,
    sites,
    routes,
    branch,
    rev,
    snapshot,
  });
  const template = read(join(import.meta.dirname, 'template.html')),
    script = read(join(import.meta.dirname, 'atlas.js'));
  const iconPath = 'frontend/app-icon.svg',
    icon = existsSync(iconPath)
      ? readFileSync(iconPath)
      : Buffer.from('<svg xmlns="http://www.w3.org/2000/svg"/>');
  const version = createHash('sha256')
    .update(raw)
    .update(template)
    .update(script)
    .update(icon)
    .digest('hex')
    .slice(0, 16);
  const packed = gzipSync(raw, { level: 5 }).toString('base64');
  const html = template
    .replace('%%APP%%', () => script)
    .replace('%%PAYLOAD%%', packed)
    .replaceAll('%%VERSION%%', version)
    .replaceAll('%%ICON%%', 'data:image/svg+xml;base64,' + icon.toString('base64'));
  return { version, html, raw, count: nodes.filter((n) => n[2]).length, references: edges.length };
}
