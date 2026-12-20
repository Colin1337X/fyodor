// Index immediate calls in locally available library entry points. Only read known source roots.
import { execFileSync } from 'node:child_process';
import { existsSync, readdirSync, statSync } from 'node:fs';
import { homedir } from 'node:os';
import { join, extname } from 'node:path';
import { parser, read, walk, field, txt, line, end } from './syntax.mjs';

function metadata(path) {
  try {
    return JSON.parse(read(path));
  } catch {
    return {};
  }
}
function list(folder, recursive = false) {
  return existsSync(folder) ? readdirSync(folder, { recursive }).sort() : [];
}
export function inputs() {
  const config = process.env.FYODOR_INTEGRATION_CONFIG || 'E:/fyodor-run/integration.json';
  const root = process.env.FYODOR_LLAMA_SRC ?? metadata(config).control;
  const sources = [];
  if (typeof root === 'string' && root && existsSync(root)) {
    let rev = 'local';
    if (existsSync(join(root, '.git')))
      try {
        rev = execFileSync('git', ['-C', root, 'rev-parse', '--short=9', 'HEAD'], {
          encoding: 'utf8',
          windowsHide: true,
        }).trim();
      } catch {}
    for (const [folder, pkg] of [
      ['src', 'llama.cpp'],
      ['ggml/src', 'GGML'],
      ['ggml/src/ggml-cpu', 'GGML'],
      ['tools/mtmd', 'MTMD'],
    ]) {
      for (const file of list(join(root, folder)))
        if (/\.(c|cpp)$/.test(file)) {
          sources.push([pkg, join(root, folder, file), 'llama.cpp@' + rev + '/' + folder + '/' + file]);
        }
    }
  }
  for (const [pkg, sub] of [
    ['@tauri-apps/api', 'core.js'],
    ['@tauri-apps/plugin-dialog', 'dist-js/index.js'],
  ]) {
    const dir = join('frontend/node_modules', pkg);
    if (existsSync(join(dir, sub)))
      sources.push([
        pkg,
        join(dir, sub),
        pkg + '@' + (metadata(join(dir, 'package.json')).version || 'local') + '/' + sub,
      ]);
  }
  const lock = 'frontend/src-tauri/Cargo.lock',
    registry = join(process.env.CARGO_HOME || join(homedir(), '.cargo'), 'registry/src');
  const bases = list(registry);
  if (existsSync(lock))
    for (const [, name, version] of read(lock).matchAll(
      /^name = "(serde_json|tauri-build|tauri-plugin-dialog|tauri|serde)"\s+version = "([\w.+-]+)"/gm,
    )) {
      const dir = bases.map((b) => join(registry, b, name + '-' + version, 'src')).find((p) => existsSync(p));
      if (!dir) continue;
      for (const file of list(dir, true)) {
        const rel = file.replaceAll('\\', '/');
        if (!rel.endsWith('.rs') || /(^|\/)tests?\//.test(rel)) continue;
        sources.push([name.replaceAll('-', '_'), join(dir, file), name + '@' + version + '/src/' + rel]);
      }
    }
  return sources.filter(([, path]) => statSync(path).isFile());
}
const funcs = ['function_definition', 'function_item', 'function_declaration', 'method_definition'];
function calls(body) {
  const items = [];
  for (const n of walk(body, funcs)) {
    if (n.type !== 'call_expression') continue;
    let f = field(n, 'function');
    if (f?.type === 'generic_function') f = field(f, 'function');
    let name = txt(f).replace(/\s+/g, '');
    if (
      !name ||
      /^(reinterpret_cast|static_cast|const_cast|dynamic_cast|assert|GGML_ASSERT|GGML_UNUSED|LLAMA_LOG_)/.test(
        name,
      )
    )
      continue;
    if (
      ['field_expression', 'member_expression'].includes(f.type) &&
      (name.length > 60 || name.includes('('))
    )
      name = '.' + txt(field(f, 'field') || field(f, 'property'));
    if (!/^[a-zA-Z_.$][a-zA-Z0-9_:.>$-]{0,108}$/.test(name) || (!/[a-z]/.test(name) && name.includes('_')))
      continue;
    items.push([name, line(n)]);
  }
  return items;
}
export async function scan(sources) {
  const result = Object.create(null);
  const parsers = new Map();
  for (const [pkg, file, rel] of sources) {
    const lang = { '.js': 'javascript', '.rs': 'rust', '.c': 'c', '.cpp': 'cpp' }[extname(file)];
    if (!parsers.has(lang)) parsers.set(lang, await parser(lang));
    parsers.get(lang)(read(file), (root) => {
      // serde_json exports free functions whose names also occur on its impls.
      const skip = pkg === 'serde_json' ? [...funcs, 'impl_item', 'trait_item'] : funcs;
      for (const n of walk(root, skip)) {
        if (!funcs.includes(n.type)) continue;
        const body = field(n, 'body');
        if (!body) continue;
        let name = txt(field(n, 'name'));
        if (lang === 'c' || lang === 'cpp') {
          let d = field(n, 'declarator');
          while (field(d, 'declarator')) d = field(d, 'declarator');
          name = txt(d);
          if (!/^(llama|mtmd|ggml)_\w+$/.test(name)) continue;
        }
        if (!name) continue;
        const table = (result[pkg] ??= Object.create(null));
        (table[name] ??= []).push([rel, line(n), end(n), calls(body)]);
      }
    });
  }
  return result;
}
