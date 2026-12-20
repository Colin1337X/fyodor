// Intra-module scopes, named imports, simple function value flow and desktop command bindings.
import { posix } from 'node:path';
import { read, parser, field, line, txt, named, graph, cell } from './syntax.mjs';
const js_standard = new Set(
  'Error RangeError TypeError SyntaxError ReferenceError Promise Boolean Number String Array Set WeakSet Map WeakMap BigInt Int32Array Uint32Array Uint8Array Uint8ClampedArray Uint16Array ArrayBuffer Symbol Object Math JSON Reflect RegExp Date parseInt parseFloat encodeURI encodeURIComponent decodeURIComponent decodeURI Infinity eval Intl'.split(
    ' ',
  ),
);
const js_web = new Set(
  'performance console navigator window document globalThis history location matchMedia URL URLSearchParams TextEncoder TextDecoder ReadableStream WebSocket AbortController Blob DOMException Headers FormData Option FileReader Request Response MutationObserver Event CustomEvent fetch requestAnimationFrame cancelAnimationFrame getComputedStyle localStorage sessionStorage crypto CSS clearTimeout setTimeout setInterval clearInterval structuredClone atob btoa'.split(
    ' ',
  ),
);
const member_standard = new Set(
  'map includes join forEach push test slice filter split repeat some replace trim get find has toFixed add set every toLocaleString startsWith at keys assign toUpperCase delete pop clear toLowerCase match catch exec padStart freeze flatMap replaceAll fill reduce unshift then toString sort endsWith values splice contains toISOString subarray shift toPrecision trimStart indexOf matchAll findLastIndex findIndex reverse toLocaleTimeString toLocaleDateString normalize'.split(
    ' ',
  ),
);
const member_web = new Set(
  'querySelector addEventListener querySelectorAll encode closest focus preventDefault createElement append setAttribute click insertAdjacentHTML abort remove digest setProperty showModal json decode writeText matches toggle setItem throwIfAborted replaceChildren getItem removeProperty text arrayBuffer getPropertyValue dispatchEvent removeEventListener observe toggleAttribute readAsText requestSubmit getReader read cancel releaseLock setSelectionRange prepend before after enqueue'.split(
    ' ',
  ),
);
const node_members = {
  listen: 'node:http',
  end: 'node:http',
  writeHead: 'node:http',
  write: 'node:http',
  setHeader: 'node:http',
  address: 'node:http',
  closeAllConnections: 'node:http',
  on: 'node:events',
  once: 'node:events',
  kill: 'node:child_process',
  isFile: 'node:fs',
  isDirectory: 'node:fs',
};
function peel(n) {
  while (n && ['parenthesized_expression', 'await_expression', 'generic_function'].includes(n.type))
    n = n.firstNamedChild;
  return n;
}
const lit = (n) =>
  ['string', 'template_string', 'string_literal'].includes(n?.type) &&
  !named(n).some((c) => c.type === 'template_substitution')
    ? n.text.slice(1, -1)
    : '';
const args = (n) => named(field(n, 'arguments'));
const callee = (n) => peel(field(n, 'function') || field(n, 'constructor'));
function path(node) {
  const n = peel(node);
  if (!n) return '';
  if (
    /^(identifier|shorthand_property_identifier(_pattern)?|this|property_identifier|self|type_identifier|field_identifier)$/.test(
      n.type,
    )
  )
    return n.text;
  if (['member_expression', 'subscript_expression', 'field_expression'].includes(n.type)) {
    const parent = path(field(n, 'object') || field(n, 'value')),
      k = txt(field(n, 'property') || field(n, 'field')) || lit(field(n, 'index'));
    if (parent && k) return parent + '.' + k;
  }
  return '';
}
const short = (n) =>
  txt(field(n, 'property') || field(n, 'field') || field(n, 'name')) ||
  lit(field(n, 'index')) ||
  path(n).split('.').at(-1);
function label(n) {
  let p = n?.parent;
  while (['parenthesized_expression', 'await_expression'].includes(p?.type)) p = p.parent;
  if (!p) return '';
  if (p.type === 'arguments' && path(callee(p.parent)) === 'Object.freeze') return label(p.parent);
  if (['variable_declarator', 'let_declaration'].includes(p.type))
    return path(field(p, 'name') || field(p, 'pattern'));
  if (['pair', 'field_definition'].includes(p.type)) {
    const k = field(p, 'key') || field(p, 'property');
    return [label(p.parent), lit(k) || txt(k)].filter(Boolean).join('.');
  }
  if (['assignment_expression', 'assignment_pattern', 'object_assignment_pattern'].includes(p.type))
    return path(field(p, 'left')) || short(field(p, 'left'));
  return '';
}
function callback(n) {
  const pos = line(n) + ':' + (1 + n.startPosition.column);
  let parent = n.parent;
  while (parent?.type === 'parenthesized_expression') parent = parent.parent;
  if (parent?.type === 'arguments') {
    const c = parent.parent;
    let name = short(callee(c)) || 'callback';
    const first = lit(args(c)[0]);
    if (first && ['test', 'addEventListener', 'on', 'once', 'describe'].includes(name))
      name += '(' + first.slice(0, 52) + (first.length > 52 ? '…' : '') + ')';
    return name + ' callback @' + pos;
  }
  return (parent?.type === 'call_expression' ? 'IIFE @' : 'closure @') + pos;
}
function rustApi(name) {
  const pkg = name.split('::')[0];
  return [
    ['serde_json', 'tauri', 'tauri_build', 'tauri_plugin_dialog', 'serde', 'url', 'rand'].includes(pkg)
      ? pkg
      : 'Rust std',
    name,
  ];
}
async function rust(files, out, pool) {
  const parse = await parser('rust');
  const defs = new Map(),
    calls = [],
    nodes = new Map(),
    commands = new Map(),
    serde = [];
  const { define, add } = out;
  function collect(n, file, owner) {
    const type = n.type;
    if (type === 'function_item' || type === 'closure_expression') {
      let name = txt(field(n, 'name')),
        display = name || label(n) || callback(n),
        kind = type === 'function_item' ? 'function' : 'closure';
      if (name)
        for (let p = n.parent; p; p = p.parent)
          if (p.type === 'impl_item') {
            display = txt(field(p, 'type')) + '::' + name;
            kind = 'method';
            break;
          }
      owner = define(file, n, display, kind);
      nodes.set(n.id, owner);
      if (name || label(n)) defs.set(file + ':' + (name || label(n)), owner);
      if (txt(n.previousNamedSibling) === '#[test]')
        add(['Rust std', 'test harness'], owner, line(n), 'callback', file);
    } else if (type === 'call_expression') calls.push([file, owner, n]);
    else if (type === 'attribute_item') {
      const m = n.text.match(/serde\s*\(\s*default\s*=\s*"(\w+)"/);
      if (m) serde.push([file, m[1], line(n)]);
    } else if (type === 'macro_invocation') {
      const m = txt(field(n, 'macro')),
        tree = named(n).find((x) => x.type === 'token_tree');
      add(owner, rustApi(m + '!'), line(n), 'external');
      if (m === 'tauri::generate_handler') {
        for (const a of named(tree)) if (a.type === 'identifier') commands.set(a.text, [file, line(a)]);
      } else if (
        tree &&
        /^(assert|assert_eq|assert_ne|format|panic|eprintln|println|matches)$/.test(m) &&
        /[|(]/.test(tree.text.slice(1))
      ) {
        let code = tree.text.slice(1, -1);
        if (m === 'matches') code = code.split(',')[0];
        parse(
          '\n'.repeat(line(tree) - 1) + 'fn __macro_ast(){ let _ = (' + code + ',); }',
          (root) => {
            const block = field(root.firstNamedChild, 'body');
            if (block) collect(block, file, owner);
            if (root.hasError)
              out.issues.push([file, 'Rust macro arguments partly opaque at line ' + line(n)]);
          },
          pool,
        );
      }
      return;
    }
    for (const child of named(n)) collect(child, file, owner);
  }
  for (const file of files)
    parse(
      read(file),
      (root) => {
        if (root.hasError) out.issues.push([file, 'Parser recovered one or more syntax errors.']);
        collect(root, file, file);
      },
      pool,
    );
  const tauri = new Map();
  for (const [name, [file, row]] of commands) {
    const id = defs.get(file + ':' + name);
    if (id !== undefined) {
      tauri.set(name, id);
      add(['tauri', 'generate_handler!'], id, row, 'callback', file);
    }
  }
  for (const [file, name, row] of serde) {
    const id = defs.get(file + ':' + name);
    if (id !== undefined) add(['serde', 'Deserialize::default'], id, row, 'callback', file);
  }
  for (const [file, owner, n] of calls) {
    const f = callee(n);
    if (!f) continue;
    const name = f.text,
      method = short(f);
    let target = nodes.get(f.id) ?? defs.get(file + ':' + name);
    if (f.type === 'field_expression') {
      const local = defs.get(file + ':' + method);
      if (out.defs[local]?.[4] === 'method') target = local;
      else if (
        /^(setup|build|invoke_handler|run|on_window_event|manage|plugin|app_handle|prevent_exit|prevent_close|path|try_state|state|app_data_dir|resource_dir|exit)$/.test(
          method,
        )
      )
        target = ['tauri', '.' + method];
      else if (/^(scheme|username|password|fragment|query|host_str)$/.test(method))
        target = ['tauri', 'Url.' + method];
      else if (method === 'get' && /(serde_json::|json!)/.test(name)) target = ['serde_json', 'Value.get'];
      else target = ['Rust std', '.' + method];
    }
    if (name === 'fyodor_desktop_lib::run') target = defs.get('frontend/src-tauri/src/lib.rs:run');
    if (target === undefined)
      target =
        f.type === 'identifier' && !/^[A-Z]/.test(name) && !['drop', 'todo'].includes(name)
          ? ['Indirect', name]
          : rustApi(name);
    add(
      owner,
      target,
      line(n),
      Number.isInteger(target) ? 'call' : target[0] === 'Indirect' ? 'indirect' : 'external',
    );
    for (const arg of args(n)) {
      const fn = peel(arg);
      if (!fn) continue;
      const id = nodes.get(fn.id) ?? (fn.type === 'identifier' ? defs.get(file + ':' + fn.text) : undefined);
      if (id !== undefined) add(target, id, line(arg), 'callback', file);
      else if (
        fn.type === 'scoped_identifier' &&
        /^(map_err|map|filter_map|map_while|filter|unwrap_or_else|or_else|and_then|ok_or_else|for_each|is_some_and)$/.test(
          method,
        )
      )
        add(owner, rustApi(fn.text), line(arg), 'callback');
    }
  }
  return tauri;
}
class Scope {
  constructor(up) {
    this.up = up;
    this.values = new Map();
  }
  declare(k) {
    if (k) cell(this.values, k, () => new Map());
  }
  put(k, val) {
    if (!k || k.length > 160) return false;
    this.declare(k);
    const set = this.values.get(k),
      id = JSON.stringify(val);
    if (set.has(id) || set.size >= 64) return false;
    set.set(id, val);
    return true;
  }
  where(k) {
    const obj = k.split('.')[0];
    for (let s = this; s; s = s.up) if (s.values.has(k) || s.values.has(obj)) return s;
  }
  get(k) {
    if (!k) return [];
    const s = this.where(k);
    if (!s) return [];
    const items = s.values.get(k);
    if (items?.size) return [...items.values()];
    const [obj, ...rest] = k.split('.');
    if (rest.length)
      return [...(s.values.get(obj)?.values() ?? [])]
        .filter(Array.isArray)
        .map(([p, n]) => [p, [n, ...rest].filter(Boolean).join('.')]);
    return [];
  }
}
function names(n, prefix = '') {
  if (!n) return [];
  if (n.type === 'pair_pattern') return names(field(n, 'value'), prefix + '.' + txt(field(n, 'key')));
  if (n.type === 'object_pattern')
    return named(n).flatMap((a) =>
      a.type === 'pair_pattern' ? names(a, prefix) : names(a, prefix + '.' + txt(field(a, 'left') || a)),
    );
  if (n.type === 'array_pattern') return named(n).flatMap((a, i) => names(a, prefix + '.' + i));
  if (n.type.endsWith('assignment_pattern')) return names(field(n, 'left'), prefix);
  return path(n) ? [[prefix, path(n)]] : [];
}
function unknown(f, s, file) {
  const name = path(f),
    method = short(f),
    obj = name.split('.')[0];
  if (obj && !s.where(obj)) {
    if (js_standard.has(obj)) return [['ECMAScript', name], 'external'];
    if (js_web.has(obj)) return [['Web APIs', name], 'external'];
    if (['process', 'Buffer'].includes(obj)) return [['Node.js', name], 'external'];
  }
  if (f.type === 'identifier') return [[s.where(name) ? 'Indirect' : 'Unresolved', name], 'indirect'];
  if (f.type === 'subscript_expression')
    return [['Indirect', (path(field(f, 'object')) || 'object') + '[dynamic]'], 'indirect'];
  if (['update', 'digest'].includes(method) && f.text.includes('createHash('))
    return [['node:crypto', 'Hash.' + method], 'external'];
  if (method === 'appendData' || ['dialog.close', 'socket.close', 'socket.send', 'c.close'].includes(name))
    return [['Web APIs', name], 'indirect'];
  if (['server.close', 'agentEndpoint.close'].includes(name)) return [['node:http', '.close'], 'indirect'];
  if (name === 'vite.close') return [['vite', 'server.close'], 'indirect'];
  if (member_standard.has(method)) return [['ECMAScript', '.' + method], 'indirect'];
  if (member_web.has(method)) return [['Web APIs', '.' + method], 'indirect'];
  if (file.endsWith('.mjs') && Object.hasOwn(node_members, method))
    return [[node_members[method], '.' + method], 'indirect'];
  return [['Indirect', name || (method ? '.' + method : 'computed callee')], 'indirect'];
}

export async function scan(files) {
  const out = graph(),
    { define, add, defs } = out,
    pool = [];
  const tauri = await rust(
    files.filter((f) => f.endsWith('.rs')),
    out,
    pool,
  );
  const parse = await parser('javascript'),
    mods = new Map(),
    ids = new Map(),
    params = new Map(),
    returns = new Map();
  const calls = [],
    imports = [],
    aliases = [],
    handlers = [],
    iterations = [],
    globals = new Scope();
  function imported(s, file, mod, local, remote) {
    s.declare(local);
    if (mod.startsWith('.')) imports.push([s, local, posix.join(posix.dirname(file), mod), remote]);
    else s.put(local, [mod, remote === 'default' ? local : remote === '*' ? '' : remote]);
  }
  function collect(n, s, file, owner) {
    const t = n.type;
    if (t === 'import_statement') {
      const pkg = lit(field(n, 'source')),
        clause = named(n).find((a) => a.type === 'import_clause');
      for (const a of named(clause)) {
        if (a.type === 'identifier') imported(s, file, pkg, a.text, 'default');
        else if (a.type === 'namespace_import') imported(s, file, pkg, a.firstNamedChild.text, '*');
        else
          for (const spec of named(a))
            imported(
              s,
              file,
              pkg,
              txt(field(spec, 'alias') || field(spec, 'name')),
              txt(field(spec, 'name')),
            );
      }
      return;
    }
    if (
      /^(function_declaration|function_expression|generator_function|generator_function_declaration|arrow_function|method_definition)$/.test(
        t,
      )
    ) {
      let name = txt(field(n, 'name'));
      const kind = t.endsWith('_declaration')
        ? 'function'
        : t === 'method_definition'
          ? 'method'
          : t === 'arrow_function'
            ? 'arrow'
            : 'closure';
      if (kind === 'method')
        name = [
          label(n.parent) || (n.parent.type === 'class_body' ? txt(field(n.parent.parent, 'name')) : ''),
          name,
        ]
          .filter(Boolean)
          .join('.');
      const display = name || label(n) || callback(n);
      owner = define(file, n, display, kind);
      ids.set(n.id, owner);
      if (['function', 'method'].includes(kind) && name) s.put(name, owner);
      if (n.parent?.type === 'export_statement' && n.parent.children.some((c) => c.type === 'default'))
        s.put('default', owner);
      s = new Scope(s);
      if (name && kind !== 'method') s.put(name, owner);
      const ps = field(n, 'parameters') ? named(field(n, 'parameters')) : [field(n, 'parameter')];
      for (const p of ps) for (const [, key] of names(p)) s.declare(key);
      params.set(owner, [s, ps]);
      const body = peel(field(n, 'body'));
      if (body?.type === 'object') cell(returns, owner).push([s, body]);
    } else if (/^(statement_block|catch_clause|for_statement|for_in_statement|switch_body)$/.test(t)) {
      s = new Scope(s);
      if (t === 'for_in_statement' && txt(field(n, 'operator')) === 'of')
        iterations.push([s, field(n, 'left'), s, field(n, 'right')]);
    } else if (t === 'return_statement') {
      const body = peel(n.firstNamedChild);
      if (body?.type === 'object') cell(returns, owner).push([s, body]);
    } else if (t === 'call_expression' || t === 'new_expression') {
      const f = callee(n);
      if (f) calls.push({ s, owner, file, n, f, k: path(f), av: args(n) });
    } else if (
      /^(variable_declarator|assignment_expression|object_assignment_pattern|assignment_pattern)$/.test(t)
    ) {
      const left = field(n, 'name') || field(n, 'left'),
        right = peel(field(n, 'value') || field(n, 'right'));
      if (t === 'variable_declarator') for (const [, key] of names(left)) s.declare(key);
      if (right) {
        const pkg =
          right.type === 'call_expression' && callee(right)?.type === 'import' && lit(args(right)[0]);
        if (pkg) {
          for (const [prefix, key] of names(left)) imported(s, file, pkg, key, prefix.slice(1) || '*');
        } else if (
          t === 'assignment_expression' &&
          left?.type === 'member_expression' &&
          short(left).startsWith('on')
        )
          handlers.push([s, left, right, file]);
        else aliases.push([path(left).startsWith('window.') ? globals : s, left, s, right]);
      }
    }
    for (const a of named(n)) collect(a, s, file, owner);
  }
  for (const file of files)
    if (!file.endsWith('.rs')) {
      const mod = new Scope(globals);
      mods.set(file, mod);
      parse(
        read(file),
        (root) => {
          if (root.hasError) out.issues.push([file, 'Parser recovered one or more syntax errors.']);
          collect(root, mod, file, file);
        },
        pool,
      );
    }
  function bundle(s, n, depth = 0) {
    n = peel(n);
    if (!n || depth > 10) return [];
    if (ids.has(n.id)) return [['', ids.get(n.id)]];
    if (n.type === 'call_expression' && path(callee(n)) === 'Object.freeze')
      return bundle(s, args(n)[0], depth + 1);
    if (n.type === 'object' || n.type === 'array') {
      return named(n).flatMap((a, i) => {
        const key = field(a, 'key') || field(a, 'name') || a;
        const prefix =
          n.type === 'array' ? '.' + i : a.type === 'spread_element' ? '' : '.' + (lit(key) || txt(key));
        return bundle(
          s,
          field(a, 'value') || (a.type === 'spread_element' ? a.firstNamedChild : a),
          depth + 1,
        ).map(([k, v]) => [prefix + k, v]);
      });
    }
    if (
      n.type === 'ternary_expression' ||
      (n.type === 'binary_expression' && ['||', '&&', '??'].includes(txt(field(n, 'operator'))))
    ) {
      return named(n)
        .slice(-2)
        .flatMap((a) => bundle(s, a, depth + 1));
    }
    const key = path(n);
    if (!key) return [];
    const values = s.get(key).map((v) => ['', v]);
    const holder = s.where(key);
    if (holder)
      for (const [name, entries] of holder.values) {
        if (name.startsWith(key + '.'))
          for (const v of entries.values()) values.push([name.slice(key.length), v]);
      }
    return values;
  }
  function targets(s, f) {
    if (ids.has(f.id)) return [ids.get(f.id)];
    if (f.type === 'subscript_expression' && !path(f))
      return bundle(s, field(f, 'object'))
        .filter(([key]) => key.startsWith('.'))
        .map(([, val]) => val);
    if (['ternary_expression', 'binary_expression'].includes(f.type))
      return bundle(s, f)
        .filter(([key]) => !key)
        .map(([, val]) => val);
    return s.get(path(f));
  }
  for (const { s, f, av } of calls) {
    if (
      f.type === 'member_expression' &&
      ['map', 'filter', 'forEach', 'some', 'every', 'find'].includes(short(f))
    ) {
      const callback = params.get(ids.get(peel(av[0])?.id));
      if (callback?.[1][0]) iterations.push([callback[0], callback[1][0], s, field(f, 'object')]);
    }
  }
  // Propagate named imports, callbacks, destructured arguments and object-returning factories.
  for (let pass = 0; pass < 8; pass++) {
    let changed = 0;
    function apply(s, lhs, values) {
      if (!values.length) return;
      for (const [prefix, key] of names(lhs))
        for (const [suffix, v] of values) {
          if (suffix === prefix || suffix.startsWith(prefix + '.'))
            changed += s.put(key + suffix.slice(prefix.length), v);
        }
    }
    for (const [s, left, source, right] of iterations) {
      if (right?.type === 'array') for (const item of named(right)) apply(s, left, bundle(source, item));
      else
        apply(
          s,
          left,
          bundle(source, right)
            .filter(([k]) => /^\.\d+/.test(k))
            .map(([k, v]) => [k.replace(/^\.\d+/, ''), v]),
        );
    }
    for (const [s, left, source, right] of aliases) {
      apply(s, left, bundle(source, right));
      if (right.type === 'call_expression') {
        for (const id of source.get(path(callee(right))))
          for (const [sub, obj] of returns.get(id) ?? []) apply(s, left, bundle(sub, obj));
      }
    }
    for (const [s, alias, file, name] of imports) {
      const mod = mods.get(file);
      if (!mod) continue;
      for (const [k, vs] of mod.values)
        if (name === '*' || k === name || k.startsWith(name + '.')) {
          for (const v of vs.values())
            changed += s.put(alias + (name === '*' ? '.' + k : k.slice(name.length)), v);
        }
    }
    for (const { s, k, av, f } of calls) {
      for (const id of ids.has(f.id) ? [ids.get(f.id)] : s.get(k)) {
        const entry = params.get(id);
        if (!entry) continue;
        const [dest, ps] = entry;
        for (let j = 0; j < Math.min(av.length, ps.length); j++) {
          if (
            ['object', 'identifier', 'arrow_function', 'member_expression', 'function_expression'].includes(
              av[j].type,
            )
          )
            apply(dest, ps[j], bundle(s, av[j]));
        }
      }
    }
    if (!changed) break;
  }
  for (const { s, k, av, f, file, owner, n } of calls) {
    const first = lit(av[0]),
      row = line(n),
      method = short(f);
    if (f.type === 'import') {
      if (first && !first.startsWith('.')) add(owner, [first, 'import()'], row, 'external');
      continue;
    }
    if (k === 'await' || (file === 'frontend/src/platform.js' && f.text === 'api[kind]')) continue;
    const hits = [...new Map(targets(s, f).map((v) => [JSON.stringify(v), v])).values()];
    let kind;
    if (!hits.length) {
      const [unknownTarget, type] = unknown(f, s, file);
      hits.push(unknownTarget);
      kind = type;
    } else kind = hits.length > 1 ? 'ambiguous' : Number.isInteger(hits[0]) ? 'call' : 'external';
    for (const target of hits) {
      add(owner, target, row, kind);
      const match = defs[target];
      if (
        match?.[0] === 'frontend/src/api.js' &&
        ['request', 'post'].includes(match[3]) &&
        first.startsWith('/api/')
      )
        out.routes.push([owner, row, first]);
      if (match?.[0] === 'frontend/src/platform.js' && match[3] === 'dialog' && av[0]) {
        for (const v of av[0].type === 'ternary_expression' ? named(av[0]).slice(-2) : [av[0]])
          if (['open', 'save'].includes(lit(v)))
            add(owner, ['@tauri-apps/plugin-dialog', lit(v)], row, 'dispatch');
      }
      if (
        tauri.has(first) &&
        (match?.[3] === 'invokeDesktop' || (target[0] === '@tauri-apps/api/core' && target[1] === 'invoke'))
      )
        add(owner, tauri.get(first), row, 'dispatch');
      if (!Array.isArray(target)) continue;
      for (const a of av) {
        const sub = peel(a);
        if (!sub) continue;
        if (ids.has(sub.id)) add(target, ids.get(sub.id), line(a), 'callback', file);
        else if (
          /^(addEventListener|MutationObserver|setInterval|setTimeout|requestAnimationFrame|map|flatMap|filter|some|every|forEach|find|findIndex|sort|reduce|then|catch|on|once|replace|replaceAll|test|createServer)$/.test(
            method,
          )
        ) {
          for (const id of s.get(path(sub)))
            if (Number.isInteger(id)) add(target, id, line(a), 'callback', file);
        }
      }
    }
  }
  for (const [s, left, right, file] of handlers)
    for (const t of targets(s, right))
      if (Number.isInteger(t)) add(['Web APIs', '.' + short(left)], t, line(left), 'callback', file);
  const inbound = new Set(out.edges.map((e) => e[1]));
  for (const { owner, av } of calls)
    for (const a of av) {
      const id = ids.get(peel(a)?.id);
      if (id !== undefined && !inbound.has(id)) add(owner, id, line(a), 'callback');
    }
  for (const tree of pool) tree.delete();
  return out;
}
