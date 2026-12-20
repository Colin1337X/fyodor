// Text-only analysis of historical scripts, including aliases and ctypes loader bindings.
import { posix as path } from 'node:path';
import { parser, graph, read, txt, field, named, line, end, cell } from './syntax.mjs';
const returns = {
  'builtins.open': 'io.IOBase',
  'pathlib.Path.open': 'io.IOBase',
  'builtins.sorted': 'builtins.list',
  'builtins.repr': 'builtins.str',
  'builtins.chr': 'builtins.str',
  'builtins.input': 'builtins.str',
  'pathlib.Path.read_bytes': 'builtins.bytes',
  'pathlib.Path.read_text': 'builtins.str',
  'pathlib.Path.cwd': 'pathlib.Path',
  'pathlib.Path.home': 'pathlib.Path',
  'os.getcwd': 'builtins.str',
  'subprocess.run': 'subprocess.CompletedProcess',
  'subprocess.check_output': 'builtins.bytes',
  'hashlib.file_digest': 'hashlib.HASH',
  're.compile': 're.Pattern',
  're.findall': 'builtins.list',
  're.search': 're.Match',
  're.match': 're.Match',
  're.fullmatch': 're.Match',
  'argparse.ArgumentParser.parse_args': 'argparse.Namespace',
  'datetime.datetime.now': 'datetime.datetime',
  'argparse.ArgumentParser.add_subparsers': 'argparse._SubParsersAction',
  'argparse._SubParsersAction.add_parser': 'argparse.ArgumentParser',
  'datetime.datetime.utcnow': 'datetime.datetime',
  'datetime.datetime.fromtimestamp': 'datetime.datetime',
  'tempfile.TemporaryDirectory': 'builtins.str',
  'tempfile.NamedTemporaryFile': 'io.IOBase',
  'xml.etree.ElementTree.fromstring': 'xml.etree.ElementTree.Element',
  'xml.etree.ElementTree.parse': 'xml.etree.ElementTree.ElementTree',
  'io.IOBase.read_bytes': 'builtins.bytes',
  'io.IOBase.read_text': 'builtins.str',
  'io.IOBase.readlines': 'builtins.list',
  'urllib.request.urlopen': 'http.client.HTTPResponse',
  'http.client.HTTPConnection.getresponse': 'http.client.HTTPResponse',
  'http.client.HTTPResponse.read': 'builtins.bytes',
  'builtins.str.encode': 'builtins.bytes',
  'builtins.bytes.decode': 'builtins.str',
  'json.dumps': 'builtins.str',
  're.sub': 'builtins.str',
  're.subn': 'builtins.tuple',
  'collections.namedtuple': 'builtins.tuple',
  'builtins.memoryview.cast': 'builtins.memoryview',
  'struct.pack': 'builtins.bytes',
  'struct.unpack': 'builtins.tuple',
  'array.array.tobytes': 'builtins.bytes',
  'array.array.tolist': 'builtins.list',
};
for (const method of 'resolve absolute expanduser with_name with_suffix relative_to joinpath rename replace'.split(
  ' ',
))
  returns['pathlib.Path.' + method] = 'pathlib.Path';
for (const fn of 'md5 sha1 sha256 sha384 sha512 blake2b blake2s new'.split(' '))
  returns['hashlib.' + fn] = 'hashlib.HASH';
returns['hashlib.HASH.digest'] = 'builtins.bytes';
returns['hashlib.HASH.hexdigest'] = 'builtins.str';
for (const cls of ['str', 'bytes']) {
  for (const method of 'lower upper strip lstrip rstrip join format replace removeprefix removesuffix casefold'.split(
    ' ',
  ))
    returns['builtins.' + cls + '.' + method] = 'builtins.' + cls;
  for (const method of ['split', 'splitlines', 'rsplit'])
    returns['builtins.' + cls + '.' + method] = 'builtins.list';
}
for (const type of ['dict', 'set', 'list']) returns['builtins.' + type + '.copy'] = 'builtins.' + type;
const builtins = new Set(
  'abs aiter all any anext ascii bin bool breakpoint bytearray bytes callable chr classmethod compile complex delattr dict dir divmod enumerate eval exec filter float format frozenset getattr globals hasattr hash help hex id input int isinstance issubclass iter len list locals map max memoryview min next object oct open ord pow print property range repr reversed round set setattr slice sorted staticmethod str sum super tuple type vars zip __import__ Exception RuntimeError ValueError LookupError KeyError SystemExit TypeError NotImplementedError OSError AssertionError FileNotFoundError TimeoutError PermissionError AttributeError StopIteration KeyboardInterrupt IndexError EOFError BufferError ImportError OverflowError InterruptedError ChildProcessError BaseException'.split(
    ' ',
  ),
);
function native(name, lib) {
  const pkg = /^nvrtc/.test(name)
    ? 'NVRTC'
    : /^cu[A-Z]/.test(name)
      ? 'CUDA Driver'
      : /^cublas/.test(name)
        ? 'cuBLAS'
        : /^cuda/.test(name)
          ? 'CUDA Runtime'
          : /^Pdh/.test(name)
            ? 'Windows PDH'
            : /^(kernel32|user32|ntdll|gdi32|advapi32|psapi|shell32|comdlg32|ole32|dwmapi)$/.test(lib)
              ? 'Win32'
              : lib;
  if (pkg && /^[\w .-]{1,50}$/.test(pkg)) return [pkg, name];
}
function external(sym) {
  return sym.startsWith('builtins.') ? ['Python builtins', sym.slice(9)] : [sym.split('.')[0], sym];
}
const literal = (n) => (n?.type === 'string' ? n.text.slice(1, -1) : null);
const query =
  '(class_definition) @class (function_definition) @function (lambda) @lambda (call) @call (import_statement) @import (import_from_statement) @from (assignment) @assign (named_expression) @assign (with_item) @with (for_statement) @for (for_in_clause) @for';
export async function scan(files) {
  const parse = await parser('python', query),
    out = graph(),
    { defs, add } = out;
  const byStem = new Map(),
    symbols = new Map(),
    cross = [];
  for (const f of files) cell(byStem, path.parse(f).name).push(f);
  const exports = new Map(),
    sources = new Map(files.map((f) => [f, read(f)])),
    visited = new Set(),
    order = [];
  function visit(p) {
    if (visited.has(p)) return;
    visited.add(p);
    for (const [, stem] of sources.get(p).matchAll(/^\s*(?:from|import)\s+(\w+)/gm)) {
      const sibling = path.join(path.dirname(p), stem + '.py');
      if (sources.has(sibling)) visit(sibling);
    }
    order.push(p);
  }
  files.forEach(visit);
  for (const file of order)
    parse(sources.get(file), (root, items) => {
      const module = { owner: file, prefix: '', bindings: new Map(), stop: Infinity };
      const scopes = [module],
        calls = [],
        lambdas = new Map(),
        decorators = [];
      const bind = (s, k, val, at = 0) => cell(s.bindings, k).push({ at, val });
      function imported(name) {
        const stem = name.split('.').at(-1),
          paths = byStem.get(stem) || [];
        const other =
          paths.find((p) => path.dirname(p) === path.dirname(file)) || (paths.length === 1 && paths[0]);
        return other ? { module: other } : name;
      }
      for (const { name: kind, node: n } of items) {
        while (scopes.at(-1).stop <= n.startIndex) scopes.pop();
        const s = scopes.at(-1);
        if (kind === 'class' || kind === 'function' || kind === 'lambda') {
          const lambda = kind === 'lambda',
            cls = kind === 'class';
          const key = lambda
            ? (n.parent?.type === 'assignment' && field(n.parent, 'left')?.type === 'identifier'
                ? txt(field(n.parent, 'left'))
                : '') || '<lambda L' + line(n) + ':' + (n.startPosition.column + 1) + '>'
            : txt(field(n, 'name'));
          const sym = s.prefix + key;
          const sub = {
            parent: s,
            owner: s.owner,
            prefix: sym + '.',
            bindings: new Map(),
            stop: n.endIndex,
            cls,
          };
          if (cls) {
            sub.bases = named(field(n, 'superclasses')).map((x) => x.text);
            bind(s, key, sub, n.startIndex);
          } else {
            const type = lambda
              ? 'lambda'
              : (n.firstChild?.type === 'async' ? 'async ' : '') + (s.cls ? 'method' : 'function');
            const id = (sub.owner = out.define(file, n, sym, type));
            symbols.set(file + ':' + sym, id);
            if (lambda) lambdas.set(n.id, id);
            else bind(s, key, id, n.startIndex);
            for (const arg of named(field(n, 'parameters'))) {
              const param =
                txt(field(arg, 'name')) || (arg.type === 'identifier' ? arg.text : txt(arg.firstNamedChild));
              const value =
                s.cls && ['self', 'cls'].includes(param)
                  ? s
                  : field(arg, 'type')
                    ? { expr: field(arg, 'type'), scope: s }
                    : null;
              bind(sub, param, value);
            }
            if (s.cls)
              for (const base of s.bases) {
                let src;
                if (/(^|\.)TestCase$/.test(base) && /^(test|setUp|tearDown|runTest)/.test(key))
                  src = 'unittest.TestCase.run';
                if (
                  base.endsWith('BaseHTTPRequestHandler') &&
                  /^(do_|handle$|log_message$|handle_one_request$)/.test(key)
                )
                  src = 'http.server.BaseHTTPRequestHandler.handle';
                if (base.endsWith('HTTPRedirectHandler') && key === 'redirect_request')
                  src = 'urllib.request.HTTPRedirectHandler.http_error_302';
                if (src) add(external(src), id, line(n), 'callback');
              }
            if (n.parent?.type === 'decorated_definition')
              for (const d of named(n.parent)) {
                if (d.type === 'decorator' && d.firstNamedChild?.type !== 'call')
                  decorators.push([s, d.firstNamedChild, id]);
              }
          }
          scopes.push(sub);
        } else if (kind === 'import' || kind === 'from') {
          const mod = field(n, 'module_name');
          for (const child of named(n)) {
            if (child.id === mod?.id) continue;
            const name = txt(field(child, 'name')) || child.text;
            const alias = txt(field(child, 'alias')) || (mod ? name : name.split('.')[0]);
            const pkg = imported(mod?.text || (!field(child, 'alias') ? alias : name));
            if (name === '*' && pkg.module) {
              for (const [key, v] of exports.get(pkg.module) ?? []) bind(s, key, v, n.startIndex);
            } else bind(s, alias, mod ? attr(pkg, name) : pkg, n.startIndex);
          }
        } else if (kind === 'assign' || kind === 'for') {
          const left = field(n, 'left') || field(n, 'name'),
            right = field(n, 'right') || field(n, 'value');
          const value = { expr: right, scope: s, item: kind === 'for' };
          if (left?.type === 'identifier') bind(s, left.text, value, right?.endIndex ?? n.endIndex);
          else if (left?.type === 'attribute' && s.parent?.cls && txt(field(left, 'object')) === 'self')
            bind(s.parent, txt(field(left, 'attribute')), value);
          else for (const l of named(left)) if (l.type === 'identifier') bind(s, l.text, null, n.endIndex);
        } else if (kind === 'with') {
          const as = field(n, 'value');
          if (as?.type === 'as_pattern')
            bind(s, txt(field(as, 'alias')), { scope: s, expr: as.firstNamedChild }, n.endIndex);
        } else if (kind === 'call') calls.push([s, n]);
      }
      if (root.hasError) out.issues.push([file, 'Recovered a Python syntax error.']);
      function attr(base, key, d = 0) {
        if (d > 18 || base == null) return;
        if (base.module)
          return (
            exports.get(base.module)?.get(key) ?? {
              module: base.module,
              key: base.key ? base.key + '.' + key : key,
            }
          );
        if (base.cls) {
          const found = base.bindings.get(key)?.at(-1);
          if (found) return value(found.val, d + 1);
          if (
            base.bases.some((b) => b.endsWith('TestCase')) &&
            /^(assert|fail|skip|subTest|addCleanup|enterContext|countEqual)/.test(key)
          )
            return 'unittest.TestCase.' + key;
          for (const b of base.bases) {
            const parent = base.parent.bindings.get(b)?.at(-1)?.val;
            if (parent?.cls) return attr(parent, key, d + 1);
          }
        }
        if (base.lib !== undefined) return native(key, base.lib);
        if (base.spec && key === 'loader') return 'importlib.abc.Loader';
        if (typeof base !== 'string' || base === 'argparse.Namespace') return;
        if (/^ctypes\.(windll|cdll|oledll)$/.test(base)) return { lib: key };
        if (/^ctypes\./.test(base) && ['value', 'contents'].includes(key)) return;
        if (base === 'pathlib.Path') {
          if (['parent', 'parents'].includes(key)) return base;
          if (['name', 'suffix', 'stem', 'anchor', 'drive', 'root'].includes(key)) return 'builtins.str';
        }
        return base + '.' + key;
      }
      function value(v, d) {
        if (!v?.expr) return v;
        if (!Object.hasOwn(v, 'cached')) {
          v.cached = null;
          const r = resolve(v.scope, v.expr, d + 1);
          v.cached = v.item ? (/^pathlib\.Path\.(iterdir|glob|rglob)$/.test(r) ? 'pathlib.Path' : null) : r;
        }
        return v.cached;
      }
      function resolve(scope, n, d = 0) {
        if (!n || d > 24) return;
        const sub = (a) => resolve(scope, a, d + 1);
        switch (n.type) {
          case 'identifier': {
            const k = n.text;
            for (let s = scope; s; s = s.parent) {
              const found = s.bindings.get(k)?.findLast((b) => s !== scope || b.at <= n.startIndex);
              if (found) return value(found.val, d + 1);
            }
            return builtins.has(k) ? 'builtins.' + k : undefined;
          }
          case 'attribute':
            return attr(sub(field(n, 'object')), txt(field(n, 'attribute')), d + 1);
          case 'parenthesized_expression':
          case 'type':
            return sub(n.firstNamedChild);
          case 'string':
          case 'concatenated_string':
            return /^b['"]/.test(n.text) ? 'builtins.bytes' : 'builtins.str';
          case 'list':
          case 'list_comprehension':
            return 'builtins.list';
          case 'dictionary':
          case 'dictionary_comprehension':
            return 'builtins.dict';
          case 'tuple':
            return 'builtins.tuple';
          case 'set':
          case 'set_comprehension':
            return 'builtins.set';
          case 'lambda':
            return lambdas.get(n.id);
          case 'binary_operator':
            return sub(field(n, 'left'));
          case 'subscript': {
            const v = field(n, 'value');
            if (field(n, 'subscript')?.type === 'slice' || v?.text.endsWith('.parents')) return sub(v);
            break;
          }
          case 'call': {
            const f = field(n, 'function'),
              fn = sub(f),
              args = named(field(n, 'arguments'));
            if (fn?.cls) return fn;
            if (/^(bind|_bind)$/.test(txt(f))) {
              const key = literal(args[0]) || literal(args[1]);
              if (key) return native(key, sub(args[0])?.lib);
            }
            if (typeof fn !== 'string') return;
            if (fn === 'builtins.getattr' && literal(args[1]))
              return attr(sub(args[0]), literal(args[1]), d + 1);
            if (fn === 'importlib.util.spec_from_file_location') {
              const name = txt(args[1]).match(/(\w+)\.py/);
              if (name) return { spec: imported(name[1]) };
            }
            if (fn === 'importlib.util.module_from_spec') return sub(args[0])?.spec;
            if (/^ctypes\.(CDLL|WinDLL|OleDLL|PyDLL)$/.test(fn))
              return { lib: literal(args[0])?.replace(/\.dll$/i, '') || '' };
            if (/^ctypes\.(CFUNCTYPE|WINFUNCTYPE)$/.test(fn)) return fn + '.__call__';
            if (returns[fn]) return returns[fn];
            if (
              /^(builtins\.(str|bytes|list|dict|set|tuple|memoryview)|array\.array|pathlib\.Path\.(iterdir|r?glob))$/.test(
                fn,
              ) ||
              /\.[A-Z]\w*$/.test(fn)
            )
              return fn;
            break;
          }
        }
      }
      function record(scope, n, decorated) {
        const fn = decorated == null ? field(n, 'function') : n;
        let target = resolve(scope, fn);
        if (target?.cls) target = attr(target, '__init__') ?? attr(target, '__new__');
        if (target?.module) {
          cross.push([out.edges.length, target]);
          target = ['Indirect', txt(fn)];
        } else if (typeof target === 'string') target = external(target);
        else if (!Number.isInteger(target) && !Array.isArray(target)) {
          const label = txt(fn)
            .replace(/\([^()]*\)/g, '()')
            .replace(/\[[^\]]*\]/g, '[…]');
          target = [
            'Indirect',
            label.match(/(?:\w+(?:\(\))?\.)?\w+(?:\(\)|\[…\])?$/)?.[0] || 'computed callable',
          ];
        }
        const type = Number.isInteger(target) ? 'call' : target[0] === 'Indirect' ? 'indirect' : 'external';
        add(scope.owner, target, line(n), type);
        if (type !== 'external') return;
        const name = target[1];
        if (decorated != null && !['staticmethod', 'classmethod', 'property'].includes(name))
          add(target, decorated, line(n), 'callback');
        const argumentsList = named(field(n, 'arguments'));
        for (const [i, arg] of argumentsList.entries()) {
          const keyword = txt(field(arg, 'name'));
          const allowed =
            (i === 0 &&
              /(^|\.)(map|filter|iter|reduce|partial|register|contextmanager|staticmethod|classmethod|property|__call__|submit|callback|addCleanup|add_done_callback|start_new_thread|cmp_to_key|closing|Pattern.subn?)$/.test(
                name,
              )) ||
            (i === 1 &&
              /(^|\.)(signal|setitimer|Timer|Thread|assertRaises|assertWarns|re.subn?)$/.test(name)) ||
            /^(target|key|callback|side_effect|converter|onerror|object_hook|parse_float|parse_int|initializer|object_pairs_hook|parse_constant)$/.test(
              keyword,
            ) ||
            (keyword === 'type' && name.startsWith('argparse.')) ||
            (keyword === 'default' && name.startsWith('json.'));
          if (!allowed) continue;
          const ref = resolve(scope, field(arg, 'value') || arg);
          if (Number.isInteger(ref)) add(target, ref, line(arg), 'callback', file);
        }
      }
      for (const entry of calls) record(...entry);
      for (const entry of decorators) record(...entry);
      const exposed = new Map();
      for (const [k, v] of module.bindings) {
        const ref = value(v.at(-1).val, 0);
        if (ref !== undefined && !ref?.cls) exposed.set(k, ref);
      }
      exports.set(file, exposed);
    });
  for (const [j, t] of cross) {
    const id = symbols.get(t.module + ':' + t.key) ?? symbols.get(t.module + ':' + t.key + '.__init__');
    if (id !== undefined) {
      out.edges[j][1] = id;
      out.edges[j][3] = 'call';
    }
  }
  return out;
}
