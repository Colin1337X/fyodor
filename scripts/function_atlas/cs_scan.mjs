// Managed helpers called by the Node desktop client and console tests.
import { cell, field, graph, line, named, parser, read, txt, walk } from './syntax.mjs';

const methods = new Set([
  'method_declaration',
  'constructor_declaration',
  'destructor_declaration',
  'local_function_statement',
]);
const closures = new Set(['lambda_expression', 'anonymous_method_expression']);

function className(node) {
  for (let p = node.parent; p; p = p.parent) {
    if (/^(class|struct|record)_declaration$/.test(p.type)) return txt(field(p, 'name'));
  }
  return '';
}

function index(file, root, result) {
  if (root.hasError) result.issues.push([file, 'C# parser used syntax recovery.']);
  const definitions = new Map(),
    members = new Map(),
    native = new Map(),
    localTypes = new Set();
  for (const node of walk(root)) {
    if (/^(class|struct|record)_declaration$/.test(node.type)) localTypes.add(txt(field(node, 'name')));
    if (closures.has(node.type)) {
      const label =
        (node.type === 'lambda_expression' ? 'lambda' : 'delegate') +
        ' at ' +
        line(node) +
        '.' +
        (node.startPosition.column + 1);
      definitions.set(node.id, result.define(file, node, label, 'callback'));
    }
    if (!methods.has(node.type)) continue;
    const name = txt(field(node, 'name'));
    if (!name) continue;
    const cls = className(node);
    const fullName = cls ? cls + '.' + name : name;
    if (!field(node, 'body')) {
      const library = txt(node).match(/\bDllImport\s*\(\s*"([^"]+)"/)?.[1];
      if (library) {
        const pkg = /^(?:kernel32|gdi32|user32)(?:\.dll)?$/i.test(library) ? 'Windows API' : library;
        native.set(name, [pkg, name]);
      }
      continue;
    }
    const index = result.define(
      file,
      node,
      fullName,
      node.type === 'local_function_statement' ? 'function' : 'method',
    );
    definitions.set(node.id, index);
    for (const key of new Set([name, fullName])) cell(members, key).push(index);
  }
  for (const node of walk(root)) {
    const construct = node.type === 'object_creation_expression';
    if (!construct && node.type !== 'invocation_expression') continue;
    let from = file;
    for (let p = node.parent; p; p = p.parent) {
      if (definitions.has(p.id)) {
        from = definitions.get(p.id);
        break;
      }
    }
    const name = txt(field(node, construct ? 'type' : 'function')).replace(/^this\./, '');
    if (!name) continue;
    const ids = members.get(name);
    let dest, kind;
    if (ids?.length === 1) {
      dest = ids[0];
      kind = 'call';
    } else if (native.has(name)) {
      dest = native.get(name);
      kind = 'external';
    } else if (construct && localTypes.has(name)) {
      // No body for the default constructor.
      continue;
    } else if (ids || (!construct && !name.includes('.'))) {
      dest = [ids ? 'Ambiguous' : 'Indirect', name];
      kind = ids ? 'ambiguous' : 'indirect';
    } else {
      dest = ['.NET', name];
      kind = 'external';
    }
    result.add(from, dest, line(node), kind);
    for (const arg of named(field(node, 'arguments'))) {
      const expression = named(arg).at(-1);
      if (closures.has(expression?.type))
        result.add(dest, definitions.get(expression.id), line(arg), 'callback', file);
    }
  }
}

export async function scan(files) {
  const result = graph();
  const parse = await parser('c-sharp');
  for (const file of files) parse(read(file), (root) => index(file, root, result));
  return result;
}
