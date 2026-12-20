// Parse source as text. The published grammar packages ship ready-to-use WASM.
import { Parser, Language, Query } from 'web-tree-sitter';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

export const read = (file) =>
  readFileSync(file, 'utf8')
    .replace(/^\uFEFF/, '')
    .replace(/\r\n?/g, '\n');
export const field = (node, key) => node?.childForFieldName(key);
export const named = (node) =>
  node?.namedChildren.filter((n) => !['comment', 'line_comment', 'block_comment'].includes(n.type)) || [];
export const txt = (node) => node?.text ?? '';
export const line = (node) => node.startPosition.row + 1;
export const end = (node) => node.endPosition.row + 1;
export const cell = (map, key, init = () => []) => {
  if (!map.has(key)) map.set(key, init());
  return map.get(key);
};
export function* walk(root, skip = []) {
  const stack = [root];
  while (stack.length) {
    const n = stack.pop();
    yield n;
    if (!skip.includes(n.type)) stack.push(...named(n).reverse());
  }
}
export async function parser(name, query) {
  await Parser.init();
  const pkg = 'tree-sitter-' + name;
  const wasm = pkg.replace('c-sharp', 'c_sharp') + '.wasm';
  const language = await Language.load(join(import.meta.dirname, 'node_modules', pkg, wasm));
  const p = new Parser();
  p.setLanguage(language);
  const q = query ? new Query(language, query) : null;
  return (source, visit, pool) => {
    const tree = p.parse(source);
    if (pool) pool.push(tree);
    try {
      return visit(tree.rootNode, q?.captures(tree.rootNode));
    } finally {
      if (!pool) tree.delete();
    }
  };
}
export function graph() {
  const defs = [],
    edges = [],
    issues = [],
    sites = {},
    routes = [];
  function define(file, n, name, kind) {
    defs.push([file, line(n), end(n), name, kind]);
    return defs.length - 1;
  }
  function add(a, b, row, k, via) {
    if (via && typeof b === 'number' && defs[b][0] !== via) sites[edges.length] = via;
    edges.push([a, b, row, k]);
  }
  return { defs, edges, issues, sites, routes, define, add };
}
