// Native CLI resource lifecycle, preview safety and scoped permissions.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const binary = resolve(process.argv[2]);
const model = process.argv[3] && resolve(process.argv[3]);

function run(args, code = 0, input) {
  const result = spawnSync(binary, args, { input, encoding: 'utf8', timeout: 30_000, windowsHide: true });
  if (result.error) throw result.error;
  const { stdout, stderr, status } = result;
  assert.equal(status, code, JSON.stringify({ args, stdout, stderr }));
  if (code === 0) assert.equal(stderr, '');
  else assert.ok(!stdout && stderr, JSON.stringify({ stdout, stderr }));
  return stdout;
}

const json = (args, input) => JSON.parse(run(args, 0, input));
const lines = output => output.trimEnd().split(/\r?\n/).map(row => JSON.parse(row));

function workspace(path) {
  const scope = ['--store', path, '--namespace', 'local'];
  const resource = [...scope, 'resource'];
  const query = (...args) => run([...resource, ...args]);
  for (const [args, needle] of [
    [['--help'], 'doctor'], [['help'], 'resource'], [['help', 'train'], 'pretrain'],
    [['context', '--help'], 'permissions'], [['resource', 'find', '-h'], '--limit'],
    [['help', 'resource', 'find'], 'QUERY'], [[...scope, 'help', 'context'], 'generate'],
    [['help', 'context', 'write'], 'write'], [['resource', 'kinds'], 'world_lore'],
  ]) assert.ok(run(args).includes(needle));
  run(['help', 'resource', 'made-up'], 2);
  run(['resource', 'browse'], 2);
  run([...scope, 'overview', '--bad'], 2);
  run([...scope.slice(0, -1), 'invalid name', 'overview'], 2);
  for (const command of [
    ['browse', '--limit', '101'], ['browse', '--limit', '0'], ['browse', '--json', '--json'],
    ['find', 'q', '--after', 'bad-uri'], ['find', ''], ['create', 'world_lore', 'title'], ['show', 'missing'],
  ]) run([...resource, ...command], 2);
  assert.ok(!existsSync(path), 'Help or invalid arguments created a database');

  const overview = () => json([...scope, 'overview', '--json']);
  assert.deepEqual(overview(), { namespace: 'local', total: 0, kinds: {}, recent: [] });
  assert.match(query('browse'), /No live resources/);
  assert.equal(query('browse', '--json'), '');
  const title = 'Field notes 한글 🌍';
  const body = 'safe\x1b]52;evil\x07\u009b31m\u202e\n' + 'hello\n'.repeat(42) + 'outside preview';
  const note = json([...resource, 'create', 'note', title, body]);
  assert.equal(note.revision, 1);
  const { uri } = note;
  assert.equal(json([...resource, 'export', uri]).content, body);
  const shown = query('show', uri, '1');
  for (const item of [title, 'Revision 1', 'Preview truncated', '\\x1B', '\\u009B', '\\u202E']) {
    assert.ok(shown.includes(item));
  }
  assert.doesNotMatch(shown, /outside preview|[\x1b\x07\u009b\u202e]/);
  const doc = json([...resource, 'create', 'document', 'Another title']);
  assert.ok(query('show', doc.uri).includes('(empty)'));
  assert.match(run([...scope, 'overview']), /Recent changes/);
  const info = overview();
  assert.equal(info.total, 2);
  assert.deepEqual(info.kinds, { note: 1, document: 1 });
  assert.deepEqual(new Set(info.recent.map(r => r.uri)), new Set([uri, doc.uri]));
  const rows = lines(query('list'));
  assert.equal(query('browse', '--json'), query('list'));
  assert.deepEqual(json([...resource, 'browse', '--limit', '1', '--json']), rows[0]);
  assert.deepEqual(json([...resource, 'browse', '--after', rows[0].uri, '--json']), rows[1]);
  assert.ok(query('browse', '--limit', '1').includes('--after ' + rows[0].uri));
  assert.ok(query('find', 'fIeLd').includes(title));
  assert.equal(json([...resource, 'find', '한글', '--kind', 'note', '--json']).uri, uri);
  assert.equal(json([...resource, 'find', uri, '--json']).uri, uri);
  assert.equal(query('find', 'field', '--kind', 'document', '--json'), '');
  assert.equal(query('find', 'outside preview', '--json'), '');
  assert.equal(run([...scope.slice(0, -1), 'other', 'resource', 'browse', '--json']), '');
  query('delete', uri, '1');
  run([...resource, 'show', uri], 3);
  assert.ok(query('show', uri, '2').includes('(deleted)'));
  assert.equal(overview().total, 1);
}

function lifecycle(path) {
  const scope = ['--store', path, '--namespace', 'workspace'];
  const args = [...scope, 'resource'];
  const context = [...scope, 'context'];
  run(['--help']);
  run(['nonsense'], 2);
  const id = () => json(['resource', 'id', 'document']).uri;
  const uri = id();
  run([...args, 'delete', uri, '-1'], 2);
  assert.ok(!existsSync(path), 'Invalid syntax created a database');
  const item = {
    schema: 1, uri, title: 'Unicode 한글 🌍', content: 'line\nwith "quotes"\tand <script>',
    metadata: { tags: ['test'] }, provenance: { source: 'fixture' },
  };
  const encoded = JSON.stringify(item);
  assert.deepEqual(json([...args, 'import'], encoded), { uri, revision: 1 });
  assert.deepEqual(json([...args, 'export', uri]), item);
  assert.deepEqual(lines(run([...args, 'list'])), [{ uri, title: item.title, revision: 1 }]);

  const principal = 'fedcba98-7654-4321-8123-456789abcdef';
  const asUser = (operation, ...params) => [...context, operation, principal, ...params];
  run(asUser('inspect', uri), 6);
  assert.equal(run(asUser('search', 'line')), '');
  assert.deepEqual(json(asUser('permissions', uri, '5')), { permissions: 5 });
  assert.equal(json(asUser('inspect', uri)).content, item.content);
  assert.equal(json(asUser('search', 'line')).uri, uri);
  const explanation = json(asUser('explain', '4', uri));
  assert.equal(explanation.text, 'line');
  assert.equal(explanation.bytes, 4);
  assert.equal(explanation.sources[0].revision, 1);
  assert.equal(explanation.sources[0].length, 4);
  let receipt;
  if (model) {
    const generation = json(asUser('generate', model, '4', '2', 'a', uri));
    receipt = generation.receipt_id;
    assert.ok(receipt && generation.generated_tokens > 0 && generation.prompt_tokens > 0);
    const saved = json(asUser('receipt', receipt));
    assert.equal(saved.prompt, 'line\n\na');
    assert.equal(saved.output, generation.text);
    assert.equal(saved.metadata.prompt_tokens, generation.prompt_tokens);
    assert.equal(saved.sources[0].uri, uri);
    assert.equal(saved.sources[0].revision, 1);
  }
  run(asUser('permissions', uri, '0'));
  run(asUser('explain', '0', uri), 6);
  if (receipt) {
    run(asUser('receipt', receipt), 6);
    run(asUser('generate', model, '4', '2', 'a', uri), 6);
  }
  // Mutate another resource as an append-only principal without READ.
  const target = id();
  run([...args, 'import'], 0, JSON.stringify({ ...item, uri: target }));
  run(asUser('append', target, '1', 'addition'), 6);
  run(asUser('permissions', target, '8'));
  assert.deepEqual(json(asUser('append', target, '1', 'addition')), { revision: 2 });
  run(asUser('inspect', target), 6);
  run(asUser('append', target, '1', 'stale'), 4);
  assert.equal(json([...args, 'export', target]).content, item.content + 'addition');
  run(asUser('delete', target, '2'), 6);
  run(asUser('permissions', target, '16'));
  assert.deepEqual(json(asUser('delete', target, '2')), { deleted: true });
  run([...args, 'import'], 4, encoded);
  item.content = 'updated';
  const updated = JSON.stringify(item);
  assert.equal(json([...args, 'import', '1'], updated).revision, 2);
  run([...args, 'import', '1'], 4, updated);
  run([...args, 'import'], 2, '{"schema":1}');
  run([...args, 'import'], 2, Buffer.alloc(8 * 1024 * 1024 + 1, 'x'));
  assert.deepEqual(json([...args, 'export', uri]), item);
  run([...args, 'delete', uri, '1'], 4);
  assert.deepEqual(json([...args, 'delete', uri, '2']), { deleted: true });
  run([...args, 'export', uri], 3);
  assert.equal(run([...args, 'list']), '');
  run([...args, 'import'], 4, encoded);
}

const folder = mkdtempSync(join(tmpdir(), 'fyodor-cli-'));
try {
  workspace(join(folder, 'workspace.db'));
  lifecycle(join(folder, '한글-🌍.db'));
} finally {
  rmSync(folder, { recursive: true, force: true });
}
console.log('Native CLI Unicode paths, piped JSON, lifecycle, conflicts, limits and exit contracts passed.');
