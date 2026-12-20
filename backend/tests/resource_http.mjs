// Real HTTP and CLI interchange, authorization, revisions, races and restart.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { shutdown, startBackend, terminate, text } from './native_http.mjs';

const binary = resolve(process.argv[2]);
const cli = resolve(process.argv[3]);
const model = process.argv[4] && resolve(process.argv[4]);

// Exercise a metadata integer that would silently round in a JS Number.
const large = 9007199254740993n;
const encode = value => JSON.stringify(value, (_, v) => typeof v === 'bigint' ? JSON.rawJSON(String(v)) : v);
const parse = raw => JSON.parse(raw, (key, value, context) =>
  key === 'large_integer' && typeof value === 'number' ? BigInt(context.source) : value);
const ref = kind => 'fyodor://writing/' + kind + '/' + randomUUID();
const uri = ref('documents');
const folder = mkdtempSync(join(tmpdir(), 'fyodor-resource-http-'));
const database = join(folder, '文-workspace.db');

function native(namespace, args, input) {
  return execFileSync(cli, ['--store', database, '--namespace', namespace, ...args],
    { input, encoding: 'utf8', windowsHide: true, timeout: 30_000 });
}

async function session(run, enabled = true) {
  const env = { ...process.env };
  if (enabled) env.FYODOR_STORE_PATH = database;
  else delete env.FYODOR_STORE_PATH;
  const server = await startBackend(binary, folder, env);
  async function request(operation, data, status = 200, options = {}) {
    const route = operation.startsWith('/') ? operation : '/resources/' + operation;
    const reply = await server.request('/api/v1' + route, { status, raw: encode(data ?? {}), ...options });
    const body = parse(await text(reply));
    return Array.isArray(status) ? reply.statusCode : body;
  }
  try {
    await run(request);
  } finally {
    try { await shutdown(server); }
    finally { await terminate(server.child); }
  }
}

async function resources(request) {
  const work = { namespace: 'work' };
  const item = { ...work, uri };
  const resource = {
    schema: 1, uri, title: 'Document 文', content: '<script>inert</script>\ntext',
    metadata: { large_integer: large }, provenance: {},
  };
  await request('list', work, 401, { token: undefined });
  await request('list', work, 403, { origin: 'https://untrusted.example' });
  assert.deepEqual((await request('list', work)).resources, []);
  const put = (expected_revision, code = 200) => request('put', { ...work, expected_revision, resource }, code);
  assert.equal((await put('0')).revision, '1');
  const record = await request('get', item);
  assert.deepEqual(record.resource, resource);
  assert.equal(record.revision, '1');
  await put(1, 400);
  await put('01', 400);
  await request('put', {}, 400, { raw: '{"namespace":"work","namespace":"other"}' });
  const command = (...args) => native('work', ['resource', ...args]);
  assert.deepEqual(parse(command('export', uri)), resource);
  resource.content = 'updated through CLI';
  native('work', ['resource', 'import', '1'], encode(resource));
  assert.equal((await request('get', item)).revision, '2');
  await put('1', 409);
  const history = (await request('history', item)).revisions.map(row => row.revision);
  assert.deepEqual(history, ['2', '1']);
  assert.equal((await request('history', { ...item, before: '2' })).revisions[0].revision, '1');
  const old = await request('get', { ...item, revision: '1' });
  assert.equal(old.resource.content, '<script>inert</script>\ntext');
  assert.equal(old.deleted, false);
  assert.equal(old.resource.metadata.large_integer, large);
  for (const invalid of ['01', '-1', 1, '9223372036854775808']) {
    await request('get', { ...item, revision: invalid }, 400);
    await request('history', { ...item, before: invalid }, 400);
  }
  await request('get', { ...item, revision: '99' }, 404);
  assert.deepEqual(parse(command('export', uri, '1')), old.resource);
  assert.deepEqual(command('history', uri).trim().split(/\r?\n/).map(line => parse(line).revision), history);
  assert.equal((await request('list', { ...work, scope: 'writing' })).resources[0].uri, uri);
  await request('list', { ...work, scope: 'invalid' }, 400);
  await folders(request, resource);
  assert.deepEqual((await request('list', { namespace: 'other' })).resources, []);
  // Two concurrent writers sharing the same head must see exactly one conflict.
  const writer = () => put('2', [200, 409]);
  assert.deepEqual((await Promise.all([writer(), writer()])).sort(), [200, 409]);
  if (model) await context(request);
}

async function folders(request, resource) {
  const namespace = 'folders';
  const folder = ref('projects'), child = ref('projects');
  const create = resource => request('put', { namespace, expected_revision: '0', resource });
  for (const uri of [folder, child]) {
    await create({ schema: 1, uri, title: 'Folder', content: '', metadata: {}, provenance: {} });
  }
  const doc = { ...resource, uri: ref('documents') };
  await create(doc);
  const move = { namespace, uri: doc.uri, expected_revision: '1', folder };
  await request('move', { ...move, expected_revision: '0' }, 400);
  await request('move', { ...move, folder: uri }, 400);
  assert.equal((await request('move', move)).revision, '2');
  await request('move', move, 409);
  await request('delete', { namespace, uri: folder, expected_revision: '1' }, 409);
  assert.deepEqual((await request('list', { namespace, folder })).resources.map(item => item.uri), [doc.uri]);
  assert.equal((await request('list', { namespace, scope: 'projects' })).resources.length, 2);
  const run = (...args) => native(namespace, ['resource', ...args]);
  assert.equal(parse(run('folder', folder)).uri, doc.uri);
  run('move', child, '1', folder);
  await request('move', { namespace, uri: folder, expected_revision: '1', folder: child }, 409);
  assert.deepEqual(parse(run('export', doc.uri)).metadata, { ...doc.metadata, writing_parent: folder });
  assert.deepEqual((await request('get', { namespace, uri: doc.uri, revision: '1' })).resource, doc);
  run('move', doc.uri, '2', 'root');
  assert.deepEqual((await request('get', { namespace, uri: doc.uri })).resource, doc);
}

async function context(request) {
  const namespace = 'work', uri = ref('notes'), principal = randomUUID();
  const common = { namespace, principal };
  const resource = { schema: 1, uri, title: 'Context source', content: 'abc', metadata: {}, provenance: {} };
  await request('put', { namespace, resource, expected_revision: '0' });
  const model_id = (await request('/model/load', { path: model })).model.id;
  const generation = { ...common, resources: [uri], byte_budget: 3, max_tokens: 2, model_id, prompt: 'a' };
  const generate = (fields = {}, code, options) =>
    request('/context/generate', { ...generation, ...fields }, code, options);
  const search = (query, fields) => request('/context/search', { ...common, query, ...fields });
  const permissions = permissions => request('/context/permissions', { ...common, uri, permissions });
  await generate({}, 401, { token: undefined });
  await generate({}, 403);
  await generate({ byte_budget: 0 }, 403);
  assert.deepEqual((await search('abc')).resources, []);
  assert.equal((await permissions()).permissions, 0);
  await permissions(1);
  assert.deepEqual((await search('abc')).resources, []);
  await generate({ layers: ['retrieved'] }, 403);
  await permissions(5);
  assert.equal((await search('ABC')).resources[0].uri, uri);
  assert.deepEqual((await search('%')).resources, []);
  assert.deepEqual((await search('abc', { principal: randomUUID() })).resources, []);
  for (const count of [65, 2]) await generate({ resources: Array(count).fill(uri) }, 400);
  for (const layers of [[], ['explicit', 'global'], ['unknown'], [1], null]) await generate({ layers }, 400);
  const completed = await generate({ layers: ['retrieved'] });
  assert.ok(completed.context_bytes === 3 && completed.generated_tokens > 0);
  const saved = { ...common, receipt_id: completed.receipt_id };
  const page = await request('/context/receipts', common);
  assert.deepEqual(page.receipts.map(r => r.id), [completed.receipt_id]);
  assert.deepEqual((await request('/context/receipts', { ...common, after: completed.receipt_id })).receipts, []);
  assert.deepEqual((await request('/context/receipts', { ...common, principal: randomUUID() })).receipts, []);
  const cliContext = (operation, ...args) => parse(native(namespace, ['context', operation, principal, ...args]));
  assert.equal(cliContext('receipts').id, completed.receipt_id);
  const executed = await request('/context/receipt', saved);
  assert.equal(executed.prompt, 'abc\n\na');
  assert.equal(executed.output, completed.text);
  const sources = parse(executed.sources_json);
  assert.ok(executed.sources_json.includes(uri));
  assert.equal(sources[0].revision, 1);
  assert.equal(sources[0].layer, 'retrieved');
  assert.equal(cliContext('explain', '3', 'workspace=' + uri).sources[0].layer, 'workspace');
  await request('/context/receipt', { ...saved, principal: randomUUID() }, 403);
  assert.equal(cliContext('receipt', completed.receipt_id).prompt, executed.prompt);

  const writing = { ...generation, resources: [], target: uri, expected_revision: '1', mode: 'continue' };
  const write = (fields, status) => request('/context/writing', { ...writing, ...fields }, status);
  const receipt = preview => request('/context/receipt', { ...common, receipt_id: preview.receipt_id });
  await write({ expected_revision: '2' }, 409);
  await write({ mode: 'unknown' }, 400);
  await write({ resources: [uri] }, 400);
  for (const [mode, prefix] of [['generate', 'Write:'], ['rewrite', 'Rewrite:'], ['continue', 'Continue:']]) {
    const preview = await write({ mode });
    assert.equal((await receipt(preview)).prompt, 'abc\n\n' + prefix + '\na');
    assert.equal((await request('get', { namespace, uri })).revision, '1');
  }
  const preview = cliContext('write', model, uri, '1', 'continue', '3', '2', 'a');
  assert.equal((await receipt(preview)).prompt, 'abc\n\nContinue:\na');
  const accepted = {
    ...common, uri, expected_revision: '1', receipt_id: preview.receipt_id,
    title: 'Accepted', content: 'abc' + preview.text,
  };
  await request('update', { ...accepted, principal: randomUUID() }, 403);
  await request('update', { ...accepted, expected_revision: '2' }, 409);
  assert.equal((await request('update', accepted)).revision, '2');
  const persisted = await request('export', { namespace, uri });
  assert.deepEqual(persisted.provenance.writing_generations[0], {
    receipt_id: preview.receipt_id, source_revision: '1', saved_revision: '2', mode: 'continue', text_edited: false,
  });
  const edit = await write({ expected_revision: '2', mode: 'rewrite' });
  assert.equal(cliContext('accept', uri, '2', edit.receipt_id, 'Edited', 'user edited output').revision, 3);
  const edited = await request('export', { namespace, uri });
  assert.equal(edited.provenance.writing_generations.length, 2);
  assert.equal(edited.provenance.writing_generations[1].text_edited, true);
  assert.deepEqual((await request('get', { namespace, uri, revision: '1' })).resource.provenance, {});
  await permissions(0);
  await write({}, 403);
  await generate({}, 403);
  await request('/context/receipt', saved, 403);
  assert.deepEqual((await search('abc')).resources, []);
  assert.deepEqual((await request('/context/receipts', common)).receipts, []);
  await request('delete', { namespace, uri, expected_revision: '3' });
  await providers(request, principal, writing);
}

async function providers(request, principal, writing) {
  const namespace = 'provider', target = ref('documents'), parent = ref('projects');
  const common = { namespace, principal };
  const create = (uri, content, metadata, title) => request('put', {
    namespace, expected_revision: '0', resource: { schema: 1, uri, title, content, metadata, provenance: {} },
  });
  await create(parent, 'b', {}, 'Context');
  await create(target, 'a', { writing_parent: parent }, 'Context');
  const options = { ...writing, ...common, target, mode: 'generate' };
  const preview = (fields = {}, code) => request('/context/writing', { ...options, ...fields }, code);
  const permissions = (uri, permissions) => request('/context/permissions', { ...common, uri, permissions });
  const receipt = (job, code) => request('/context/receipt', { ...common, receipt_id: job.receipt_id }, code);
  await permissions(target, 1);
  assert.equal((await receipt(await preview())).prompt, 'a\n\nWrite:\na');
  await permissions(parent, 1);
  const job = await preview();
  const providerReceipt = await receipt(job);
  assert.equal(providerReceipt.prompt, 'a\nb\n\nWrite:\na');
  assert.deepEqual(parse(providerReceipt.sources_json).map(s => [s.uri, s.layer]),
    [[target, 'explicit'], [parent, 'workspace']]);
  const cliPreview = parse(native(namespace, ['context', 'write', principal, model, target, '1', 'generate', '3', '2', 'a']));
  assert.equal((await receipt(cliPreview)).prompt, providerReceipt.prompt);
  await permissions(parent, 0);
  await receipt(job, 403);
  await preview({ resources: [parent], byte_budget: 0 }, 403);

  const world = 'fyodor://explore/worlds/' + randomUUID(), lore = world + '/lore/' + randomUUID();
  await create(world, 'world', {}, 'Lore');
  await create(lore, 'c', {}, 'Lore');
  const link = (resources, code) => request('lore', { namespace, uri: target, expected_revision: '1', resources }, code);
  for (const refs of [[parent], [lore, lore], Array(33).fill(lore)]) await link(refs, 400);
  assert.equal((await link([lore])).revision, '2');
  await link([lore], 409);
  assert.equal((await request('list', { namespace, scope: 'lore' })).resources[0].uri, lore);
  const del = { namespace, uri: lore, expected_revision: '1' };
  await request('delete', del, 409);
  const current = () => preview({ expected_revision: '2' });
  assert.equal((await receipt(await current())).prompt, 'a\n\nWrite:\na');
  await permissions(lore, 1);
  const linked = await current();
  const linkedReceipt = await receipt(linked);
  assert.equal(linkedReceipt.prompt, 'a\nc\n\nWrite:\na');
  assert.equal(parse(linkedReceipt.sources_json)[1].uri, lore);
  const resource = (...args) => parse(native(namespace, ['resource', ...args]));
  assert.deepEqual(resource('export', target).metadata.writing_lore, [lore]);
  const metadata = async revision => (await request('get', { namespace, uri: target, revision })).resource.metadata;
  assert.ok(!('writing_lore' in await metadata('1')));
  await permissions(lore, 0);
  await receipt(linked, 403);
  assert.equal(resource('lore', target, '2').revision, '3');
  assert.ok(!('writing_lore' in await metadata()));
  await request('delete', del);
}

async function restart(request) {
  const item = { namespace: 'work', uri };
  assert.equal((await request('get', item)).revision, '3');
  await request('update', { ...item, expected_revision: '3', title: 'Updated title', content: 'Updated body' });
  assert.equal((await request('export', item)).metadata.large_integer, large);
  await request('delete', { ...item, expected_revision: '2' }, 409);
  await request('delete', { ...item, expected_revision: '4' });
  await request('get', item, 404);
  const tombstone = (await request('history', item)).revisions[0];
  assert.equal(tombstone.deleted, true);
  assert.equal(tombstone.revision, '5');
  assert.equal((await request('get', { ...item, revision: '5' })).deleted, true);
  await request('update', { ...item, expected_revision: '5', title: 'restored', content: 'text' }, 404);
  assert.deepEqual((await request('list', { namespace: 'work' })).resources, []);
}

try {
  await session(resources);
  await session(restart);
  await session(request => request('list', { namespace: 'work' }, 403), false);
  console.log('Resource HTTP authentication, CLI interchange, conflict and restart checks passed.');
} finally {
  rmSync(folder, { recursive: true, force: true, maxRetries: 3 });
}
