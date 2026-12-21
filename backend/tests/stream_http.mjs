// Race cancellation, disconnect and unload against a real native text model.
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { json, startBackend, terminate, text, waitExit } from './native_http.mjs';

async function check(server, model, engine, env) {
  const origin = 'http://tauri.localhost';
  const post = (route, data, status = 200) =>
    server.request('/api/v1/' + route, { data, origin, status, timeout: 20_000 });
  const request = (route, data) => json(post(route, data));
  const capabilities = await json(server.request('/api/v1/capabilities', { origin }));
  for (const suffix of ['', '_split', '_split_active', '_error'])
    assert.equal(capabilities['taffy' + suffix], capabilities['llama_fyodor' + suffix]);
  const model_id = (await request('model/load', { path: model })).model.id;
  const generation = { model_id, prompt: 'The capital of France is', temperature: 0, seed: 42 };
  if (engine === 'incompatible') {
    assert.equal(capabilities.taffy, false);
    await text(await post('generate', { ...generation, engine: 'taffy', max_tokens: 2 }, 409));
    await text(await post('generate', { ...generation, engine: 'llama-fyodor', max_tokens: 2 }, 409));
    console.log('Companion unavailable, checking native recovery');
    engine = 'nya';
  }
  if (engine !== 'nya') assert.ok(capabilities.taffy, capabilities.taffy_error);
  generation.engine = engine;
  const result = await request('generate', { ...generation, max_tokens: 6 });
  const stream = { ...generation, stream: true, generation_id: 'test-stream' };
  const response = await post('generate', { ...stream, max_tokens: 6 });
  assert.equal(response.headers['access-control-allow-origin'], origin);
  const events = (await text(response)).split(/\r?\n/).filter(s => s.startsWith('data: ')).map(s => s.slice(6));
  assert.equal(events.pop(), '[DONE]');
  const final = JSON.parse(events.pop());
  assert.equal(events.map(line => JSON.parse(line).choices[0].delta.content).join(''), result.text);
  assert.equal(final.usage.completion_tokens, result.generated_tokens);
  const canonical = engine === 'llama-fyodor' ? 'taffy' : engine;
  assert.equal(final.metrics.engine, canonical);
  assert.equal(result.metrics.engine, canonical);
  const key = engine === 'nya' ? 'NYA_PAGE_SIZE' : 'FYODOR_LLAMA_PAGE_SIZE';
  if (Number(env[key])) {
    assert.ok(final.metrics.paged_attention_calls > 0);
    assert.equal(final.metrics.execution, 'cpu-paged');
  }
  console.log('parity', JSON.stringify(final.metrics));

  for (const operation of ['cancel', 'disconnect', 'unload']) {
    const reply = await post('generate', { ...stream, max_tokens: 256 });
    const lines = createInterface({ input: reply })[Symbol.asyncIterator]();
    let started;
    try {
      const first = (await lines.next()).value;
      assert.match(first, /^data: /);
      assert.ok('delta' in JSON.parse(first.slice(6)).choices[0]);
      started = performance.now();
      if (operation === 'cancel') {
        assert.ok((await request('generate/cancel', { generation_id: stream.generation_id })).cancelled);
      } else if (operation === 'disconnect') {
        reply.destroy();
      } else {
        assert.equal((await request('model/unload', { model_id })).unloaded_model_id, model_id);
      }
      if (operation !== 'disconnect') {
        let cancelled = false;
        for await (const line of lines) if (line.includes('"code":"cancelled"')) cancelled = true;
        assert.ok(cancelled, operation);
      }
    } finally {
      reply.destroy();
    }
    if (operation !== 'unload') {
      assert.equal((await request('generate', { ...generation, max_tokens: 1 })).generated_tokens, 1);
    }
    assert.equal((await request('generate/cancel', { generation_id: stream.generation_id })).cancelled, false);
    console.log(operation, 'and recovery elapsed ms', (performance.now() - started).toFixed(1));
  }
  await request('shutdown', {});
  assert.equal(await waitExit(server.child), 0);
}

const [binary, model, engine = 'nya'] = process.argv.slice(2);
if (!binary || !model || !['nya', 'taffy', 'llama-fyodor', 'incompatible'].includes(engine) || process.argv.length > 5) {
  console.log('Usage: node backend/tests/stream_http.mjs BACKEND MODEL [nya|taffy|incompatible]');
  process.exitCode = process.argv.includes('--help') ? 0 : 2;
} else {
  const env = { ...process.env, NYA_COMPUTE: 'cpu' };
  delete env.FYODOR_STORE_PATH;
  const folder = mkdtempSync(join(tmpdir(), 'fyodor-stream-'));
  try {
    const server = await startBackend(resolve(binary), folder, env);
    try { await check(server, resolve(model), engine, env); }
    finally { await terminate(server.child); }
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
}
