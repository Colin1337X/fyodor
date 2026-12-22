// Exercise genuine patched-module logits and storage. No model download.
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { json, shutdown, startBackend, terminate, text } from './native_http.mjs';

const [directory, model, mode] = process.argv.slice(2);
if (!directory || !model || (mode && mode !== '--cuda'))
  throw Error('Usage: node backend/tests/taffy_controls.mjs BACKEND_DIRECTORY TINYLLAMA_GGUF [--cuda]');
const cwd = mkdtempSync(join(tmpdir(), 'fyodor-controls-'));
const env = { ...process.env, NYA_COMPUTE: 'cpu', NYA_PAGE_SIZE: '0', FYODOR_LLAMA_PAGE_SIZE: '0',
  FYODOR_SPLIT: '0', NYA_DECODE_FFN_LAYERS: '0', LLAMA_ATTN_ROT_DISABLE: '0', FYODOR_STORE_PATH: join(cwd, 'test.db') };
for (const name of Object.keys(env)) if (/^(FYODOR_(TAFFY|LLAMA)_LIBRARY|NYA_KV_TYPE)$/i.test(name)) delete env[name];
const binary = resolve(directory, process.platform === 'win32' ? 'fyodor-backend.exe' : 'fyodor-backend');
let server;
try {
  server = await startBackend(binary, cwd, env, [], 120_000);
  const request = (route, data, status = 200) => server.request(route, { data, status, timeout: 180_000 });
  const post = (route, data, status) => json(request('/api/v1/' + route, data, status));
  const caps = await json(server.request('/api/v1/capabilities'));
  assert.ok(caps.taffy && caps.taffy_options && caps.taffy_controls, caps.taffy_error || 'Use a configurable Taffy module');
  assert.equal(caps.taffy_split_active, false);
  if (mode) {
    assert.equal(caps.taffy_split, true);
    assert.equal(caps.taffy_turboquant_cuda, true);
  }
  const path = resolve(model);
  const model_id = (await post('model/load', { path })).model.id;
  const plan = extra => post('models/plan', { path, compute: 'taffy', context_length: 256, ...extra });
  const prompt = 'The capital of France is';
  const data = { model_id, prompt, engine: 'taffy', max_tokens: 3, seed: 1234,
    temperature: 0.8, top_p: 0.85, top_k: 10, presence_penalty: 0.25, frequency_penalty: -0.5,
    taffy_threads: 2, taffy_batch: 32 };
  let baseline;
  for (const [kv_type, stride] of [['f16',64], ['f32',128], ['q8_0',34], ['q4_0',18]]) {
    const options = { kv_type, gpu_ffn_layers: mode ? 1 : 0 };
    const p = await plan(options);
    assert.equal(p.engine, 'taffy');
    assert.equal(p.kv_type, kv_type);
    if (mode) assert.equal(p.gpu_ffn_layers, 1);
    const result = await post('generate', { ...data, ...options });
    const m = result.metrics;
    baseline ??= result;
    assert.equal(m.engine, 'taffy');
    assert.equal(m.kv_type, kv_type);
    assert.equal(m.taffy_threads, 2);
    assert.equal(m.taffy_batch, 32);
    assert.equal(m.gpu_ffn_layers, mode ? 1 : 0);
    if (mode) assert.ok(m.device_weights_bytes > 0);
    assert.equal(m.device_kv_bytes, 0);
    const rotations = kv_type.startsWith('q') ? 22 * 2 * 64 * 64 * 4 : 0;
    assert.equal(m.host_kv_bytes, baseline.metrics.host_kv_bytes * stride / 64 + rotations);
    assert.equal(p.kv_bytes, m.host_kv_bytes);
    console.log(kv_type, 'KV bytes', m.host_kv_bytes, 'GPU weights', m.device_weights_bytes);
  }
  const stream = await text(await request('/api/v1/generate', {
    ...data, engine: 'llama-fyodor', stream: true, kv_type: 'f16', gpu_ffn_layers: mode ? 1 : 0,
  }));
  const lines = stream.split(/\r?\n/).filter(line => line.startsWith('data: ')).map(line => line.slice(6));
  assert.equal(lines.pop(), '[DONE]');
  const final = JSON.parse(lines.pop());
  assert.equal(final.metrics.engine, 'taffy');
  assert.equal(final.seed, data.seed);
  assert.equal(lines.map(line => JSON.parse(line).choices[0].delta.content).join(''), baseline.text);
  const { model_id: id, ...sampling } = data;
  const compat = await json(request('/v1/completions', { ...sampling, model: String(id), gpu_ffn_layers: mode ? 1 : 0 }));
  assert.equal(compat.metrics.engine, 'taffy');
  assert.equal(compat.choices[0].text, baseline.text);
  for (const invalid of [{ taffy_threads: 513 }, { taffy_batch: 0 }, { presence_penalty: 2.1 }])
    await post('generate', { ...data, ...invalid }, 400);
  await post('models/plan', { path, compute: 'taffy', draft_model_id: 404 }, 400);
  for (const kv_type of ['turboquant3', 'turboquant4']) {
    const cache = await post('generate', { model_id, prompt, engine: 'taffy', max_tokens: 3, temperature: 0,
      gpu_ffn_layers: mode ? 1 : 0, kv_type });
    if (mode) assert.ok(cache.metrics.device_weights_bytes > 0);
    const p = await plan({ kv_type });
    if (caps.taffy_turboquant) {
      assert.equal(p.engine, 'taffy');
      assert.equal(cache.metrics.engine, 'taffy');
      assert.equal(cache.metrics.kv_type, kv_type);
      assert.equal(cache.metrics.device_kv_bytes, 0);
      const actual = await plan({ kv_type, context_length: cache.prompt_tokens + 3 });
      assert.equal(actual.kv_bytes, cache.metrics.host_kv_bytes);
    } else {
      for (const info of [p, cache.metrics]) {
        assert.equal(info.engine, 'nya');
        assert.equal(info.requested_engine, 'taffy');
        assert.match(info.fallback_reason, /TurboQuant/);
      }
    }
  }
  await shutdown(server, 30_000);
  console.log('Taffy sampling, placement, compatibility and fallback checks passed.');
} finally {
  if (server) await terminate(server.child);
  rmSync(cwd, { recursive: true, force: true, maxRetries: 3 });
}
