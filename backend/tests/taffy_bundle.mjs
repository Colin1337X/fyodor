// Run against the actual installation, without changing it. No model download.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { json, shutdown, startBackend, terminate } from './native_http.mjs';

const args = process.argv.slice(2);
const requireCuda = args.at(-1) === '--require-cuda';
if (requireCuda) args.pop();
const [folder, gguf] = args;
if (!folder || args.length > 2) throw Error('Usage: node backend/tests/taffy_bundle.mjs BACKEND_DIRECTORY [MODEL.gguf] [--require-cuda]');
const root = resolve(folder);
const binary = name => join(root, name + (process.platform === 'win32' ? '.exe' : ''));
const library = join(root, 'taffy', process.platform === 'win32' ? 'taffy.dll' :
  process.platform === 'darwin' ? 'libtaffy.dylib' : 'libtaffy.so');
assert.ok(existsSync(library), 'Missing bundled library ' + library);
const cuda = join(root, 'taffy', process.platform === 'win32' ? 'taffy-cuda.dll' : 'libtaffy-cuda.so');
if (requireCuda) assert.ok(existsSync(cuda), 'Missing bundled library ' + cuda);
const cwd = mkdtempSync(join(tmpdir(), 'fyodor-taffy-'));
const env = { ...process.env, NYA_COMPUTE: 'cpu', NYA_PAGE_SIZE: '0', FYODOR_LLAMA_PAGE_SIZE: '0',
  FYODOR_SPLIT: '0', FYODOR_TAFFY_PREFER_CUDA: '0', FYODOR_STORE_PATH: join(cwd, 'test.db') };
for (const name of Object.keys(env)) if (/^FYODOR_(TAFFY|LLAMA)_LIBRARY$/i.test(name)) delete env[name];

async function check(overrides, expected, split = false, active = false, exercise = false) {
  const server = await startBackend(binary('fyodor-backend'), cwd, { ...env, ...overrides }, [], 120_000);
  try {
    const post = (route, data, status = 200) =>
      json(server.request('/api/v1/' + route, { data, status, timeout: 120_000 }));
    const caps = await json(server.request('/api/v1/capabilities'));
    assert.equal(caps.taffy, expected, caps.taffy_error);
    assert.equal(typeof caps.taffy_split, 'boolean');
    if (split !== null) assert.equal(caps.taffy_split, split);
    assert.equal(caps.taffy_split_active, active);
    assert.equal(caps.taffy, caps.llama_fyodor);
    assert.equal(caps.taffy_split, caps.llama_fyodor_split);
    assert.equal(caps.taffy_split_active, caps.llama_fyodor_split_active);
    assert.equal(caps.taffy_error, caps.llama_fyodor_error);
    assert.equal(caps.taffy_error.length === 0, expected);
    if (!expected) {
      const reply = await post('models/plan', { path: 'missing.gguf', compute: 'taffy' }, 409);
      assert.equal(reply.error.code, 'companion_unavailable');
    }
    if (exercise) {
      const path = resolve(gguf);
      const model_id = (await post('model/load', { path })).model.id;
      const prompt = 'The capital of France is';
      let expectedText;
      for (const engine of ['taffy', 'llama-fyodor']) {
        const plan = await post('models/plan', { path, compute: engine, context_length: 256 });
        assert.equal(plan.engine, 'taffy');
        assert.equal(plan.compute, active ? 'cuda' : 'cpu');
        if (active) assert.equal(plan.split, 'host-ffn');
        assert.equal(plan.kv_type, 'f16');
        const output = await post('generate', { model_id, prompt, temperature: 0, max_tokens: 4, engine });
        assert.equal(output.metrics.engine, 'taffy');
        assert.equal(output.metrics.compute, active ? 'cuda' : 'cpu');
        if (active) {
          assert.equal(output.metrics.execution, 'cuda-attn-cpu-ffn');
          assert.ok(output.metrics.device_weights_bytes > 0);
          assert.ok(output.metrics.device_kv_bytes > 0);
          console.log(engine, 'CUDA weights and KV bytes', output.metrics.device_weights_bytes, output.metrics.device_kv_bytes);
        }
        assert.ok(output.generated_tokens > 0);
        expectedText ??= output.text;
        assert.equal(output.text, expectedText);
      }
      for (const program of ['fyodor', 'fyodor-tui']) {
        if (!existsSync(binary(program))) continue; // desktop sidecars can omit the terminal tools
        const reply = execFileSync(binary(program), ['chat', '--engine',
          program === 'fyodor' ? 'taffy' : 'llama-fyodor', '--model', path, '--prompt', prompt,
          '--tokens', '4', '--device', active ? 'cuda' : 'cpu', '--raw'],
          { env: { ...env, FYODOR_SPLIT: active ? '0' : 'host-ffn' },
          cwd, encoding: 'utf8', windowsHide: true, timeout: 120_000 });
        assert.equal(reply.replace(/\r?\n$/, ''), expectedText);
      }
    }
    await shutdown(server);
    return caps.taffy_split;
  } finally { await terminate(server.child); }
}

try {
  // A CUDA module can be installed on a host with no usable NVIDIA device.
  const available = await check({}, true, requireCuda ? true : existsSync(cuda) ? null : false, false, Boolean(gguf));
  await check({ FYODOR_SPLIT: undefined }, true, available);
  await check({ FYODOR_SPLIT: undefined, FYODOR_TAFFY_PREFER_CUDA: '1' }, true, available, available, requireCuda && Boolean(gguf));
  await check({ FYODOR_SPLIT: '0', FYODOR_TAFFY_PREFER_CUDA: '1' }, true, available);
  await check({ FYODOR_SPLIT: undefined, FYODOR_TAFFY_PREFER_CUDA: '1', FYODOR_TAFFY_LIBRARY: library }, true);
  await check({ FYODOR_SPLIT: 'host-ffn' }, available, available, available);
  if (available) {
    await check({ FYODOR_SPLIT: '1', FYODOR_TAFFY_LIBRARY: cuda }, true, true, true);
    await check({ CUDA_VISIBLE_DEVICES: '0' }, true, false);
  }
  await check({ FYODOR_SPLIT: 'host-ffn', FYODOR_TAFFY_LIBRARY: library }, false);
  await check({ FYODOR_LLAMA_LIBRARY: library }, true);
  await check({ FYODOR_LLAMA_LIBRARY: 'relative', FYODOR_TAFFY_LIBRARY: library }, true);
  // Neither a legacy override nor a bundled library may mask a bad override.
  await check({ FYODOR_LLAMA_LIBRARY: library, FYODOR_TAFFY_LIBRARY: 'relative' }, false);
  await check({ FYODOR_LLAMA_LIBRARY: join(cwd, 'missing') }, false);
  console.log('Taffy bundle discovery and override checks passed.' + (gguf ? ' Model generation passed.' : ''));
} finally {
  rmSync(cwd, { recursive: true, force: true, maxRetries: 3 });
}
