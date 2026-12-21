// Run against the actual installation, without changing it. No model download.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { json, shutdown, startBackend, terminate } from './native_http.mjs';

const [folder, gguf] = process.argv.slice(2);
if (!folder || process.argv.length > 4) throw Error('Usage: node backend/tests/taffy_bundle.mjs BACKEND_DIRECTORY [MODEL.gguf]');
const root = resolve(folder);
const binary = name => join(root, name + (process.platform === 'win32' ? '.exe' : ''));
const library = join(root, 'taffy', process.platform === 'win32' ? 'taffy.dll' :
  process.platform === 'darwin' ? 'libtaffy.dylib' : 'libtaffy.so');
assert.ok(existsSync(library), 'Missing bundled library ' + library);
const cwd = mkdtempSync(join(tmpdir(), 'fyodor-taffy-'));
const env = { ...process.env, NYA_COMPUTE: 'cpu', NYA_PAGE_SIZE: '0', FYODOR_LLAMA_PAGE_SIZE: '0',
  FYODOR_SPLIT: '0', FYODOR_STORE_PATH: join(cwd, 'test.db') };
for (const name of Object.keys(env)) if (/^FYODOR_(TAFFY|LLAMA)_LIBRARY$/i.test(name)) delete env[name];

async function check(overrides, expected, exercise = false) {
  const server = await startBackend(binary('fyodor-backend'), cwd, { ...env, ...overrides });
  try {
    const post = (route, data, status = 200) =>
      json(server.request('/api/v1/' + route, { data, status, timeout: 120_000 }));
    const caps = await json(server.request('/api/v1/capabilities'));
    assert.equal(caps.taffy, expected, caps.taffy_error);
    assert.equal(caps.taffy_split, false);
    assert.equal(caps.taffy, caps.llama_fyodor);
    assert.equal(caps.taffy_split, caps.llama_fyodor_split);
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
        assert.equal(plan.kv_type, 'f16');
        const output = await post('generate', { model_id, prompt, temperature: 0, max_tokens: 4, engine });
        assert.equal(output.metrics.engine, 'taffy');
        assert.ok(output.generated_tokens > 0);
        expectedText ??= output.text;
        assert.equal(output.text, expectedText);
      }
      for (const program of ['fyodor', 'fyodor-tui']) {
        if (!existsSync(binary(program))) continue; // desktop sidecars can omit the terminal tools
        const reply = execFileSync(binary(program), ['chat', '--engine',
          program === 'fyodor' ? 'taffy' : 'llama-fyodor', '--model', path, '--prompt', prompt,
          '--tokens', '4', '--raw'], { env, cwd, encoding: 'utf8', windowsHide: true, timeout: 120_000 });
        assert.equal(reply.replace(/\r?\n$/, ''), expectedText);
      }
    }
    await shutdown(server);
  } finally { await terminate(server.child); }
}

try {
  await check({}, true, Boolean(gguf));
  await check({ FYODOR_LLAMA_LIBRARY: library }, true);
  await check({ FYODOR_LLAMA_LIBRARY: 'relative', FYODOR_TAFFY_LIBRARY: library }, true);
  // Neither a legacy override nor a bundled library may mask a bad override.
  await check({ FYODOR_LLAMA_LIBRARY: library, FYODOR_TAFFY_LIBRARY: 'relative' }, false);
  await check({ FYODOR_LLAMA_LIBRARY: join(cwd, 'missing') }, false);
  console.log('Taffy bundle discovery and override checks passed.' + (gguf ? ' Model generation passed.' : ''));
} finally {
  rmSync(cwd, { recursive: true, force: true, maxRetries: 3 });
}
