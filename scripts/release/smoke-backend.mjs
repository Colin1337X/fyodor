// Exercise the extracted release binaries from an empty working directory.
// Native HTTP keeps the ephemeral loopback credential out of console output.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { accessSync, constants, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { json, shutdown, startBackend, terminate } from '../../backend/tests/native_http.mjs';
import { checkTaffyRuntime } from './taffy-runtime.mjs';

if (process.argv.length !== 3 || !process.argv[2].trim()) {
  throw new Error('Usage: node scripts/release/smoke-backend.mjs <packaged backend directory>');
}
const executable = name => resolve(process.argv[2], name + (process.platform === 'win32' ? '.exe' : ''));
const backend = executable('fyodor-backend');
const trainer = executable('fyodor-train');
for (const file of [backend, trainer]) accessSync(file, constants.X_OK);
const expected = process.env.FYODOR_EXPECT_TAFFY_CUDA;
const hasCuda = checkTaffyRuntime(resolve(process.argv[2], 'taffy'), process.platform, expected);

const cwd = mkdtempSync(join(tmpdir(), 'fyodor-release-'));
try {
  const env = {
    ...process.env,
    FYODOR_STORE_PATH: join(cwd, 'workspace.db'),
    NYA_COMPUTE: 'cpu',
    NYA_CPU_THREADS: '1',
  };
  if (expected !== '1') env.CUDA_VISIBLE_DEVICES = '-1';
  // A configured development fork must never mask a missing bundled library.
  for (const key of ['FYODOR_TAFFY_LIBRARY','FYODOR_LLAMA_LIBRARY','FYODOR_SPLIT','FYODOR_TAFFY_PREFER_CUDA','FYODOR_LLAMA_PAGE_SIZE']) delete env[key];
  const training = JSON.parse(execFileSync(trainer, ['--capabilities'], {
    // A real GPU probe also compiles the native training kernels with NVRTC.
    cwd, env, encoding: 'utf8', windowsHide: true, timeout: expected === '1' ? 180_000 : 30_000,
  }));
  assert.equal(training.cpu, true, 'Packaged trainer lacks CPU support');

  // A cold CUDA driver and cuBLAS load may take tens of seconds on disk.
  const server = await startBackend(backend, cwd, env, [], hasCuda ? 60_000 : 30_000);
  try {
    const origin = process.platform === 'win32' ? 'http://tauri.localhost' : 'tauri://localhost';
    const version = JSON.parse(readFileSync(new URL('../../frontend/package.json', import.meta.url), 'utf8')).version;
    const health = await json(server.request('/api/v1/health', { origin }));
    assert.equal(health.engine_version, version, 'Native engine version differs from desktop release');
    const reply = await server.request('/api/v1/capabilities', { origin });
    assert.equal(reply.headers['access-control-allow-origin'], origin, 'Desktop origin was rejected');
    const capabilities = await json(reply);
    assert.equal(capabilities.ok, true);
    assert.equal(capabilities.api?.native, '/api/v1');
    for (const type of ['f32', 'f16', 'q8_0', 'q4_0', 'turboquant3', 'turboquant4'])
      assert.ok(capabilities.kv_types?.includes(type), `Missing KV format ${type}`);
    for (const control of ['draft_model_id', 'speculative_tokens', 'embedding_load', 'embedding_unload'])
      assert.ok(capabilities.native_controls?.includes(control), `Missing native control ${control}`);
    assert.equal(capabilities.embeddings, true);
    assert.equal(capabilities.taffy, true, capabilities.taffy_error || 'Missing bundled Taffy engine');
    assert.equal(capabilities.taffy_controls, true, 'Missing shared Taffy controls');
    assert.equal(capabilities.taffy_options, true, 'Taffy module lacks extended runtime options');
    for (const feature of ['taffy_mtp', 'taffy_draft', 'taffy_turboquant'])
      assert.equal(capabilities[feature], true, `Bundled Taffy module lacks ${feature}`);
    if (expected === '1') {
      assert.equal(capabilities.taffy_split, true, 'Taffy CUDA split unavailable');
      assert.equal(capabilities.taffy_turboquant_cuda, true, 'Taffy CUDA TurboQuant unavailable');
    }
    const encoder = await json(server.request('/api/v1/embedding', { origin }));
    assert.equal(encoder.ok, true);
    assert.equal(encoder.model, null, 'A fresh release must start with an empty encoder slot');
    const runtime = await json(server.request('/api/v1/runtime', { origin }));
    assert.equal(runtime.ok, true);
    assert.equal(runtime.compiled?.cpu, true, 'Packaged backend lacks CPU support');
    if (hasCuda) assert.equal(runtime.compiled?.cuda, true, 'Taffy split needs native CUDA support');
  } finally {
    try {
      await shutdown(server);
    } finally {
      await terminate(server.child);
    }
  }
} finally {
  rmSync(cwd, { recursive: true, force: true, maxRetries: 3 });
}
console.log('Packaged Taffy, trainer, CPU backend, cache formats, speculative controls, encoder status and shutdown passed.');
if (hasCuda) console.log(expected === '1' ? 'Taffy CUDA split available.' : 'CUDA package verified without a GPU check.');
