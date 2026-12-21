// Exercise the extracted release binaries from an empty working directory.
// Native HTTP keeps the ephemeral loopback credential out of console output.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { accessSync, constants, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { json, shutdown, startBackend, terminate } from '../../backend/tests/native_http.mjs';

if (process.argv.length !== 3 || !process.argv[2].trim()) {
  throw new Error('Usage: node scripts/release/smoke-backend.mjs <packaged backend directory>');
}
const executable = name => resolve(process.argv[2], name + (process.platform === 'win32' ? '.exe' : ''));
const backend = executable('fyodor-backend');
const trainer = executable('fyodor-train');
for (const file of [backend, trainer]) accessSync(file, constants.X_OK);

const cwd = mkdtempSync(join(tmpdir(), 'fyodor-release-'));
try {
  const env = {
    ...process.env,
    FYODOR_STORE_PATH: join(cwd, 'workspace.db'),
    NYA_COMPUTE: 'cpu',
    NYA_CPU_THREADS: '1',
    CUDA_VISIBLE_DEVICES: '-1',
  };
  // A configured development fork must never mask a missing bundled library.
  for (const key of ['FYODOR_TAFFY_LIBRARY','FYODOR_LLAMA_LIBRARY','FYODOR_SPLIT']) delete env[key];
  const taffy = { win32:'taffy.dll', darwin:'libtaffy.dylib', linux:'libtaffy.so' }[process.platform];
  for (const file of [taffy,'LICENSE.txt']) accessSync(resolve(process.argv[2], 'taffy', file), constants.R_OK);
  const training = JSON.parse(execFileSync(trainer, ['--capabilities'], {
    cwd, env, encoding: 'utf8', windowsHide: true, timeout: 30_000,
  }));
  assert.equal(training.cpu, true, 'Packaged trainer lacks CPU support');

  const server = await startBackend(backend, cwd, env);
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
    const encoder = await json(server.request('/api/v1/embedding', { origin }));
    assert.equal(encoder.ok, true);
    assert.equal(encoder.model, null, 'A fresh release must start with an empty encoder slot');
    const runtime = await json(server.request('/api/v1/runtime', { origin }));
    assert.equal(runtime.ok, true);
    assert.equal(runtime.compiled?.cpu, true, 'Packaged backend lacks CPU support');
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
