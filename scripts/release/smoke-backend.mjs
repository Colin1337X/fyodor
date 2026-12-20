// Exercise the extracted release binaries from an empty working directory.
// Native HTTP keeps the ephemeral loopback credential out of console output.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { accessSync, constants, mkdtempSync, rmSync } from 'node:fs';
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
  const training = JSON.parse(execFileSync(trainer, ['--capabilities'], {
    cwd, env, encoding: 'utf8', windowsHide: true, timeout: 30_000,
  }));
  assert.equal(training.cpu, true, 'Packaged trainer lacks CPU support');

  const server = await startBackend(backend, cwd, env);
  try {
    const origin = process.platform === 'win32' ? 'http://tauri.localhost' : 'tauri://localhost';
    const reply = await server.request('/api/v1/capabilities', { origin });
    assert.equal(reply.headers['access-control-allow-origin'], origin, 'Desktop origin was rejected');
    const capabilities = await json(reply);
    assert.equal(capabilities.ok, true);
    assert.equal(capabilities.api?.native, '/api/v1');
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
console.log('Packaged trainer, CPU backend, authenticated Tauri requests and shutdown passed.');
