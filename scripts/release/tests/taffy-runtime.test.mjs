import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { checkTaffyRuntime } from '../taffy-runtime.mjs';

function bundle(t, ...names) {
  const dir = mkdtempSync(join(tmpdir(), 'taffy-check-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  for (const name of ['LICENSE.txt', ...names]) writeFileSync(join(dir, name), 'fixture');
  return dir;
}

test('CPU-only bundles work on all platforms and require the CPU runtime', t => {
  for (const [platform, cpu] of Object.entries({ linux: 'libtaffy.so', darwin: 'libtaffy.dylib', win32: 'taffy.dll' })) {
    const dir = bundle(t, cpu);
    assert.equal(checkTaffyRuntime(dir, platform, '0'), false);
    assert.throws(() => checkTaffyRuntime(dir, platform, '1'), /Unexpected Taffy CUDA/);
    assert.throws(() => checkTaffyRuntime(bundle(t), platform), /Incomplete/);
  }
});

test('Linux CUDA adds only the split companion', t => {
  const pair = ['libtaffy.so', 'libtaffy-cuda.so'];
  const dir = bundle(t, ...pair);
  assert.equal(checkTaffyRuntime(dir, 'linux', '1'), true);
  assert.throws(() => checkTaffyRuntime(dir, 'linux', '0'), /Unexpected Taffy CUDA/);
  assert.throws(() => checkTaffyRuntime(bundle(t, ...pair, 'libcudart.so'), 'linux'), /Incomplete/);
  writeFileSync(join(dir, 'libtaffy-cuda.so'), '');
  assert.throws(() => checkTaffyRuntime(dir, 'linux'), /empty/);
});

test('Windows CUDA requires one complete matching vendor runtime', t => {
  const pair = ['taffy.dll', 'taffy-cuda.dll'];
  const vendor = major => ['cudart', 'cublas', 'cublasLt'].map(name => name + '64_' + major + '.dll');
  for (const major of [12, 13]) {
    const files = [...pair, ...vendor(major)];
    assert.equal(checkTaffyRuntime(bundle(t, ...files), 'win32'), true);
    for (const missing of files) {
      const dir = bundle(t, ...files.filter(name => name !== missing));
      assert.throws(() => checkTaffyRuntime(dir, 'win32'), /Incomplete/);
    }
  }
  const mixed = bundle(t, ...pair, 'cudart64_12.dll', ...vendor(13).slice(1));
  assert.throws(() => checkTaffyRuntime(mixed, 'win32'), /Incomplete/);
});
