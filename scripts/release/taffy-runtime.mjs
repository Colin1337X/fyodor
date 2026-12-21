import assert from 'node:assert/strict';
import { readdirSync, statSync } from 'node:fs';
import { join } from 'node:path';

// Inspect the package even on machines without a CUDA driver. Windows ships
// one matching set of vendor DLLs. Linux uses the installed toolkit.
export function checkTaffyRuntime(directory, platform, expected) {
  const cpu = { win32: 'taffy.dll', darwin: 'libtaffy.dylib', linux: 'libtaffy.so' }[platform];
  const cuda = { win32: 'taffy-cuda.dll', linux: 'libtaffy-cuda.so' }[platform];
  assert.ok(cpu, 'Unsupported Taffy release platform');
  assert.ok([undefined, '0', '1'].includes(expected), 'FYODOR_EXPECT_TAFFY_CUDA must be 0 or 1');
  const names = readdirSync(directory, { withFileTypes: true }).map(entry => {
    assert.ok(entry.isFile() && statSync(join(directory, entry.name)).size > 0,
      'Unexpected or empty Taffy file: ' + entry.name);
    return entry.name;
  });
  const required = [cpu, 'LICENSE.txt'];
  const hasCuda = names.includes(cuda);
  if (hasCuda) {
    required.push(cuda);
    if (platform === 'win32') {
      const major = names.includes('cudart64_13.dll') ? 13 : 12;
      for (const library of ['cudart', 'cublas', 'cublasLt']) required.push(library + '64_' + major + '.dll');
    }
  }
  assert.deepEqual(names.sort(), required.sort(), 'Incomplete or unexpected Taffy runtime');
  if (expected !== undefined) assert.equal(hasCuda, expected === '1', 'Unexpected Taffy CUDA package');
  return hasCuda;
}
