import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import test from 'node:test';

const repo = resolve(import.meta.dirname, '../..');
const helper = join(repo, 'scripts/package_workbench.mjs');

function fixture(t) {
  const root = mkdtempSync(join(tmpdir(), 'fyodor pack '));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  function put(path, content = 'fixture') {
    const file = join(root, path);
    mkdirSync(dirname(file), { recursive: true });
    writeFileSync(file, content);
    return file;
  }
  function reject(pattern, extra = []) {
    const result = spawnSync(process.execPath, [helper, '--root', '.', '--out', 'new folder',
      '--server', 'server', ...extra], { cwd: root, encoding: 'utf8', windowsHide: true });
    assert.equal(result.status, 1, result.stderr);
    assert.match(result.stderr, pattern);
  }
  return { root, put, reject };
}

test('legacy runtimes stop staging before any files are overwritten', t => {
  const { put, reject } = fixture(t);
  const marker = put('new folder/Start-Fyodor-CLI.cmd');
  for (const legacy of ['training/runner.py', 'fyodor-train-bridge.exe']) {
    const old = put('new folder/backend/' + legacy);
    reject(/previous training runtime/);
    assert.equal(readFileSync(marker, 'utf8'), 'fixture');
    assert.equal(readFileSync(old, 'utf8'), 'fixture');
    rmSync(join(dirname(marker), 'backend'), { recursive: true });
  }
});

test('a stale server in the output cannot mask a missing source executable', t => {
  const { put, reject } = fixture(t);
  put('server/llama-server-impl.dll');
  put('new folder/backend/llama-server/llama-server.exe');
  reject(/Missing llama-server.exe/);
});

test('Companion-free staging omits companions and rejects leftover scripts', t => {
  const { root, put, reject } = fixture(t);
  put('server/llama-server.exe');
  put('cuda23/fyodor.exe');
  put('cuda23/fyodor-tui.exe');
  // Stop at the first missing native binary after launchers have been copied.
  reject(/fyodor-train\.exe/, ['--no-companions']);
  const out = join(root, 'new folder');
  assert.equal(existsSync(join(out, 'Start-Fyodor-CLI.cmd')), true);
  assert.equal(existsSync(join(out, 'Start-Fyodor-Companion.cmd')), false);
  assert.equal(existsSync(join(out, 'backend/companions')), false);
  const old = put('new folder/backend/companions/local.py', 'keep');
  reject(/previously staged companions/, ['--no-companions']);
  assert.equal(readFileSync(old, 'utf8'), 'keep');
});

test('revision and stock DLLs are verified before compiling chat', t => {
  const { root, put, reject } = fixture(t);
  put('server/llama-server.exe');
  put('server/cublasLt64_13.dll');
  for (const name of ['fyodor','fyodor-tui','fyodor-train','fyodor-backend','fyodor-plan','fyodor-bench']) {
    put('cuda23/' + name + '.exe', ['fyodor', 'fyodor-tui'].includes(name) ? 'fyodor_agent.mjs neutrino_fyodor.mjs' : 'fixture');
  }
  put('split/desktop-snow/backend/split.dll');
  put('split/desktop-snow/backend/font-licenses.txt', 'outdated');
  put('integration.json', JSON.stringify({ control: repo }));
  const stock = 'parity/stock/';
  put(stock + 'build.json', JSON.stringify({ revision: 'stale' }));
  reject(/matching upstream checkout/);
  const revision = execFileSync('git', ['-C', repo, 'rev-parse', 'HEAD'], { encoding: 'utf8' }).trim();
  put(stock + 'llama.dll');
  put(stock + 'build.json', JSON.stringify({ revision, dlls: { 'llama.dll': '0'.repeat(64) } }));
  reject(/Stock DLL mismatch at llama\.dll/);
  const target = join(root, 'new folder/backend');
  assert.equal(existsSync(join(target, 'llama.cpp/llama.dll')), false);
  for (const notice of ['theme-licenses.txt', 'font-licenses.txt']) {
    assert.deepEqual(readFileSync(join(target, notice)), readFileSync(join(repo, 'frontend/public', notice)));
  }
  for (const file of ['fyodor-train.exe', 'cublasLt64_13.dll', 'split.dll']) {
    assert.equal(readFileSync(join(target, file), 'utf8'), 'fixture');
  }
});

test('stale launchers and local companion runtimes fail before staging', t => {
  const { put, reject } = fixture(t);
  put('server/llama-server.exe');
  put('cuda23/fyodor.exe', 'fyodor_agent.py neutrino_fyodor.py');
  const marker = put('new folder/Start-Fyodor-CLI.cmd', 'unmodified');
  reject(/Rebuild cuda23\/fyodor\.exe/);
  reject(/Rebuild cuda23\/fyodor\.exe/, ['--no-companions']);
  for (const path of ['node.exe','venv/config','__pycache__/old.pyc','fyodor_agent.py']) {
    const file = put('new folder/backend/companions/' + path);
    reject(/previous companion runtime/);
    assert.equal(readFileSync(file, 'utf8'), 'fixture');
    rmSync(join(dirname(marker), 'backend'), { recursive: true });
  }
  assert.equal(readFileSync(marker, 'utf8'), 'unmodified');
});

test('workbench refuses nested modules and interpreter DLLs without deleting local files', t => {
  const { put, reject } = fixture(t);
  for (const path of ['backend/companions/tools/custom.py', 'backend/llama-server/python313.dll',
                      'llama/python3.zip', 'lib/libpython3.11.so.1.0', 'lib/site-packages/keep.txt']) {
    const file = put('new folder/' + path);
    reject(/Python resource/);
    assert.equal(readFileSync(file, 'utf8'), 'fixture');
    rmSync(file);
  }
});

test('split staging never copies an interpreter from a DLL source directory', t => {
  const { root, put, reject } = fixture(t);
  put('server/llama-server.exe');
  for (const name of ['fyodor','fyodor-tui','fyodor-train','fyodor-backend','fyodor-plan','fyodor-bench']) {
    put('cuda23/' + name + '.exe');
  }
  put('split/desktop-snow/backend/python312.dll');
  reject(/Python resource.*python312\.dll/, ['--no-companions']);
  assert.equal(existsSync(join(root, 'new folder/backend/python312.dll')), false);
});
