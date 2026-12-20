import assert from 'node:assert/strict';
import { closeSync, openSync, readdirSync, readFileSync, readSync } from 'node:fs';
import { join, resolve } from 'node:path';
import test from 'node:test';

const root = resolve(import.meta.dirname, '../..');
const ignored = /^(?:\.git|\.tools|\.cache|\.venv|venv|node_modules|__pycache__|vendor|dist|target|build(?:[-_].*)?)$/i;
const source = /\.(?:py[wi]?|pyx|pyd|pyc|pyo)$/i;
const manifest = /^(?:pyproject\.toml|pipfile(?:\.lock)?|(?:poetry|pdm|uv)\.lock|tox\.ini|\.python-version|(?:.+[-_.])?requirements(?:[-_.].+)?\.(?:txt|in|lock))$/i;
const shell = /\.(?:cmd|bat|ps1|psm1|sh|bash|zsh|ya?ml|cmake)$|^(?:CMakeLists\.txt|Makefile|Dockerfile|package\.json)$/i;
const program = /\.(?:[cm]?[jt]sx?|rs|c|cc|cpp|cu|h|hpp|inc|cs)$/i;

// Match an invocation, not mentions in prompts, syntax highlighters or packaging cleanup lists.
const command = /(?:^|[;&|(]|\bCOMMAND\s+)\s*(?:[@&-]\s*)?(?:(?:exec|call|env|sudo|run:|start-process(?:\s+-filepath)?)\s+)*["']?(?:[^"'\r\n;|&]*[\\/])?(?:pythonw?|pypy|py|pip)(?:\d+(?:\.\d+)*)?(?:\.exe)?(?=["'\s)]|$)/i;
const launch = /(?:^|[\s.;{=(])(?:spawn(?:Sync)?|exec(?:File)?(?:Sync)?|system|popen|Command::new|Process\.Start|CreateProcess[WA]?)\s*\(\s*(?:NULL\s*,\s*)?L?["'\x60]([^"'\x60\r\n]+)/ig;
const shebang = /^\uFEFF?#![^\r\n]*\b(?:pythonw?|pypy)(?:\d+(?:\.\d+)*)?(?:\.exe)?\b/i;

function invokes(name, text) {
  if (shebang.test(text)) return true;
  if (name === 'package.json') return Object.values(JSON.parse(text).scripts ?? {}).some(s => command.test(s));
  if (shell.test(name) || !name.includes('.')) {
    const cmake = /\bfind_package\s*\(\s*Python(?:Interp|Libs|[23])?\b|\bCOMMAND\s+\$\{Python\w*_EXECUTABLE\}/i;
    return text.split(/\r?\n/).some(line =>
      !/^\s*(?:#|rem\b|::)/i.test(line) && (cmake.test(line) || command.test(line)));
  }
  for (const [, executable] of text.matchAll(launch)) if (command.test(executable)) return true;
  return false;
}

function requiresPython(name, path) {
  if (source.test(name) || manifest.test(name)) return true;
  if (/^(?:stderr|stdout)$|\.(?:md|csv|log|out|txt|stderr|stdout|patch|jsonl?|stop|ready)$/i.test(name)
      && !shell.test(name)) return false;
  if (shell.test(name) || program.test(name) || !name.includes('.')) {
    return invokes(name, readFileSync(path, 'utf8'));
  }
  // An executable script can use any extension. Inspect only the first line of unknown formats.
  const fd = openSync(path, 'r');
  try {
    const head = Buffer.alloc(256);
    return shebang.test(head.toString('utf8', 0, readSync(fd, head)));
  } finally {
    closeSync(fd);
  }
}

test('Fyodor sources, benchmarks and launchers do not require a Python interpreter', () => {
  const hits = [];
  // Walk actual files so unstaged removals and exported trees work without a Git index.
  function visit(dir) {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const { name } = entry;
      const path = join(dir, name);
      if (entry.isDirectory()) {
        if (!ignored.test(name)) visit(path);
      } else if (entry.isFile() && requiresPython(name, path)) hits.push(path.slice(root.length + 1));
    }
  }
  visit(root);
  assert.deepEqual(hits, []);
});

test('the guard distinguishes executable commands from examples and cleanup checks', () => {
  for (const name of ['main.py', 'ui.pyw', 'api.PYI', 'requirements-dev.txt', 'pyproject.toml']) {
    assert.ok(source.test(name) || manifest.test(name), name);
  }
  for (const [file, text] of [
    ['tool', '#!/usr/bin/env -S python3.12 -u'],
    ['run.ps1', '& "D:/old tools/Scripts/python.exe" -m pip install'],
    ['run.cmd', '@py -3 script.py'],
    ['CMakeLists.txt', 'find_package(Python3 REQUIRED)'],
    ['check.cmake', 'execute_process(COMMAND python -m pytest)'],
    ['package.json', '{"scripts":{"test":"python -m pytest"}}'],
    ['cli.mjs', 'spawnSync("python3", args)'],
    ['native.rs', 'Command::new("python")'],
  ]) assert.ok(invokes(file, text), file);
  assert.ok(!invokes('syntax.js', 'highlightCode(text, "python")'));
  assert.ok(!invokes('clean.mjs', 'unlinkSync("old_runner.py")'));
  assert.ok(!invokes('tests.cmd', 'rem python old.py'));
});
