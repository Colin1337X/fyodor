import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

export function workspace(prefix, test) {
  const root = mkdtempSync(join(tmpdir(), prefix));
  try { test(root); } finally { rmSync(root, { recursive: true, force: true }); }
}

export function run(exe, args, { expected = 0, input = '', env = process.env, timeout = 10000 } = {}) {
  const result = spawnSync(resolve(exe), args, { input, timeout, env, encoding: 'utf8', windowsHide: true });
  if (result.error) throw result.error;
  assert.equal(result.status, expected, args.join(' ') + '\n' + result.stderr);
  return result.stdout.replaceAll('\r\n', '\n');
}

export const lines = text => text.replace(/\n$/, '').split('\n');
export function contains(output, ...strings) {
  for (const text of strings) assert(output.includes(text), 'Missing ' + JSON.stringify(text) + '\n' + output);
}

// Shared by the private Windows console and POSIX pseudo-terminal.
export const launcherSession = [
  ['', 'Choose 1-3 or q'],
  ['9\r', '2 (TUI)'],
  ['1\r', 'fyodor>'],
  ['doctor\r', 'Installed commands'],
  ["resource create note 'unterminated\r", 'Check quotes'],
  ['resource create note "A short note" "c:\\data\\한글"\r', '"revision":1'],
  ['overview --json\r', '"total":1'],
  ['menu\r', 'Choose 1-3 or q'],
];

// Frame raw input bytes and expected output separately for the POSIX helper.
export function pty(helper, tui, args, steps) {
  const chunks = [];
  for (const [input, expected] of steps) {
    const header = Buffer.alloc(4);
    header.writeUInt16LE(Buffer.byteLength(input));
    header.writeUInt16LE(Buffer.byteLength(expected), 2);
    chunks.push(header, Buffer.from(input), Buffer.from(expected));
  }
  chunks.push(Buffer.alloc(4));
  run(helper, [resolve(tui), ...args], { input: Buffer.concat(chunks), timeout: 38000 });
}
