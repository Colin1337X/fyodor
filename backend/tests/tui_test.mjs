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
