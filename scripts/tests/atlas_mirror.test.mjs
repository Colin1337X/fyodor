import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import test from 'node:test';
import { mirrorStatus, mirrorTarget, publishMirror } from '../function_atlas/mirror.mjs';

const name = 'fyodor-function-atlas.html';
const template = readFileSync(new URL('../function_atlas/template.html', import.meta.url), 'utf8');

function workspace(t) {
  const dir = mkdtempSync(join(tmpdir(), 'fyodor mirror '));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const root = join(dir, 'source #1 & tools');
  const out = join(dir, 'atlas #2');
  mkdirSync(root);
  mkdirSync(out);
  return { root, out, dest: join(out, name) };
}

test('mirror publishes full pages, escapes paths and preserves the last good page', t => {
  const { root, dest, out } = workspace(t);
  const page = version => template.replaceAll('%%VERSION%%', version);
  publishMirror(root, dest, page('first'));
  publishMirror(root, dest, page('second'));
  const html = readFileSync(dest, 'utf8');
  assert.ok(html.includes('data-version="second"'));
  assert.ok(html.includes('source%20%231%20&amp;%20tools/'));
  assert.ok(html.includes('data-target="' + pathToFileURL(dest).href + '"'));
  assert.ok(html.includes('data-status="' + mirrorStatus(dest) + '"'));
  assert.notEqual(mirrorStatus(dest), mirrorStatus(join(root, name)));
  assert.throws(() => publishMirror(root, dest, 'incomplete'), /charset/);
  assert.equal(readFileSync(dest, 'utf8'), html);
  assert.deepEqual(readdirSync(out), [name]);
});

test('mirror refuses other filenames, the source page and unowned destinations', t => {
  const { root, dest, out } = workspace(t);
  for (const bad of [name, join(out, 'notes.html'), join(root, name)])
    assert.throws(() => mirrorTarget(root, bad), /absolute path/);
  publishMirror(root, dest, template);
  assert.throws(() => publishMirror(join(root, 'other'), dest, template), /Refusing/);
  writeFileSync(dest, 'unrelated file');
  assert.throws(() => publishMirror(root, dest, template), /Refusing/);
  assert.equal(readFileSync(dest, 'utf8'), 'unrelated file');
});
