import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import test from 'node:test';

const repo = resolve(import.meta.dirname, '../..');
const script = join(repo, 'backend/tests/training_benchmark_parity.mjs');
const current = join(repo, 'backend/training/native-5060-ti.json');
const archive = join(repo, 'backend/training/rtx-5060-ti.json');
const read = path => JSON.parse(readFileSync(path, 'utf8'));

function workspace(t) {
  const dir = mkdtempSync(join(tmpdir(), 'fyodor parity '));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
}

function compare(path, ...args) {
  return spawnSync(process.execPath, [script, '--compare', path, archive, ...args],
    { encoding: 'utf8', windowsHide: true });
}

test('offline comparison matches saved cases and never overwrites a report', t => {
  const output = join(workspace(t), 'comparison.json');
  const first = compare(current, '--out', output);
  assert.equal(first.status, 0, first.stderr);
  const report = read(output);
  const previous = read(archive).results;
  assert.equal(report.comparisons.length, previous.length);
  for (const [i, item] of report.comparisons.entries()) {
    assert.equal(item.archive_backend, previous[i].backend);
    assert.equal(item.case, previous[i].case);
    assert.equal(item.native_over_archive, item.native_tokens_per_second / previous[i].tokens_per_second);
  }
  const second = compare(current, '--out', output);
  assert.notEqual(second.status, 0);
  assert.match(second.stderr, /EEXIST/);
  assert.deepEqual(read(output), report);
});

test('different bases, shapes, token counts, duplicate cases and bad metrics cannot be compared', t => {
  const input = join(workspace(t), 'modified.json');
  for (const [change, message] of [
    [data => { data.settings.base_sha256 = '0'.repeat(64); }, /base hash|base GGUFs/],
    [data => { data.settings.shape[1] = '256'; }, /Incompatible benchmark shape/],
    [data => { data.results[1].measured_tokens++; }, /Token count mismatch/],
    [data => { data.results[2] = data.results[1]; }, /all seven native cases/],
    [data => { data.results[0].tokens_per_second = 0; }, /Invalid rate/],
    [data => { data.results[0].validation = null; }, /Invalid pretrain-0 validation/],
  ]) {
    const data = read(current);
    change(data);
    writeFileSync(input, JSON.stringify(data));
    const result = compare(input);
    assert.notEqual(result.status, 0);
    assert.match(result.stderr, message);
  }
});
