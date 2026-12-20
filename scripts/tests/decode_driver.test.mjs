import assert from 'node:assert/strict';
import { readFileSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { ids_hash, json, save } from '../bench_common.mjs';
import { drive } from '../bench_driver.mjs';
import { summary } from '../monitor_split.mjs';

function scratch(t) {
  const folder = mkdtempSync(join(tmpdir(), 'fyodor driver '));
  t.after(() => rmSync(folder, { recursive: true, force: true }));
  return folder;
}

test('invalid token IDs cannot alias a valid output hash', () => {
  for (const bad of [-1, 3.5, null, '2', 2 ** 31, Number.NaN])
    assert.throws(() => ids_hash([1, bad]), /Invalid token ID/);
});

test('model timestamps survive a manifest round trip to the nanosecond', (t) => {
  const path = join(scratch(t), 'manifest.json');
  const modified = 1795857996663739600n;
  save(path, { modified });
  assert.equal(json(path).modified, modified);
  assert.match(readFileSync(path, 'utf8'), /"modified": 1795857996663739600\b/);
});

test('trace tolerates an unfinished final record and rejects a PID change or a second exit', (t) => {
  const path = join(scratch(t), 'trace.jsonl');
  const start = { pid: 1, event: 'sample', elapsed_s: 0, utc: 'start', page_faults: 4294967295 };
  const end = { ...start, event: 'exit', elapsed_s: 2, utc: 'end', exit_code: 0, page_faults: 1 };
  const trace = (...rows) => rows.map((row) => JSON.stringify(row) + '\n').join('');
  writeFileSync(path, trace(start) + '{"event":');
  assert.equal(summary(path).exited, false);
  writeFileSync(path, trace(start, end));
  assert.equal(summary(path).counters.page_faults.delta, 2);
  for (const rows of [
    [start, { ...end, pid: 2 }],
    [start, end, end],
    [start, { ...end, elapsed_s: -1 }],
  ]) {
    writeFileSync(path, trace(...rows));
    assert.throws(() => summary(path), /chronological/);
  }
});

// Exercise the production pipe, process sampler, prompt routing and failure
// journal without running a model. Only the live sampler requires Windows.
test(
  'driver records raw outputs and invalid rows even if validation aborts',
  {
    skip: process.platform !== 'win32' || process.env.FYODOR_TEST_DECODE_CAPTURE !== '1',
    timeout: 30000,
  },
  async (t) => {
    const out = scratch(t),
      data = { attempts: [], errors: [] };
    const worker = [
      "const reader = require('node:readline').createInterface({input:process.stdin})",
      "reader.on('line', line=>{console.error('round '+line); console.log(JSON.stringify({ids:[+line]}))})",
      "reader.on('close',()=>setTimeout(()=>{},400))",
    ].join(';\n');
    await assert.rejects(
      drive({
        out,
        exe: process.execPath,
        args: ['-e', worker],
        env: process.env,
        data,
        jobs: [1, 2].map((round) => ({ name: 'fixture', round })),
        prefix: 'raw',
        prompt: (job) => job.round + '\n',
        validate: ({ row, ids, log }) => {
          assert.deepEqual(ids, [row.round]);
          assert.ok(log.includes('round ' + row.round));
          if (row.round === 2) throw new Error('intentional mismatch');
          Object.assign(row, { rate: 1, p95_ms: 1000 });
        },
        report: (dir, record) => save(join(dir, 'report.json'), record),
      }),
      /intentional mismatch/,
    );
    assert.deepEqual(data.errors, []);
    assert.equal(data.monitor.exited, true);
    assert.deepEqual(
      data.attempts.map((r) => r.valid),
      [true, false],
    );
    assert.equal(json(join(out, 'report.json')).attempts[1].error, 'intentional mismatch');
    assert.deepEqual(json(join(out, 'raw-01.json')).ids, [2]);
    assert.equal(readFileSync(join(out, 'attempts.jsonl'), 'utf8').trim().split('\n').length, 2);
  },
);
