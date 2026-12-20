import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import test from 'node:test';
import { compare } from '../../backend/benchmarks/train_compare.mjs';
import { readJson, sha256 } from '../training_metrics.mjs';

const driver = resolve(import.meta.dirname, '../../backend/benchmarks/train_compare.mjs');
const native = process.env.FYODOR_TEST_TRAINER;
const option = (command, key) => command[command.indexOf('--' + key) + 1];

function workspace(t, trainer = driver) {
  const dir = mkdtempSync(join(tmpdir(), 'fyodor paired training '));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const out = join(dir, 'new output');
  const args = [
    '--before', trainer, '--after', trainer, '--output', out,
    '--repetitions', '2', '--steps', '3', '--warmup', '1',
  ];
  return { dir, out, args };
}

function simulate(command, log, env) {
  assert.equal(env.NYA_COMPUTE, 'cpu');
  assert.equal(env.NYA_TRAIN_PROFILE, undefined);
  const ms = log.endsWith('-1-before.log') ? 4 : 2;
  const csv = [
    'step,loss,tokens,forward_ms,backward_ms,optimizer_ms,step_ms,tokens_per_second,graph_bytes',
    '1,7,999,10,20,30,100,9990,400',
    '2,6,3,0.1,0.2,0.3,' + ms + ',100,200',
    '3,5,5,0.3,0.4,0.5,' + ms + ',200,100',
  ];
  writeFileSync(log, 'test trainer');
  writeFileSync(option(command, 'metrics'), csv.join('\r\n'));
  writeFileSync(option(command, 'output'), 'GGUF-test');
  writeFileSync(option(command, 'checkpoint'), 'checkpoint');
}

test('paired CPU runs alternate, omit warmup only from timing and keep evidence', t => {
  const { out, args } = workspace(t);
  const result = compare([...args, '--workload', 'tail', 'small', 'tail'], simulate);
  assert.deepEqual(readJson(join(out, 'metadata.json')), result);
  assert.equal(result.corpus_sha256, sha256(join(out, 'corpus.txt')));
  assert.equal(result.executables.before.sha256, sha256(driver));
  assert.equal(result.runs.length, 8);
  assert.equal(result.summary.length, 4);
  assert.deepEqual(result.runs.slice(0, 4).map(r => r.version), ['before', 'after', 'after', 'before']);
  const run = result.runs[0];
  assert.equal(option(run.command, 'dimension'), '68');
  assert.equal(option(run.command, 'context'), '31');
  assert.equal(run.first_loss, 7);
  assert.equal(run.last_loss, 5);
  assert.equal(run.graph_bytes, 400);
  assert.equal(run.forward_ms, 0.2);
  assert.equal(run.tokens_per_second, 2000);
  assert.equal(result.summary[0].tokens_per_second.mean, 1500);
  assert.equal(result.summary[0].tokens_per_second.sample_sd, Math.sqrt(500000));
  assert.equal(result.summary[1].tokens_per_second.sample_sd, 0);
  for (const ext of ['csv', 'log']) assert.ok(existsSync(join(out, run.name + '.' + ext)));
  for (const ext of ['gguf', 'ckpt']) assert.ok(!existsSync(join(out, run.name + '.' + ext)));
  assert.throws(() => compare(args, simulate), /EEXIST/);
  assert.deepEqual(readJson(join(out, 'metadata.json')), result);
});

test('reject invalid settings before creating output', t => {
  const { out, args } = workspace(t);
  for (const [flags, message] of [
    [['--repetitions', '1'], /repetitions/],
    [['--warmup', '3'], /warmup/],
    [['--steps', '2.5'], /steps/],
    [['--steps', '0x10'], /steps/],
    [['--repetitions', '1e9'], /repetitions/],
    [['--workload', 'missing'], /workload/],
    [['--workload', 'tail', '--base', 'model.gguf'], /--base/],
  ]) assert.throws(() => compare([...args, ...flags], simulate), message);
  assert.equal(existsSync(out), false);
});

test('reject changed outputs, warmup loss and bad metrics, preserving failed artifacts', t => {
  for (const [key, from, to, reason] of [
    ['output', 'GGUF-test', 'GGUF-other', /differs/],
    ['checkpoint', 'checkpoint', 'new state', /differs/],
    ['metrics', '1,7,', '1,8,', /differs/],
    ['metrics', '1,7,999', '1,7,998', /differs/],
    ['metrics', '2,6,3', '2,6,4', /differs/],
    ['metrics', '2,6,', '2,NaN,', /loss/],
    ['metrics', '2,6,3', '2,6,0', /tokens/],
    ['metrics', '3,5,', '2,5,', /step/],
  ]) {
    const { out, args } = workspace(t);
    assert.throws(() => compare(args, (command, log, env) => {
      simulate(command, log, env);
      if (log.endsWith('after.log')) {
        const path = option(command, key);
        writeFileSync(path, readFileSync(path, 'utf8').replace(from, to));
      }
    }), reason);
    assert.equal(readJson(join(out, 'metadata.json')).runs.length, 1);
    assert.ok(existsSync(join(out, 'small-0-after.ckpt')));
  }
});

test('failed metadata publication retains previous hashes and the current trial artifacts', t => {
  const { out, args } = workspace(t);
  const metadata = join(out, 'metadata.json');
  assert.throws(() => compare(args, (command, log, env) => {
    simulate(command, log, env);
    if (log.endsWith('after.log')) writeFileSync(metadata + '.' + process.pid + '.tmp', 'busy');
  }), /EEXIST/);
  const { runs } = readJson(metadata);
  assert.equal(runs.length, 1);
  for (const [ext, key] of [['gguf', 'model_sha256'], ['ckpt', 'checkpoint_sha256']]) {
    assert.equal(runs[0][key], sha256(join(out, 'small-0-after.' + ext)));
  }
});

test('native CLI reproduces seeded pretraining and rank-2 CPT on a tiny GGUF', {
  skip: !native && 'Set FYODOR_TEST_TRAINER to a native fyodor-train executable',
}, t => {
  const { dir, out, args } = workspace(t, native);
  const run = (exe, argv) => execFileSync(exe, argv, { windowsHide: true, timeout: 60000 });
  run(process.execPath, [driver, ...args, '--workload', 'small']);
  const model = join(dir, 'tiny base.gguf');
  run(native, [
    '--data', join(out, 'corpus.txt'), '--output', model, '--steps', '1', '--dimension', '64',
    '--layers', '1', '--ff', '176', '--heads', '4', '--kv-heads', '2', '--context', '32',
  ]);
  const cpt = join(dir, 'rank 2');
  run(process.execPath, [driver, ...args.map(arg => arg === out ? cpt : arg), '--base', model]);
  for (const folder of [out, cpt]) {
    const { base_model, runs, summary } = readJson(join(folder, 'metadata.json'));
    assert.equal(runs.length, 4);
    assert.equal(summary.length, 2);
    assert.ok(runs.every(row => row.tokens_per_second > 0));
    assert.equal(new Set(runs.map(row => row.model_sha256)).size, 1);
    assert.equal(new Set(runs.map(row => row.checkpoint_sha256)).size, 1);
    if (folder === cpt) {
      assert.equal(base_model.sha256, sha256(model, true));
      assert.equal(option(runs[0].command, 'mode'), 'cpt');
      assert.equal(option(runs[0].command, 'rank'), '2');
    }
  }
});
