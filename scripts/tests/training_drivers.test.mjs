import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import test from 'node:test';
import { integer, measured, numeric, readSteps, rounded, sha256 } from '../training_metrics.mjs';

const training = resolve(import.meta.dirname, '../benchmark_training.mjs');
const qlora = resolve(import.meta.dirname, '../benchmark_qlora.mjs');

// These tests stop before any execution of the trainer or GPU sampler.
function workspace(t) {
  const root = mkdtempSync(join(tmpdir(), 'fyodor driver '));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const path = name => join(root, name);
  function put(name, text) {
    mkdirSync(dirname(path(name)), { recursive: true });
    writeFileSync(path(name), text);
  }
  function run(script, args, expectedError) {
    const p = spawnSync(process.execPath, [script, ...args], {
      cwd: root, encoding: 'utf8', windowsHide: true, timeout: 10000,
    });
    assert.ifError(p.error);
    assert.equal(p.status, expectedError ? 1 : 0, p.stderr);
    if (expectedError) assert.match(p.stderr, expectedError);
    return p.stdout;
  }
  return { path, put, run };
}

test('both benchmark CLIs provide help without a trainer or model', t => {
  const { run } = workspace(t);
  assert.match(run(training, ['--help']), /TRAINER OUT .*--base FILE.*--compute cpu\|cuda/);
  assert.match(run(qlora, ['--help']), /TRAINER BASE OUT .*--jobs sft cpt dpo resume/);
});

test('training validates device and step counts before creating any evidence', t => {
  const { path, run } = workspace(t);
  run(training, ['unused', 'out', '--compute', 'unknown'], /Usage/);
  for (const [flag, value] of [['measure', '0'], ['warmup', '0.5'], ['measure', 'NaN']]) {
    run(training, ['unused', 'out', '--compute', 'cpu', '--' + flag, value], new RegExp(flag));
  }
  assert.equal(existsSync(path('out')), false);
});

test('training preserves changed inputs, partial trials and stale settings', t => {
  const { path, put, run } = workspace(t);
  for (const [file, contents, error] of [
    ['cpt-train.txt', 'edited', /Changed benchmark input/],
    ['settings.json', '{}', /Changed benchmark record/],
    ['native-pretrain-0/adam.ckpt', 'partial', /Incomplete trial/],
    ['native-pretrain-0/run.json', '{"command":[]}', /Settings changed/],
  ]) {
    const out = 'run-' + file.split('/').at(-1);
    put(out + '/' + file, contents);
    run(training, ['unused', out, '--compute', 'cpu'], error);
    assert.equal(readFileSync(path(out + '/' + file), 'utf8'), contents);
    assert.equal(existsSync(path(out + '/native-pretrain-0/stdout.log')), false);
  }
  put('base.gguf', 'GGUF-new');
  put('out/fixed-base.gguf', 'GGUF-old');
  run(training, ['unused', 'out', '--compute', 'cpu', '--base', 'base.gguf'], /Changed benchmark base/);
  assert.equal(readFileSync(path('out/fixed-base.gguf'), 'utf8'), 'GGUF-old');
});

test('QLoRA rejects invalid jobs, intervals, memory limits and conflicting flags', t => {
  const { path, run } = workspace(t);
  for (const [args, error] of [
    [['--jobs=sft', '--jobs', 'sft'], /Duplicate jobs/],
    [['--jobs=missing'], /Unknown job/],
    [['--jobs'], /Supply at least/],
    [['--steps', '2', '--warmup', '2'], /warmup/],
    [['--lr', '0'], /learning rate/],
    [['--rank', '1.25'], /rank/],
    [['--gpu-mib=-1'], /GPU cache/],
    [['--device-mib', '0'], /device memory/],
    [['--recompute', '--no-recompute'], /Usage/],
  ]) run(qlora, ['unused', 'missing.gguf', 'out', ...args], error);
  assert.equal(existsSync(path('out')), false);
});

test('QLoRA checks GGUF magic, pinned hashes and resume metadata before staging', t => {
  const { path, put, run } = workspace(t);
  const args = ['unused', 'model.gguf', 'out'];
  put('model.gguf', 'bad header');
  run(qlora, args, /Expected a GGUF/);
  put('model.gguf', 'GGUF-test');
  run(qlora, [...args, '--sha256', '0'.repeat(64)], /Unexpected model SHA-256/);
  assert.equal(existsSync(path('out')), false);
  put('out/sft/result.json', '{"base_sha256":"stale"}');
  run(qlora, [...args, '--jobs', 'resume'], /original SFT base/);
  const digest = sha256(path('model.gguf'), true);
  put('out/sft/result.json', JSON.stringify({ base_sha256: digest }));
  put('out/sft/command.json', '[]');
  run(qlora, [...args, '--jobs=resume'], /Missing SFT GPU cache/);
  assert.equal(existsSync(path('out/resume')), false);
  run(qlora, [...args, '--jobs', 'sft', 'dpo'], /EEXIST/);
  assert.equal(readFileSync(path('out/sft/command.json'), 'utf8'), '[]');
  assert.equal(existsSync(path('out/dpo')), false);
});

test('metric parsing distinguishes blanks, finite numbers and positive safe integers', () => {
  assert.equal(numeric('3e-05', 'rate'), 0.00003);
  for (const bad of [null, undefined, false, '', ' ', NaN, Infinity, '1e999']) {
    assert.throws(() => numeric(bad, 'loss'), /loss/);
  }
  assert.equal(integer('0', 'warmup', 0), 0);
  for (const bad of [0, -1, 1.5, '9007199254740992']) {
    assert.throws(() => integer(bad, 'tokens'), /tokens/);
  }
});

test('rounding keeps exact ties even without rounding near ties twice', () => {
  for (const [input, expected] of [
    [0.125, 0.12], [0.375, 0.38], [-0.125, -0.12], [-0.375, -0.38],
    [2.675, 2.67], [0.12500000000000003, 0.13],
  ]) assert.equal(rounded(input, 2), expected);
  assert.equal(rounded(0.03125, 4), 0.0312);
});

test('measurement skips warmup, counts supervised units and rejects incomplete metrics', t => {
  const { path, put } = workspace(t);
  const file = path('steps.csv');
  put('steps.csv', 'step,step_ms,tokens,loss_units,validation_loss\r\n1,99,90,20,\r\n2,2.5,8,1,\r\n3,1,4,2,0\r\n');
  const rows = readSteps(file);
  assert.equal(rows[0].validation_loss, '');
  assert.equal(rows[2].validation_loss, '0');
  assert.deepEqual(measured(rows, 1), { ms: 3.5, tokens: 12, units: 3 });
  assert.throws(() => measured(rows, 3), /No measured/);
  assert.throws(() => measured([{ ...rows[0], step_ms: '0' }], 0), /positive step/);
  put('steps.csv', 'step,step\n1,2');
  assert.throws(() => readSteps(file), /header/);
  put('steps.csv', 'step,tokens\n1');
  assert.throws(() => readSteps(file), /row 2/);
});
