// Compare native CUDA graph replay with eager execution on identical inputs.
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { integer, numeric, readSteps } from '../../scripts/training_metrics.mjs';

const trainer = resolve(process.argv[2]);
const capabilities = JSON.parse(execFileSync(trainer, ['--capabilities'], {
  encoding: 'utf8', timeout: 30_000, windowsHide: true,
}));
assert.equal(typeof capabilities.cuda, 'boolean', 'Missing CUDA capability');
if (!capabilities.cuda) {
  console.log('CUDA training device unavailable');
  process.exit(77);
}

function run(root, mode, data, accumulation, graphs) {
  const prefix = join(root, [mode, accumulation, graphs].join('-'));
  const output = prefix + '.gguf', checkpoint = prefix + '.ckpt', metrics = prefix + '.csv';
  const args = [
    '--compute', 'cuda', '--mode', mode, '--steps', '8', '--data', data,
    '--output', output, '--checkpoint', checkpoint, '--metrics', metrics,
    '--dimension', '64', '--ff', '128', '--layers', '1', '--heads', '4',
    '--kv-heads', '2', '--context', '32', '--seed', '23', '--accumulate', String(accumulation),
    '--device-memory-mib', '64', '--eval-data', data, '--eval-records', '1', '--eval-every', '2',
  ];
  if (mode !== 'pretrain') args.push('--base', join(root, 'pretrain-1-0.gguf'), '--rank', '4');
  const env = { ...process.env, NYA_TRAIN_BATCH_TRACE: '1', NYA_TRAIN_CUDA_GRAPHS: String(graphs) };
  delete env.NYA_TRAIN_PROFILE;
  delete env.NYA_CUDA_REFERENCE;
  const result = spawnSync(trainer, args, { env, timeout: 40_000, encoding: 'utf8', windowsHide: true });
  if (result.error) throw result.error;
  assert.equal(result.status, 0, [args.join(' '), result.stdout, result.stderr].join('\n'));
  const trace = /cuda_batch captures=(\d+) replays=(\d+)/.exec(result.stderr);
  assert.ok(trace, result.stderr);
  assert.deepEqual(trace.slice(1).map(Number), graphs && accumulation === 1 ? [6, 10] : [0, 0], result.stderr);

  const rows = readSteps(metrics);
  assert.equal(rows.length, 8);
  for (const row of rows) {
    assert.equal(row.timing_source, 'cuda_events');
    assert.ok('loss' in row && 'validation_loss' in row, 'Missing training or evaluation column');
    assert.equal(integer(row.microbatches, 'microbatches'), accumulation);
    assert.ok(integer(row.device_peak_bytes, 'GPU peak') <= integer(row.device_capacity_bytes, 'GPU capacity'));
    for (const field of ['forward_ms', 'backward_ms', 'optimizer_ms', 'step_ms', 'gradient_norm']) {
      assert.ok(numeric(row[field], field) > 0, JSON.stringify(row));
    }
  }
  return {
    output: readFileSync(output),
    checkpoint: readFileSync(checkpoint),
    steps: rows.map(row => [row.loss, row.validation_loss, row.gradient_norm]),
  };
}

const root = mkdtempSync(join(tmpdir(), 'fyodor-batch-'));
try {
  const corpus = join(root, 'corpus.txt'), sft = join(root, 'sft.tsv'), dpo = join(root, 'dpo.tsv');
  writeFileSync(corpus, 'abcacba'.repeat(12));
  // Equal shapes can have different targets, masks and DPO reference margins.
  const records = [
    ['abc', 'acbacb'.repeat(3), 'cbabc'.repeat(3)],
    ['acabca', 'baccb'.repeat(3), 'bbca'.repeat(3)],
    ['aa', 'bbc', 'cc'],
  ];
  for (const [file, width] of [[sft, 2], [dpo, 3]]) {
    writeFileSync(file, records.map(row => row.slice(0, width).join('\t') + '\n').join(''));
  }
  for (const [mode, data, accumulation] of [
    ['pretrain', corpus, 1], ['cpt', corpus, 1], ['sft', sft, 1], ['dpo', dpo, 1], ['sft', sft, 2],
  ]) {
    const eager = run(root, mode, data, accumulation, 0);
    const recorded = run(root, mode, data, accumulation, 1);
    const test = mode + ' accumulation ' + accumulation;
    assert.deepEqual(recorded.steps, eager.steps, test);
    assert.ok(recorded.output.equals(eager.output), test + ' GGUF mismatch');
    assert.ok(recorded.checkpoint.equals(eager.checkpoint), test + ' checkpoint mismatch');
    console.log(test, 'exact replay passed');
  }
} finally {
  rmSync(root, { recursive: true, force: true });
}
