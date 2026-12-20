// Check the native trainer's QLoRA CLI before loading a base or initializing CUDA.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { test } from 'node:test';

const trainer = resolve(process.argv[2]);

function fixture(t) {
  const cwd = mkdtempSync(join(tmpdir(), 'fyodor-options-'));
  t.after(() => rmSync(cwd, { recursive: true, force: true }));
  const dest = join(cwd, 'adapter.gguf');
  const base = [
    '--backend', 'native', '--compute', 'cuda', '--threads', '1', '--data', 'input.tsv',
    '--output', dest, '--base', 'model.gguf', '--mode', 'sft',
  ];

  function invoke(args, status) {
    const result = spawnSync(trainer, args, { cwd, encoding: 'utf8', timeout: 15_000, windowsHide: true });
    if (result.error) throw result.error;
    assert.equal(result.status, status, [args.join(' '), result.stdout, result.stderr].join('\n'));
    return result;
  }

  function config(args) {
    // A valid command with a missing base prints its budgets then exits with 1.
    // Parser rejections exit with 2 instead.
    const { stderr, stdout } = invoke(args, 1);
    assert.match(stderr, /cannot read QLoRA base/);
    assert.ok(!existsSync(dest));
    const match = /^qlora_config=(.+)$/m.exec(stdout);
    assert.ok(match, stdout);
    return JSON.parse(match[1]);
  }

  return { base, config, dest, invoke };
}

test('only the native training backend is available', t => {
  const { invoke } = fixture(t);
  for (const args of [['--backends'], ['--backend', 'native', '--backends']]) {
    assert.deepEqual(JSON.parse(invoke(args, 0).stdout), { native: true });
  }
  assert.match(invoke(['--help'], 0).stdout, /--qlora/);
  invoke(['--backend', 'native', '--help'], 0);
  for (const backend of ['pytorch', 'tensorflow', 'missing']) invoke(['--backend', backend, '--help'], 2);
});

test('QLoRA defaults, memory budgets, resume and recomputation', t => {
  const { base, config } = fixture(t);
  const defaults = config(['--qlora', ...base]);
  assert.deepEqual(defaults, config([...base.slice(2), '--qlora']));
  const { learning_rate, ...settings } = defaults;
  assert.ok(Number.isFinite(learning_rate) && Math.abs(learning_rate - 0.00003) <= 5e-11);
  assert.deepEqual(settings, {
    rank: 4, context: 96, cpu_mib: 12288, gpu_mib: 7168,
    device_memory_mib: 12288, memory_mib: 4096, recompute: 'auto',
  });
  assert.equal(config([...base, '--qlora', '--device-memory-mib', '4096']).gpu_mib, 3072);
  assert.equal(config([...base, '--qlora', '--resume', 'previous.ckpt']).learning_rate, null);
  for (const mode of ['cpt', 'sft', 'dpo']) {
    for (const recompute of ['on', 'off']) {
      const custom = config([
        ...base.slice(0, -1), mode, '--qlora-gpu-mib', '2048', '--rank', '3', '--qlora',
        '--context', '64', '--qlora-cpu-mib', '8192', '--qlora-recompute', recompute,
      ]);
      assert.deepEqual([custom.rank, custom.context, custom.gpu_mib, custom.cpu_mib, custom.recompute],
        [3, 64, 2048, 8192, recompute]);
    }
  }
});

test('reject invalid QLoRA options, output collisions and overwrites', t => {
  const { base, invoke, dest } = fixture(t);
  for (const options of [
    ['--compute', 'cpu'], ['--backend', 'tensorflow'], ['--rank', '0'], ['--rank', '257'],
    ['--backend', 'native'], ['--qlora'], ['--qlora-gpu-mib', '12288'], ['--qlora-gpu-mib', '0'],
    ['--qlora-cpu-mib', '-1'], ['--qlora-recompute', 'yes'], ['--qlora-cpu-mib'],
    ['--qlora-cpu-mib', '0', '--qlora-gpu-mib', '0'], ['--qlora-gpu-mib', '18446744073709551615'],
    ['--mode', 'pretrain'],
  ]) invoke([...base, '--qlora', ...options], 2);
  for (const option of ['--qlora-gpu-mib', '--qlora-cpu-mib', '--qlora-recompute']) {
    invoke([...base, option, option.endsWith('recompute') ? 'on' : '1024'], 2);
  }
  assert.match(invoke([...base, '--qlora', '--checkpoint', dest], 1).stderr, /distinct/);
  writeFileSync(dest, 'existing');
  assert.match(invoke([...base, '--qlora'], 1).stderr, /new paths/);
  assert.deepEqual(readFileSync(dest), Buffer.from('existing'));
});
