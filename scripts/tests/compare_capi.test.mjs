import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { test } from 'node:test';
import { compare } from '../../backend/benchmarks/compare_capi.mjs';
import { digest } from '../bench_common.mjs';

const benchmarks = resolve(import.meta.dirname, '../../backend/benchmarks');

// Replay real raw benchmark output. No CUDA, external binaries or GGUF are required.
function fixture(t, long = false) {
  const dir = mkdtempSync(join(tmpdir(), 'fyodor capi '));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const files = ['fyodor', 'before', 'llama-capi', 'llama.dll', 'model.gguf'];
  for (const name of files) writeFileSync(join(dir, name), name);
  const output = join(dir, 'nested', 'comparison');
  const argv = ['--output', output, '--model', join(dir, 'model.gguf'), '--llama-commit', 'b10809',
    '--fyodor', join(dir, 'fyodor'), '--llama-capi', join(dir, 'llama-capi')];
  if (long) argv.push('--prompt', '0', '--context', '1024');
  else argv.push('--before', join(dir, 'before'));
  const read = name => readFileSync(join(output, name));
  const raw = name => readFileSync(join(benchmarks, 'stage5-matched-' + (long ? 'long' : 'short'), name));
  const calls = [];
  function replay(binary, args, options) {
    if (binary === 'nvidia-smi') return { status: null, error: Error('No GPU') };
    const engine = files.find(name => binary === join(dir, name));
    assert.ok(engine);
    const phase = calls.includes(engine) ? 'b' : 'a';
    calls.push(engine);
    assert.equal(options.windowsHide, true);
    assert.equal(options.env.NYA_CUDA_BATCH, '512');
    assert.equal(options.env.NYA_CPU_BATCH, '512');
    assert.equal(options.env.NYA_CPU_THREADS, '6');
    assert.equal(options.env.NYA_KV_TYPE, 'f32');
    const expected = ['-m', join(dir, 'model.gguf'), '-b', 'cuda', '-p', long ? '0' : '512',
      '-n', '128', '--context', long ? '1024' : '0', '-r', '9', '--warmup', '3', '--json'];
    if (engine === 'llama-capi') expected.push('--batch', '512', '--threads', '6');
    assert.deepEqual(args, expected);
    const name = engine + '-' + phase;
    return { status: 0, stdout: raw(name + '.json'), stderr: raw(name + '.log') };
  }
  return { dir, argv, read, raw, replay, calls, output, metadata: () => JSON.parse(read('metadata.json')) };
}

test('short and long runs reverse engine order and preserve evidence, hashes and settings', t => {
  for (const long of [false, true]) {
    const f = fixture(t, long);
    compare(f.argv, f.replay);
    const engines = long ? ['fyodor', 'llama-capi'] : ['before', 'fyodor', 'llama-capi'];
    assert.deepEqual(f.calls, [...engines, ...engines.toReversed()]);
    const meta = f.metadata();
    assert.equal(meta.model_sha256, digest(join(f.dir, 'model.gguf')));
    assert.equal(meta.harness_sha256, digest(join(benchmarks, 'llama_capi_bench.c')));
    const dll = join(f.dir, 'llama.dll');
    assert.equal(meta.dependency_sha256[dll], digest(dll));
    assert.equal(meta.llama_commit, 'b10809');
    assert.equal(meta.runs.length, f.calls.length);
    for (const [i, row] of meta.runs.entries()) {
      assert.equal(row.name, f.calls[i] + (i < engines.length ? '-a' : '-b'));
      assert.equal(row.binary_sha256, digest(row.command[0]));
      assert.equal(row.exit_code, 0);
      assert.equal(row.gpu_before, null);
      assert.equal(row.gpu_after, null);
      for (const ext of ['.json', '.log']) assert.deepEqual(f.read(row.name + ext), f.raw(row.name + ext));
    }
    assert.throws(() => compare(f.argv, f.replay), /EEXIST/);
    assert.deepEqual(f.metadata(), meta);
  }
});

test('invalid workload sizes fail before creating an output directory', t => {
  const f = fixture(t);
  for (const args of [['--prompt', '0', '--generate', '0'], ['--threads', '0'], ['--batch', '-1'],
    ['--context', '-2'], ['--repetitions', '1001'], ['--warmup', '1001'], ['--generate', '1.5']]) {
    assert.throws(() => compare([...f.argv, ...args], f.replay), /Invalid/);
    assert.ok(!existsSync(f.output));
  }
  assert.equal(f.calls.length, 0);
});

test('failed process retains partial stdout and stderr and stops the comparison', t => {
  const f = fixture(t, true);
  assert.throws(() => compare(f.argv, (binary, ...rest) => binary === 'nvidia-smi' ?
    f.replay(binary, ...rest) : { status: 9, stdout: Buffer.from('{"incomplete"'), stderr: Buffer.from([255]) }),
    /fyodor-a failed/);
  assert.equal(f.read('fyodor-a.json').toString(), '{"incomplete"');
  assert.deepEqual(f.read('fyodor-a.log'), Buffer.from([255]));
  assert.deepEqual(f.metadata().runs.map(r => r.exit_code), [9]);
});

test('rejects fallback, changed precision, missing rows and incomplete GPU offload', t => {
  for (const [upstream, edit, error] of [
    [false, row => { row.kv_type = 'f16'; }, /precision/],
    [false, row => { row.backend = 'cpu'; }, /Backend/],
    [false, row => { row.execution = 'host'; }, /resident/],
    [false, row => { row.results = []; }, /workload/],
    [true, row => { row.results[0].prefix_tokens = 0; }, /Workload/],
    [true, (row, proc) => { proc.stderr = Buffer.from('offloaded 22/23 layers to GPU'); }, /offload/],
    [true, (row, proc) => { proc.stderr = Buffer.alloc(0); }, /offload/],
  ]) {
    const f = fixture(t, true);
    assert.throws(() => compare(f.argv, (binary, ...rest) => {
      const p = f.replay(binary, ...rest);
      if (binary !== 'nvidia-smi' && (binary === join(f.dir, 'llama-capi')) === upstream) {
        const row = JSON.parse(p.stdout);
        edit(row, p);
        p.stdout = Buffer.from(JSON.stringify(row));
      }
      return p;
    }), error);
    assert.equal(f.metadata().runs.length, upstream ? 2 : 1);
  }
});
