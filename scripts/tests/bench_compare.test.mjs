import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import test from 'node:test';
import { compare, validateReport, workload } from '../../backend/benchmarks/compare.mjs';

const args = ['--fyodor', 'fyodor-bench', '--llama', 'llama-bench',
  '--model', 'one file.gguf', '--output', 'results'];
const fixture = name => resolve(import.meta.dirname, '../../backend/benchmarks/stage4-llama-contended', name + '.json');
const recorded = () => workload([...args, '--backend', 'cuda', '--warmup', '2', '--repetitions', '5']);

function scratch(t) {
  const root = mkdtempSync(join(tmpdir(), 'fyodor compare '));
  t.after(() => {
    assert.equal(dirname(root), resolve(tmpdir()));
    assert.ok(basename(root).startsWith('fyodor compare '));
    rmSync(root, { recursive: true, force: true });
  });
  return root;
}

test('official llama-bench comparison preserves CLI choices, batches, KV and warmup policy', () => {
  const { commands, env } = workload(args);
  assert.deepEqual(commands.fyodor, [
    'fyodor-bench', '-m', 'one file.gguf', '-b', 'cpu', '-p', '512', '-n', '128', '-r', '3',
    '--context', '0', '--warmup', '1', '--json',
  ]);
  assert.deepEqual(commands.llama, [
    'llama-bench', '-m', 'one file.gguf', '-p', '512', '-n', '128', '-r', '3', '-d', '0',
    '-t', '6', '-b', '512', '-ub', '512', '-ngl', '0', '-ctk', 'f16', '-ctv', 'f16',
    '-fa', 'off', '-o', 'json',
  ]);
  assert.equal(env.NYA_CPU_THREADS, '6');
  assert.equal(env.NYA_KV_TYPE, 'f32');
  for (const backend of ['vulkan', 'cuda']) {
    const job = workload([...args, '--backend', backend, '--batch', '32', '--generate', '0']);
    assert.equal(job.env.NYA_CPU_BATCH, '32');
    assert.equal(job.env.NYA_CUDA_BATCH, '32');
    assert.equal(job.commands.fyodor[4], backend);
    assert.equal(job.commands.llama[job.commands.llama.indexOf('-ngl') + 1], '99');
  }
  for (const invalid of [['--backend', 'bad'], ['--warmup', '-1'], ['--batch', '0'],
    ['--threads', '1.5'], ['--repetitions', '1001'], ['--prompt', '0', '--generate', '0']])
    assert.throws(() => workload([...args, ...invalid]));
});

test('mismatched engine settings, missing rows and fake results fail closed', () => {
  const { settings } = recorded();
  const fyodor = JSON.parse(readFileSync(fixture('fyodor'), 'utf8'));
  const llama = JSON.parse(readFileSync(fixture('llama'), 'utf8'));
  validateReport('fyodor', fyodor, settings);
  validateReport('llama', llama, settings);
  for (const patch of [{ backend: 'cpu' }, { kv_type: 'turboquant4' }, { kv_type: undefined },
    { results: [] }, { results: [fyodor.results[0], fyodor.results[0]] }, { repetitions: 1 }])
    assert.throws(() => validateReport('fyodor', { ...fyodor, ...patch }, settings), /Fyodor/);
  for (const patch of [{ backends: 'CPU' }, { n_gpu_layers: 0 }, { type_k: 'q8_0' },
    { type_v: 'f32' }, { samples_ts: [] }, { n_gen: 1 }, { avg_ts: 0 }])
    assert.throws(() => validateReport('llama', [llama[0], { ...llama[1], ...patch }], settings), /llama-bench/);
  assert.throws(() => validateReport('llama', [1, 2], settings), /llama-bench/);
});

test('serial comparison saves machine evidence and byte-exact streams in a new directory', async t => {
  const root = scratch(t), output = join(root, 'new', 'results'), model = join(root, '模型.gguf');
  const bytes = Buffer.from([255, 1, 2, 0]);
  writeFileSync(model, bytes);
  const previous = process.env.NYA_KV_TYPE;
  let job;
  try {
    process.env.NYA_KV_TYPE = 'turboquant3';
    job = recorded();
  } finally {
    if (previous === undefined) delete process.env.NYA_KV_TYPE;
    else process.env.NYA_KV_TYPE = previous;
  }
  job.env.OTHER_KEY = 'unrelated';
  const commands = {
    fyodor: [process.execPath, '-e',
      'if(process.env.NYA_KV_TYPE!=="f32") process.exit(3); process.stderr.write(Buffer.from([255,0,13,10])); process.stdout.write(require("fs").readFileSync(process.argv[1]))',
      fixture('fyodor')],
    llama: [process.execPath, '-e',
      'if (!require("fs").existsSync(process.argv[1])) process.exit(2); process.stdout.write(require("fs").readFileSync(process.argv[2]))',
      join(output, 'fyodor-resources.json'), fixture('llama')],
  };
  await compare({ ...job, output, model, commands });
  const load = name => JSON.parse(readFileSync(join(output, name), 'utf8'));
  const metadata = load('metadata.json');
  assert.equal(metadata.model_sha256, createHash('sha256').update(bytes).digest('hex'));
  assert.deepEqual(metadata.commands, commands);
  assert.equal(metadata.environment.NYA_CPU_THREADS, '6');
  assert.equal(metadata.environment.NYA_KV_TYPE, 'f32');
  assert.ok(!Object.hasOwn(metadata.environment, 'OTHER_KEY'));
  assert.deepEqual(readFileSync(join(output, 'fyodor.json')), readFileSync(fixture('fyodor')));
  assert.deepEqual(readFileSync(join(output, 'fyodor.log')), Buffer.from([255, 0, 13, 10]));
  assert.deepEqual(readFileSync(join(output, 'llama.json')), readFileSync(fixture('llama')));
  for (const file of ['fyodor-resources.json', 'llama-resources.json']) {
    const [row] = load(file);
    assert.ok(row.seconds_since_launch >= 0);
    assert.ok(row.process_ram_bytes === null || row.process_ram_bytes.working_set > 0);
  }
  await assert.rejects(compare({ ...job, output, model, commands }), { code: 'EEXIST' });
});

test('invalid output and nonzero exits retain raw evidence and stop the comparison', async t => {
  const root = scratch(t), output = join(root, 'out'), model = join(root, 'fixture.gguf');
  writeFileSync(model, 'model');
  const commands = {
    fyodor: [process.execPath, '-e', 'console.error("failure"); process.exitCode=4'],
    llama: [process.execPath, '-e', 'console.log("[]")'],
  };
  const job = { ...recorded(), output, model, commands };
  await assert.rejects(compare(job), /fyodor failed \(4\)/);
  assert.match(readFileSync(join(output, 'fyodor.log'), 'utf8'), /failure/);
  assert.equal(existsSync(join(output, 'llama.json')), false);
  for (const [response, error] of [['bad', /Invalid JSON/], ['{}', /matching backend/]]) {
    const out = join(root, 'invalid-' + response.length);
    commands.fyodor = [process.execPath, '-e', 'console.log(process.argv[1])', response];
    await assert.rejects(compare({ ...job, output: out }), error);
    assert.equal(readFileSync(join(out, 'fyodor.json'), 'utf8').trim(), response);
    assert.ok(existsSync(join(out, 'fyodor-resources.json')));
    assert.equal(existsSync(join(out, 'llama.json')), false);
  }
});
