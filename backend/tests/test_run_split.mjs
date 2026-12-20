import assert from 'node:assert/strict';
import test from 'node:test';
import fs from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { save } from '../../scripts/bench_common.mjs';
import { plan_config, validate, schedule, resume, buffers } from '../../scripts/run_split.mjs';
import { CASES } from '../../scripts/qualify_decode.mjs';
import { MIB } from '../../scripts/split_budget.mjs';
import { score_lookup } from '../../scripts/audit_split.mjs';
const cfg = plan_config('fork', 'host-ffn'),
  log =
    '\nllama_context: flash_attn            = enabled\nload_tensors:          CPU model buffer size = 14220.55 MiB\nload_tensors:        CUDA0 model buffer size =  4688.27 MiB\nllama_kv_cache:      CUDA0 KV buffer size =  5180.00 MiB\nllama_kv_cache:      CUDA0 KV buffer size =  1200.00 MiB\nsched_reserve:      CUDA0 compute buffer size =   326.14 MiB\n';

const e = {
  ram: { weights: Math.floor(14220.55 * MIB), kv: 0 },
  vram: { weights: Math.floor(4688.27 * MIB), kv: 6380 * MIB },
};
const row = {
  engine: 'llama-fyodor',
  execution: 'cuda-attn-cpu-ffn',
  kv: 'f16',
  depth: 65536,
  final_depth: 66048,
  committed: 512,
  ids: Array(513).fill(1),
  seconds: 51.2,
  gaps_ms: Array(512).fill(100),
  prefill_ms: 655360,
  paged_heads: 0,
  allocated_context: 66304,
  ubatch: 512,
  gpu_layers: 60,
  vram_free_before: 14,
  vram_free_weights: 9,
  vram_free_context: 2,
  device_weights_bytes: e.vram.weights,
  device_kv_bytes: e.vram.kv,
};
test('validate measured rates', () => {
  const r = { ...row };
  validate(r, cfg, log, e);
  assert.equal(r.rate, 10);
  assert.ok(!('ids' in r));
  assert.equal(r.buffer_mib.CUDA0_KV, 6380);
  assert.equal(r.prefill_rate, 100);
});
test('deny unsupported placement', () => {
  for (const bad of ['-1', '0', '61', 'blah', '02']) assert.throws(() => plan_config('fork', bad));
  for (const [k, v] of Object.entries({
    gpu_layers: 59,
    allocated_context: 66048,
    device_kv_bytes: 0,
    vram_free_context: 9,
    device_weights_bytes: 0,
    ubatch: 128,
    committed: 511,
    depth: 65535,
    execution: 'cpu',
  }))
    assert.throws(() => validate({ ...row, [k]: v }, cfg, log, e));
  for (const text of [log.replace('enabled', 'disabled'), log.replace('5180', '1234')])
    assert.throws(() => validate({ ...row }, cfg, text, e));
});
test('exact tied table and layered KV', () => {
  const expected = { ...e, tied_output_copy_bytes: 1156055040 };
  for (const [size, shared] of [
    ['14220.55', false],
    ['13118.05', true],
  ]) {
    const r = { ...row };
    validate(r, cfg, log.replace('14220.55', size), expected);
    assert.equal(r.cpu_output_table_reused, shared);
  }
  assert.throws(() => validate({ ...row }, cfg, log.replace('14220.55', '13000.55'), expected));
  assert.equal(
    buffers('CPU KV buffer size = 2590.00 MiB\nCPU KV buffer size = 624.00 MiB').CPU_KV,
    3214,
  );
});
test('predeclared rounds', () => {
  const order = schedule(CASES, 1, 5);
  assert.equal(order.length, 18);
  assert.deepEqual(
    order.filter(([r]) => r < 0).map((x) => x[1]),
    CASES,
  );
  for (const name of CASES)
    assert.deepEqual(
      order.filter((x) => x[1] === name).map((x) => x[0]),
      [-1, 0, 1, 2, 3, 4],
    );
});
test('retrieval uses first answer only', () => {
  const t = '0123456789ab',
    s = score_lookup({ decode: (x) => x }, 'Orchid-65536 inventory code: ' + t, [
      t + '<turn|>extra',
      'wrong<turn|>' + t,
      'extra ' + t,
      'wrong<eos>' + t,
      t + '<channel|>wrong',
    ]);
  assert.equal(s.exact, 1);
  assert.equal(s.contains, 2);
});
test('resume revalidates driver and repeats warmup', (t) => {
  const rounds = schedule(['prose'], 1, 5),
    hardware = {
      os: 'Windows',
      cpu: 'CPU',
      logical_processors: 6,
      dimms: [],
      gpu_snapshot: 'GPU, 1, 16311, 9000',
    };
  const data = {
    mode: 'hardware',
    protocol: 'split-64k-v1',
    scope: 'primary',
    model_sha256: 'test',
    build: {},
    inputs: [],
    configs: { test: cfg },
    warmups: 1,
    repetitions: 5,
    sampler: 'greedy',
    seed: 42,
    sizes: [65536],
    outputs: 512,
    lookahead: 32,
    hardware,
    schedule: rounds,
    started: 'start',
    limits: {},
    placement: e,
  };
  const dir = fs.mkdtempSync(join(tmpdir(), 'fyodor-split-')),
    out = join(dir, 'next');
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  fs.mkdirSync(out);
  save(join(dir, 'manifest.json'), data);
  let text = log;
  const rows = [];
  for (const [i, [round, name]] of rounds.slice(0, 2).entries()) {
    text += 'FY_ROUND index=' + i + ' initial_depth=0\n';
    save(join(dir, 'driver-0' + i + '.json'), row);
    const raw = { ...row };
    validate(raw, cfg, text, e);
    rows.push({ ...raw, config: 'test', name, round, size: 65536, warmup: round < 0, valid: true });
  }
  fs.writeFileSync(
    join(dir, 'run.log'),
    text + 'FY_ROUND index=2 initial_depth=0\nFY_PREFILL position=4096\n',
  );
  fs.writeFileSync(join(dir, 'attempts.jsonl'), rows.map((x) => JSON.stringify(x) + '\n').join(''));
  fs.writeFileSync(
    join(dir, 'monitor.jsonl'),
    '{"event":"sample","pid":1,"elapsed_s":0,"utc":"start"}\n',
  );
  for (const bad of [
    { model_sha256: 'changed' },
    { build: { lib: 'changed' } },
    { hardware: { ...hardware, gpu_snapshot: 'GPU, 2, 16311, 9000' } },
  ])
    assert.throws(() => resume(dir, out, { ...data, ...bad }, cfg, e, rounds));
  const resumed = structuredClone(data);
  assert.deepEqual(resume(dir, out, resumed, cfg, e, rounds), [rounds[0], ...rounds.slice(2)]);
  assert.deepEqual(resumed.attempts, rows);
  assert.equal(resumed.previous_sessions[0].interrupted.last_prefill, 4096);
  save(join(dir, 'driver-01.json'), { ...row, ids: Array(513).fill(2) });
  assert.throws(() => resume(dir, out, { ...data }, cfg, e, rounds), /evidence mismatch/);
});
