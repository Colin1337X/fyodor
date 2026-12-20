import assert from 'node:assert/strict';
import test from 'node:test';
import { schedule, verify, verify_log, summarise } from '../../scripts/run_parity.mjs';
import { CASES } from '../../scripts/qualify_decode.mjs';
const job = schedule(65536, 7, [3], 1, 0, ['code'])[0],
  log =
    'CPU model buffer size = 13118.05 MiB\nCUDA0 model buffer size = 4688.27 MiB\nCUDA0 KV buffer size = 5180.00 MiB\nCUDA0 KV buffer size = 1200.00 MiB\nflash_attn = enabled\nFY_TARGET_END\nFY_MTP arch=gemma4-assistant ctx_other=target shared_kv=1\nFY_AUX_LOAD_END\nFY_AUX_PROBE phase=before\nFY_READY\nFY_ROUND index=0 initial_depth=0 n=65536\nFY_DECODE depth=65536 prefill=224.000\nFY_AUX_PROBE phase=during\n';
const r = {
  engine: 'stock',
  depth: 65536,
  final_depth: 65543,
  kv: 'f16',
  allocated_context: 66304,
  committed: 7,
  draft: 3,
  cycles: 3,
  proposed: 6,
  accepted: 4,
  rollbacks: 1,
  seconds: 0.6,
  verify_s: 0.48,
  draft_s: 0.1,
  aux_ms: 215,
  overlap_ms: 50,
  prefill_ms: 256000,
  ttft_ms: 256001,
  vram_free: 1e9,
  ram_free: 2e9,
  ids: [0, 1, 2, 3, 4, 5, 6, 7],
  gaps_ms: [200, 0, 200, 0, 0, 0, 200],
  groups: [2, 4, 1],
  four_calls: 0,
};
test('bursts', () => {
  const row = { ...r };
  verify(row, job, 'stock');
  assert.equal(row.p95_ms, 200);
  assert.equal(row.rate, 7 / 0.6);
  assert.ok(!('ids' in row));
  assert.equal(row.acceptance, 4 / 6);
});
test('missing work', () => {
  for (const [k, v] of Object.entries({
    overlap_ms: 0,
    seconds: 0.2,
    draft: 0,
    accepted: 5,
    proposed: 5,
    groups: [4, 3],
    rollbacks: 0,
    four_calls: 10,
    ids: Array(7).fill(1),
    depth: 65535,
    final_depth: 65544,
    kv: 'q8',
    verify_s: 0.55,
    draft_s: Infinity,
    ttft_ms: 1,
    prefill_ms: NaN,
  }))
    assert.throws(() => verify({ ...r, [k]: v }, job, 'stock'));
  assert.throws(() => verify({ ...r, engine: 'fyodor' }, job, 'zen'));
  verify({ ...r, engine: 'fyodor', four_calls: 100 }, job, 'zen');
});
test('admission log', () => {
  verify_log(log, 0, job, 'stock');
  for (const missing of [
    'FY_MTP',
    'FY_READY',
    'initial_depth=0',
    'phase=before',
    'phase=during',
    'CUDA0 KV',
    'flash_attn',
    'ctx_other=target',
  ])
    assert.throws(() => verify_log(log.replace(missing, ''), 0, job, 'stock'));
});
test('primary plan', () => {
  const jobs = schedule(65536, 512, [3], 5, 1, CASES);
  assert.equal(jobs.length, 18);
  assert.equal(jobs.filter((j) => j.warmup).length, 3);
  assert.equal(jobs.filter((j) => !j.warmup).length * 512, 7680);
});
test('summary excludes warmup', () => {
  const row = { ...r };
  verify(row, job, 'stock');
  const attempts = Array.from({ length: 5 }, () => ({ ...job, ...row, valid: true }));
  attempts.push({ ...attempts[0], rate: 200, warmup: true });
  const [s] = summarise({ names: ['code'], widths: [3], attempts });
  assert.equal(s.valid, 5);
  assert.equal(s.max_rate, 7 / 0.6);
  assert.equal(s.status, 'UNVERIFIED');
});
