import assert from 'node:assert/strict';
import test from 'node:test';
import { verify, configurations, assess, CASES, OWNER } from '../../scripts/qualify_decode.mjs';
test('dispatch depth and wall time', () => {
  const c = configurations(32, false)['fork-paged'],
    r = {
      engine: 'llama-fyodor',
      execution: 'cpu-paged',
      kv: 'f16',
      depth: 65536,
      final_depth: 66048,
      committed: 512,
      ids: Array(513).fill(1),
      gaps_ms: Array(512).fill(10),
      paged_heads: 512,
      seconds: 5.12,
    };
  verify(r, c, 65536, 512);
  assert.equal(r.rate, 100);
  for (const [k, v] of [
    ['seconds', NaN],
    ['seconds', 1],
    ['depth', 65535],
    ['final_depth', 66047],
    ['committed', 511],
    ['ids', []],
    ['paged_heads', 0],
    ['kv', 'q4'],
    ['engine', 'llama-stock'],
  ])
    assert.throws(() => verify({ ...r, [k]: v }, c, 65536, 512));
});
test('fixture never qualifies', () => {
  const d = {
    mode: 'fixture',
    sizes: [65536],
    selected_gate: 'UNVERIFIED',
    reference_gate: 'UNVERIFIED',
    configs: configurations(32, false),
    attempts: [],
  };
  for (const name of CASES)
    for (let i = 0; i < 5; i++)
      d.attempts.push({
        config: 'fork-paged',
        size: 65536,
        name,
        valid: true,
        warmup: false,
        rate: 1000,
        gaps_ms: [1],
      });
  assess(d);
  assert.ok(d.summary.every((s) => s.status === 'UNVERIFIED'));
  Object.assign(d, { mode: 'hardware', model_sha256: OWNER });
  for (const r of d.attempts) if (r.name === 'code') r.rate = 29;
  assess(d);
  assert.equal(d.selected_gate, 'FAIL');
  assert.equal(d.reference_gate, 'UNVERIFIED');
});
test('admission errors do not get averaged away', () => {
  const d = {
    mode: 'hardware',
    sizes: [65536],
    configs: configurations(32, false),
    attempts: [{ config: 'fork-paged', name: 'code', size: 65536, valid: false, error: 'OOM' }],
  };
  assess(d);
  assert.equal(d.selected_gate, 'FAIL');
  assert.ok(d.summary.some((s) => s.reason === 'OOM'));
});
