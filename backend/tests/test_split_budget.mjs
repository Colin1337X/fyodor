import assert from 'node:assert/strict';
import test from 'node:test';
import { execFileSync } from 'node:child_process';
import { CONTEXT, MIB, inventory, split_budget } from '../../scripts/split_budget.mjs';
const groups = [
  [269490180, 195084288],
  [275167236, 195084288],
  [299294724, 224888832],
  [300457988, 195084288],
  [304971780, 224888832],
  [330262532, 224888832],
];
const pattern = '444445400403210213201203400403210213201203400403210445444445';
const layers = [...pattern].map((g, layer) => {
  const [weights, ffn] = groups[g],
    sliding = !'35'.includes(g);
  return { layer, weights, ffn, sliding, kv_stride: sliding ? 16384 : 8192 };
});
const totals = {
  file_bytes: 18687062176,
  weights_bytes: 18671229168,
  q4_k_bytes: 14213283840,
  q6_k_bytes: 4452618240,
};
const graph = { ...totals, shared: 1156076544, embedding: 1156055040, rope: 1024, layers };
const native = {
  ...totals,
  version: 1,
  ok: true,
  supported: true,
  fit: false,
  engine: 'llama-fyodor',
  architecture: 'gemma4',
  kv_type: 'f16',
  context_length: 66080,
  window: 1024,
  local_layers: 50,
  global_layers: 10,
  tensors: 833,
  kv_bytes: 6689914880,
  active_kv_bytes: 6252134400,
  ram: { free: 16947732480, total: 33410097152 },
  vram: { free: 14229901312, total: 17103323136 },
};
const plan = (opts) => split_budget(graph, native, opts);
const { FYODOR_SPLIT_TEST_MODEL: model, FYODOR_SPLIT_TEST_PLANNER: planner } = process.env;
// Optional HauhauCS Gemma 4 26B A4B QAT Q4_K_M fixture. A CPU-only planner
// can check the tensor placement and must still decline CUDA admission.
const moe = process.env.FYODOR_SPLIT_TEST_MOE_MODEL;
test('Gemma 4 26B A4B shared FFN, router and expert bank placement', { skip: !(moe && planner) }, () => {
  const env = Object.fromEntries(
    Object.entries(process.env).filter(([k]) => !/^(NYA_|FYODOR_)/i.test(k)),
  );
  const preview = (policy, settings = {}) => JSON.parse(execFileSync(planner, [moe, '512', 'taffy'], {
    timeout: 120000, stdio: 'pipe', windowsHide: true, env: { ...env, FYODOR_SPLIT: policy, ...settings },
  }));
  // Byte sums from the GGUF directory. host-ffn includes the router and
  // scales with the projections. Numeric splits move entire blocks.
  for (const [policy, ram, vram, kv] of [
    ['host-ffn', 16739502080, 646243448, 115343360],
    ['16', 8704533560, 8681212992, 60817408],
    ['30', 1211116544, 16174628984, 115343360],
  ]) {
    const a = preview(policy);
    assert.equal(a.supported, true, a.reason);
    assert.deepEqual([a.split, a.compute, a.gpu_ffn_layers], [policy, 'cuda', 0]);
    assert.deepEqual([a.ram.weights, a.vram.weights, a.vram.kv], [ram, vram, kv]);
    assert.equal(a.ram.kv + a.vram.kv, 115343360);
    // The host budget allows a second copy of the tied output. Only the
    // 16-layer suffix has a global layer on each device and two RoPE tables.
    assert.equal(ram + vram, a.weights_bytes + 605552640 + (policy === '16' ? 1024 : 0));
    if (!a.vram.total || a.vram.required > a.vram.free || a.ram.required > a.ram.free)
      assert.equal(a.fit, false);

    const b = preview(policy, {
      FYODOR_CUDA_VOCAB: '1',
      FYODOR_CUDA_EXPERTS_ONLY: policy === '16' ? '0' : '1',
    });
    const gpuHead = policy !== 'host-ffn';
    // The shared 262144 x 2816 Q6_K table occupies one CUDA allocation.
    // The output norm is a distinct 2816-element F32 tensor.
    assert.equal(b.ram.weights, ram - (gpuHead ? 2 * 605552640 + 11264 : 0));
    assert.equal(b.vram.weights, vram + (gpuHead ? 605552640 + 11264 : 0));
    assert.equal(b.vram.kv, kv);
    assert.equal(b.ram.kv, a.ram.kv);
  }
  for (const value of ['0', 'true'])
    assert.equal(preview('16', { FYODOR_CUDA_VOCAB: value }).vram.weights, 8681212992);
  // Without GPU vocabulary placement, the experts-only preference is inert.
  const unchanged = preview('16', { FYODOR_CUDA_EXPERTS_ONLY: '1' });
  assert.equal(unchanged.vram.weights, 8681212992);
  assert.equal(unchanged.vram.kv, 60817408);
  // Sums of gate_up_exps.weight, down_exps.weight and down_exps.scale in
  // the CPU prefix. All shared weights, RoPE and attention are on CUDA.
  for (const [policy, banks] of [
    ['1', 14575090176],
    ['18', 6090135552],
    ['19', 5535045120],
    ['29', 555090432],
  ]) {
    const c = preview(policy, {
      FYODOR_CUDA_VOCAB: '1',
      FYODOR_CUDA_EXPERTS_ONLY: '1',
    });
    assert.equal(c.gpu_layers, Number(policy));
    assert.equal(c.ram.weights, banks);
    assert.equal(c.vram.weights, c.weights_bytes - banks);
    assert.equal(c.ram.kv, 0);
    assert.equal(c.vram.kv, 115343360);
  }
  assert.throws(() => preview('31'), e => e.stderr.includes('FYODOR_SPLIT'));
});
test('local QAT directory', { skip: !model }, () => assert.deepEqual(inventory(model), graph));
test('native placement', { skip: !(model && planner) }, () => {
  const env = Object.fromEntries(
    Object.entries(process.env).filter(([k]) => !/^(NYA_|FYODOR_)/i.test(k)),
  );
  const preview = (policy, settings = {}, engine = 'llama-fyodor') =>
    JSON.parse(
      execFileSync(planner, [model, String(CONTEXT), engine], {
        timeout: 120000,
        stdio: 'pipe',
        windowsHide: true,
        env: { ...env, FYODOR_SPLIT: policy, ...settings },
      }),
    );
  const { plans } = plan();
  for (const policy of ['1', '29', '54', '55', '60', 'host-ffn']) {
    const a = preview(policy);
    assert.deepEqual(
      [a.split, a.compute, a.execution],
      [policy, 'cuda', policy === 'host-ffn' ? 'cuda-attn-cpu-ffn' : 'cpu-cuda-layers'],
    );
    for (const k of ['weights_bytes', 'kv_bytes', 'active_kv_bytes']) assert.equal(a[k], native[k]);
    for (const dev of ['ram', 'vram'])
      for (const k of ['weights', 'kv', 'reserve', 'required'])
        assert.equal(a[dev][k], plans[policy][dev][k]);
    assert.equal(
      a.fit,
      ['ram', 'vram'].every((k) => (a[k].free || 0) >= a[k].required),
    );
  }
  const off = preview('0', { FYODOR_LLAMA_PAGE_SIZE: '32' });
  assert.deepEqual([off.compute, off.page_size, 'split' in off], ['cpu', 32, false]);
  const denseHead = preview('29', {
    FYODOR_CUDA_VOCAB: '1',
    FYODOR_CUDA_EXPERTS_ONLY: '1',
  });
  assert.equal(denseHead.vram.weights, plans[29].vram.weights);
  assert.equal(denseHead.ram.weights, plans[29].ram.weights);
  assert.equal(denseHead.vram.kv, plans[29].vram.kv);
  assert.equal(denseHead.ram.kv, plans[29].ram.kv);
  const cpu = preview('host-ffn', {}, 'cpu');
  assert.deepEqual([cpu.engine, cpu.vram.weights], ['nya', 0]);
  assert(!preview('29', { CUDA_VISIBLE_DEVICES: '0' }).fit);
  for (const [v, s] of [
    ['61'],
    ['-1'],
    ['1a'],
    ['host-ffn', { FYODOR_UBATCH: '1024' }],
    ['29', { FYODOR_LLAMA_PAGE_SIZE: '32' }],
  ])
    assert.throws(
      () => preview(v, s),
      (e) => e.stderr.includes('FYODOR_SPLIT'),
    );
});
test('all suffix layouts', () => {
  const { recommended, plans } = plan();
  assert.equal(recommended, '29');
  const s = plans[29];
  assert.deepEqual(
    [s.first_gpu_layer, s.n_gpu_layers, s.ram.weights, s.vram.weights, s.vram.kv],
    [31, 30, 10180305020 + 1156055040, 8490925172, (5 * 518 + 24 * 24) * MIB],
  );
  assert(!plans[30].fit);
  assert.equal(plans[60].n_gpu_layers, 61);
  for (const { first_gpu_layer, ram, vram, fit } of Object.values(plans)) {
    assert.equal(
      ram.weights + vram.weights,
      18671229168 + 1156055040 + (first_gpu_layer >= 6 ? 1024 : 0),
    );
    assert.equal(ram.kv + vram.kv, 6689914880);
    assert.equal(fit, Math.min(ram.margin, vram.margin) >= 0);
  }
});
test('host FFN placement and reserve thresholds', () => {
  const p = plan().plans['host-ffn'];
  assert(p.fit);
  assert.deepEqual([p.n_gpu_layers, p.ram.kv, p.vram.kv], [-1, 0, 6689914880]);
  assert(Math.abs(p.ram.weights / MIB - 14220.55) < 0.01);
  assert(Math.abs(p.vram.weights / MIB - 4688.27) < 0.05);
  assert(p.vram.required - (15908995072 - 2884747264) > 512 * MIB);
  assert(p.ram.reserve - (182278400 + 182557930 + 89 * MIB) > 512 * MIB);
  const n = structuredClone(native);
  for (const d of ['ram', 'vram']) n[d].free = p[d].required;
  assert.equal(split_budget(graph, n).recommended, 'host-ffn');
  for (const d of ['ram', 'vram']) {
    n[d].free--;
    assert(!split_budget(graph, n).fit);
    n[d].free++;
  }
});
test('microbatch padding and caps', () => {
  for (const [ubatch, cells] of [
    [128, 1280],
    [256, 1280],
    [512, 1536],
    [1024, 2048],
  ]) {
    const r = plan({ ubatch }),
      extra = ubatch === 1024 ? 512 : 0;
    assert.deepEqual(
      [r.layers[0].cells, r.layers[5].cells, r.kv_bytes],
      [cells, 66304, 50 * cells * 16384 + 10 * 66304 * 8192],
    );
    assert.equal(r.plans[29].ram.reserve, (1536 + extra) * MIB);
    assert.equal(r.plans[29].vram.reserve, (2048 + extra) * MIB);
  }
  assert.deepEqual(plan({ ram_mib: 65536, vram_mib: 65536 }), plan());
  assert(!plan({ ram_mib: 12000 }).fit);
  assert.equal(plan({ vram_mib: 1024 }).recommended, null);
  for (const opts of [{ ram_mib: -1 }, { vram_mib: -1 }, { ubatch: 0 }, { ubatch: 640 }])
    assert.throws(() => plan(opts));
});
test('reject inconsistent native evidence', () => {
  for (const override of [
    { supported: false },
    { kv_type: 'f32' },
    { window: 2048 },
    { weights_bytes: 1 },
    { q6_k_bytes: 0 },
    { kv_bytes: 0 },
    { ram: {} },
    { vram: null },
    { vram: { free: null, total: 1024 } },
    { ram: { free: 2048, total: 1024 } },
  ])
    assert.throws(() => split_budget(graph, { ...native, ...override }));
});
