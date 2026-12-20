import assert from 'node:assert/strict';
import test from 'node:test';

import fs from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { digest, json, save } from '../../scripts/bench_common.mjs';
import { numbered } from '../../scripts/bench_driver.mjs';
import { compare, read, desktop_report } from '../../scripts/audit_parity.mjs';
import { schedule, verify, summarise } from '../../scripts/run_parity.mjs';
import { FILES } from '../../scripts/prepare_parity.mjs';
import { CASES as names } from '../../scripts/qualify_decode.mjs';
const writeLines = (path, rows) =>
  fs.writeFileSync(path, rows.map((row) => JSON.stringify(row) + '\n').join(''));
const iso = (t) => new Date(t).toISOString();
function session(
  dir,
  {
    reference,
    trials = 5,
    contended = [],
    mismatch,
    variant = reference ? 'zen' : 'stock',
    base = {},
    regroup,
  } = {},
) {
  fs.mkdirSync(dir);
  const candidate = variant !== 'stock',
    jobs = schedule(65536, 512, [3], trials, 1, names);
  const dlls = Object.fromEntries(
    [
      'ggml-cuda.dll',
      'mtmd.dll',
      'ggml.dll',
      'ggml-base.dll',
      'cudart64_13.dll',
      'cublas64_13.dll',
      'cublasLt64_13.dll',
    ].map((n) => [n, n]),
  );
  Object.assign(dlls, { 'llama.dll': variant, 'ggml-cpu.dll': variant });
  const start = Date.UTC(2026, 11, (trials < 5 ? 12 : 10) + Number(candidate));
  const data = {
    started: iso(start),
    names,
    widths: [3],
    schedule: jobs,
    protocol: 'four-model-mtp-1',
    variant,
    settings: { kv: 'f16', capacity: 66304, threads: 4 },
    inputs: Object.fromEntries(names.map((n) => [n, n])),
    files: FILES,
    hardware: {
      cpu: 'cpu',
      os: 'os',
      logical_processors: 8,
      dimms: [16, 16],
      gpu_snapshot: 'GPU, 1, 16311, 1200',
    },
    build: {
      engine: variant,
      revision: 'rev',
      compiler: 'cc',
      sources: {},
      dlls,
      flags: candidate ? ['-DFY_FORK'] : [],
    },
  };
  if (reference) data.reference_sha256 = digest(join(reference, 'results.json'));
  save(join(dir, 'manifest.json'), data);
  const log = [
    'CPU model buffer size = 13118.05 MiB',
    'CUDA0 model buffer size = 4688.27 MiB',
    'CUDA0 KV buffer size = 6380.00 MiB',
    'flash_attn = enabled',
  ];
  if (candidate) log.push('FY_FORK weights=1');
  const probe = (phase) =>
    'FY_AUX_PROBE phase=' +
    phase +
    ' image_tokens=70 image_dim=5376 embedding_tokens=19 embedding_dim=768 image_cos=1 embedding_cos=1 overlap_start=1 overlap_end=1.05 overlap_ms=50 image_ms=14000 embedding_ms=50';
  log.push(
    'FY_TARGET_END',
    'FY_MTP arch=gemma4-assistant ctx_other=target shared_kv=1 ctx=66304 ubatch=1 device=CUDA0',
    'FY_AUX_LOAD_BEGIN projector_gpu=0 embedding_gpu=0 threads=1',
    'FY_AUX_LOAD_END',
    probe('before'),
    'FY_READY',
  );
  const attempts = [],
    samples = [];
  for (const [i, job] of jobs.entries()) {
    log.push('FY_ROUND index=' + i + ' initial_depth=0 n=65536 outputs=512 draft=3');
    for (let p = 4096; p <= 65536; p += 4096) log.push('FY_PREFILL position=' + p);
    log.push('FY_DECODE depth=65536 prefill=250.000', probe('during'));
    const ids = Array(513).fill(names.indexOf(job.name));
    if (job.name === mismatch) ids[217] = 99;
    const seconds = (base[job.name] ?? (candidate ? 64 : 128)) + i;
    const raw = {
      engine: candidate ? 'fyodor' : 'stock',
      depth: 65536,
      final_depth: 66048,
      kv: 'f16',
      allocated_context: 66304,
      committed: 512,
      ids,
      draft: 3,
      cycles: 128,
      proposed: 384,
      accepted: 384,
      rollbacks: 0,
      groups: Array(128).fill(4),
      four_calls: candidate ? 128 * 181 : 0,
      seconds,
      gaps_ms: Array.from({ length: 128 }, () => [(seconds * 1000) / 128, 0, 0, 0]).flat(),
      verify_s: seconds - 9,
      draft_s: 8,
      aux_ms: 15000,
      overlap_ms: 50,
      prefill_ms: 250000,
      handoff_ms: 1,
      ttft_ms: 250001,
      vram_free: 1e9,
      ram_free: 2e9,
    };
    if (job.name === regroup) {
      Object.assign(raw, {
        groups: [...Array(127).fill(4), 3, 1],
        cycles: 129,
        accepted: 383,
        rollbacks: 1,
      });
      raw.gaps_ms.splice(-4, 4, (seconds * 1000) / 256, 0, 0, (seconds * 1000) / 256);
    }
    save(join(dir, numbered('raw', i)), raw);
    verify(raw, job, variant);
    const begin = start + 480000 * i,
      row = {
        ...job,
        ...raw,
        valid: true,
        started: iso(begin),
        finished: iso(begin + 1000 * (251 + seconds)),
      };
    if (reference) row.matched = job.name !== mismatch;
    attempts.push(row);
    for (const [offset, free_mib] of [
      [50, contended.includes(i) ? 899 : 900],
      [260, 1200],
    ])
      samples.push({ utc: iso(begin + offset * 1000), gpus: [{ free_mib }] });
  }
  log.push(probe('after'));
  fs.writeFileSync(join(dir, 'run.log'), log.join('\n'));
  writeLines(join(dir, 'attempts.jsonl'), attempts);
  writeLines(join(dir, 'monitor.jsonl'), samples);
  const monitor = {
    exited: true,
    exit_code: 0,
    samples: samples.length,
    gpus: { gpu: { free_mib: { min: contended.length ? 899 : 900 } } },
    memory: { peak_working_set_bytes: { max: 100 }, ram_available_bytes: { min: 50 } },
  };
  Object.assign(data, { attempts, errors: [], aux_after: true, monitor });
  data.summary = summarise(data);
  save(join(dir, 'results.json'), data);
}
function fixture(t, stockOptions = {}, candidateOptions = {}) {
  const dir = fs.mkdtempSync(join(tmpdir(), 'fyodor-audit-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const paths = ['stock', 'zen', 'extra', 'rule.json', 'extra-zen'].map((n) => join(dir, n)),
    [s, c, , rule] = paths;
  session(s, stockOptions);
  session(c, { reference: s, ...candidateOptions });
  save(rule, {
    floor_mib: 900,
    additional_stock_rounds: 2,
    repeat_warmups: 1,
    known_affected_stock_indices: [5, 6, 7, 8, 9],
    declared: '2026-12-11T21:00:00+00:00',
  });
  return paths;
}
test('stock replay uses first five clean attempts including exact floor', (t) => {
  const [s, c, e, r] = fixture(t, { contended: [0, 5, 6, 7, 8, 9] }, { contended: [1] });
  session(e, { trials: 2 });
  const [a, ids] = compare(s, c, e, r),
    [p, code, l] = a.results;
  assert.deepEqual(a.selection.excluded, [5, 6, 7, 8, 9]);
  assert.deepEqual(p.stock_indices, [3, 12, 15, 21, 24]);
  assert.deepEqual(code.stock_indices, [4, 10, 13, 16, 22]);
  assert.deepEqual(code.unused_stock_indices, [25]);
  assert.deepEqual(l.stock_indices, [11, 14, 17, 23, 26]);
  assert.equal(p.original_stock_median, 512 / 137);
  assert.equal(p.stock.median, 512 / 134);
  assert.deepEqual([a.matched, ids.length], [15, 5]);
  assert.ok(a.output_parity && a.baseline_parity);
  assert.equal(a.candidate_gate, 'FAIL');
});
function supplement(t, options) {
  const paths = fixture(t, { contended: [5, 6, 7, 8, 9] }, { contended: [9, 10, 11] });
  session(paths[2], { trials: 2 });
  session(paths[4], { trials: 1, variant: 'zen', ...options });
  return paths;
}
test('candidate replay replaces three contended rows only', (t) => {
  const paths = supplement(t);
  assert.throws(() => compare(...paths.slice(0, 4)));
  const [a] = compare(...paths);
  assert.deepEqual(a.selection.excluded_candidate, [9, 10, 11]);
  for (const [i, r] of a.results.entries()) {
    assert.deepEqual(r.candidate_indices, [3 + i, 6 + i, 12 + i, 15 + i, 21 + i]);
    assert.deepEqual(r.unused_candidate_indices, []);
    assert.equal(r.original_candidate_median, 512 / (73 + i));
    assert.equal(r.candidate.median, 512 / (70 + i));
    assert.equal(r.speedup, r.candidate.median / r.stock.median);
  }
  assert.equal(a.matched, 15);
  assert.ok(a.baseline_parity);
});
test('supplement must reproduce original candidate', (t) => {
  const paths = supplement(t, { mismatch: 'code' });
  assert.throws(() => compare(...paths), /Session replay differs/);
});
test('replay requires enough clean rows and an advance rule', (t) => {
  const [s, c, e, r] = fixture(t, { contended: [3, 6, 9] });
  session(e, { trials: 2 });
  assert.throws(() => compare(s, c, e, r), /Insufficient uncontended/);
  save(r, { ...json(r), declared: '2026-12-13T00:00:00+00:00' });
  assert.throws(() => compare(s, c, e, r), /Late selection/);
});
test('different token invalidates affected speedup', (t) => {
  const [s, c] = fixture(t, {}, { mismatch: 'code' }),
    [a] = compare(s, c),
    [p, code, l] = a.results;
  assert.equal(a.matched, 10);
  assert.ok(!a.output_parity && !a.baseline_parity);
  assert.equal(code.first_different_index, 217);
  assert.equal(code.speedup, null);
  assert.ok(p.speedup > 1 && l.speedup > 1);
});
test('different commit groups invalidate parity despite equal tokens', (t) => {
  const [s, c] = fixture(t, {}, { regroup: 'prose' }),
    [a] = compare(s, c);
  assert.equal(a.matched, 15);
  assert.equal(a.results[0].identical_commit_groups, 0);
  assert.equal(a.results[0].speedup, null);
  assert.ok(!a.output_parity && !a.baseline_parity);
});
test('each median must at least tie stock', (t) => {
  const [s, c] = fixture(t, {}, { base: { prose: 128, code: 129 } }),
    [a] = compare(s, c),
    [p, code, l] = a.results;
  assert.ok(a.output_parity);
  assert.equal(p.speedup, 1);
  assert.ok(
    p.baseline_parity &&
      l.baseline_parity &&
      code.speedup < 1 &&
      !code.baseline_parity &&
      !a.baseline_parity,
  );
});
test('matching claim rechecked against raw tokens', (t) => {
  const [s, c] = fixture(t, {}, { mismatch: 'retrieval' }),
    path = join(c, 'results.json'),
    d = json(path);
  for (const r of d.attempts) r.matched = true;
  d.summary = summarise(d);
  writeLines(join(c, 'attempts.jsonl'), d.attempts);
  save(path, d);
  assert.throws(() => compare(s, c), /Misreported parity/);
});
test('runtime and precision must match', (t) => {
  const [s, c] = fixture(t),
    paths = ['manifest.json', 'results.json'].map((p) => join(c, p)),
    originals = paths.map(json);
  for (const [k, v] of [
    ['ggml-cuda.dll', 'other'],
    ['ggml-cpu.dll', 'stock'],
    ['llama.dll', null],
    ['unexpected.dll', 'extra'],
    ['kv', 'q8_0'],
  ]) {
    for (const [i, p] of paths.entries()) {
      const d = structuredClone(originals[i]),
        fields = k === 'kv' ? d.settings : d.build.dlls;
      if (v === null) delete fields[k];
      else fields[k] = v;
      save(p, d);
    }
    assert.throws(() => compare(s, c), /runtime|settings|DLL/);
  }
});
test('check driver clock even when saved attempts agree', (t) => {
  const [s] = fixture(t),
    p = join(s, 'raw-05.json'),
    raw = json(p),
    gaps = [...raw.gaps_ms];
  gaps[0]++;
  for (const [k, v] of Object.entries({
    gaps_ms: gaps,
    verify_s: raw.seconds,
    ttft_ms: raw.prefill_ms - 1,
    draft_s: Infinity,
  })) {
    fs.writeFileSync(p, JSON.stringify({ ...raw, [k]: v }));
    assert.throws(() => read(s), /wall-clock/);
  }
});
test('failed candidate is not comparable', (t) => {
  const [s, c] = fixture(t),
    p = join(c, 'results.json'),
    d = json(p);
  d.monitor.exit_code = 1;
  save(p, d);
  assert.throws(() => compare(s, c), /Incomplete process/);
});
test('auxiliary calls checked at every step', (t) => {
  const [s] = fixture(t),
    path = join(s, 'run.log'),
    log = fs.readFileSync(path, 'utf8');
  for (const [k, v] of [
    ['image_cos=1', 'image_cos=0.8'],
    ['embedding_tokens=19', 'embedding_tokens=0'],
    ['overlap_end=1.05', 'overlap_end=1'],
    ['embedding_ms=50', 'embedding_ms=1'],
  ]) {
    fs.writeFileSync(path, log.replace(k, v));
    assert.throws(() => read(s), /auxiliary/i);
  }
});
test('partial kernel dispatch cannot qualify', (t) => {
  const [, c] = fixture(t),
    path = join(c, 'raw-03.json'),
    d = json(path);
  d.four_calls--;
  save(path, d);
  assert.throws(() => read(c), /four-column/);
});
test('import reports rate failure separately from parity', (t) => {
  const [s, c] = fixture(t),
    [report] = compare(s, c);
  report.files = { target: { name: 'model.gguf' } };
  const d = desktop_report(report);
  assert.ok(d.baseline_parity);
  assert.equal(d.summary.length, 6);
  for (const r of d.summary) {
    assert.equal(d.configs[r.config].kv, 'f16');
    assert.deepEqual([r.size, r.trials, r.status], [65536, 5, 'FAIL']);
  }
});
