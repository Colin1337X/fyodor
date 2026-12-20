import fs from 'node:fs';
import { join, resolve, dirname, basename } from 'node:path';
import {
  ROOT,
  cli,
  options,
  clean_env,
  digest,
  ids_hash,
  check,
  equal,
  median,
  sum,
  quantile,
  utc,
  json,
  save,
} from './bench_common.mjs';

import { CASES, OWNER, hardware } from './qualify_decode.mjs';
import { FILES } from './prepare_parity.mjs';
import { MIB, plan_split } from './split_budget.mjs';
import { buffers, machine_key } from './run_split.mjs';
import { drive, numbered } from './bench_driver.mjs';
export function schedule(depth, outputs, widths, trials, warmups, names) {
  const list = [];
  for (let round = 0 - warmups; round < trials; round++)
    for (const name of names)
      for (const draft of widths) list.push({ name, depth, outputs, draft, round, warmup: round < 0 });
  return list;
}
export function verify(r, job, variant) {
  const { depth: n, outputs: count, draft } = job,
    { groups, gaps_ms: gaps } = r;
  check(
    r.engine === (variant === 'stock' ? 'stock' : 'fyodor') &&
      r.kv === 'f16' &&
      r.depth === n &&
      r.allocated_context === 66304 &&
      r.final_depth === n + count &&
      r.committed === count &&
      r.draft === draft,
    'Incorrect engine, KV, depth or token count',
  );
  check(
    r.ids.length === count + 1 && r.ids.every((i) => Number.isInteger(i) && i >= 0 && i < 262144),
    'Invalid output IDs',
  );
  check(
    gaps.length === count &&
      gaps.every((t) => Number.isFinite(t) && t >= 0) &&
      r.seconds > 0 &&
      Math.abs(sum(gaps) - 1000 * r.seconds) < 0.01,
    'Invalid wall-clock timing',
  );
  check(
    ['prefill_ms', 'ttft_ms', 'draft_s', 'verify_s', 'seconds', 'aux_ms', 'overlap_ms'].every(
      (k) => Number.isFinite(r[k]) && r[k] >= 0,
    ) &&
      r.prefill_ms > 0 &&
      r.ttft_ms >= r.prefill_ms &&
      r.draft_s + r.verify_s <= r.seconds + 0.002,
    'Invalid wall-clock phase timing',
  );
  check(
    groups.length === r.cycles &&
      groups.every((k) => Number.isInteger(k) && k >= 1 && k <= draft + 1) &&
      sum(groups) === count,
    'Incorrect speculative commit lengths',
  );
  let proposed = 0,
    accepted = 0,
    rollbacks = 0,
    done = 0;
  for (const k of groups) {
    const requested = Math.min(count - done - 1, draft);
    proposed += requested;
    accepted += k - 1;
    if (k - 1 !== requested) rollbacks++;
    done += k;
  }
  check(
    accepted === r.accepted &&
      proposed === r.proposed &&
      rollbacks === r.rollbacks &&
      (!draft || proposed > 0) &&
      r.verify_s > 0 &&
      (!draft || r.draft_s > 0),
    'Speculation counters disagree with issued tokens',
  );
  check(
    r.overlap_ms > 0 && r.overlap_ms <= r.aux_ms && r.aux_ms <= r.seconds * 1000 + 0.01,
    'Concurrent projector and embedding not confirmed',
  );
  check(r.vram_free > 0 && r.ram_free > 0, 'No memory evidence');
  check(Number.isInteger(r.four_calls) && r.four_calls >= 0, 'Invalid dispatch count');
  if (variant === 'zen' && draft === 3 && count >= 4)
    check(r.four_calls > 0, 'Multi-column CPU dispatch did not execute');
  else if (variant !== 'zen') check(r.four_calls === 0, 'Unexpected custom kernel in control');
  Object.assign(r, {
    output_hash: ids_hash(r.ids),
    rate: count / r.seconds,
    p50_ms: quantile(gaps, 0.5),
    p95_ms: quantile(gaps, 0.95),
    max_ms: Math.max(...gaps),
    acceptance: proposed ? accepted / proposed : null,
  });
  delete r.ids;
}
export function verify_log(log, index, job, variant) {
  const target = log.split('FY_TARGET_END')[0],
    m = buffers(target);
  check(
    Object.entries({ CPU_model: 13118.05, CUDA0_model: 4688.27, CUDA0_KV: 6380 }).every(
      ([k, v]) => Math.abs(m[k] - v) < 2,
    ),
    'Unexpected target allocation',
  );
  check(
    [
      'FY_MTP arch=gemma4-assistant',
      'ctx_other=target shared_kv=1',
      'FY_AUX_LOAD_END',
      'FY_AUX_PROBE phase=before',
      'FY_READY',
    ].every((s) => log.includes(s)) && /flash_attn\s*=\s*enabled/.test(target),
    'Incomplete four-model admission',
  );
  check(target.includes('FY_FORK weights=') === (variant !== 'stock'), 'Wrong engine identity');
  const stage = log.split('FY_ROUND index=').at(-1);
  check(
    stage.startsWith(index + ' initial_depth=0 ') &&
      stage.includes('FY_DECODE depth=' + job.depth + ' ') &&
      stage.includes('FY_AUX_PROBE phase=during'),
    'Incomplete per-trial evidence',
  );
  check(!stage.includes('FY_ERROR'), 'Runtime error');
}
export function summarise(d) {
  const rows = [];
  for (const name of d.names)
    for (const draft of d.widths) {
      const g = d.attempts.filter((a) => a.name === name && a.draft === draft && a.valid && !a.warmup);
      if (!g.length) continue;
      const med = (k) => median(g.map((r) => r[k])),
        gaps = g.flatMap((r) => r.gaps_ms),
        rate = med('rate'),
        proposed = sum(g, (r) => r.proposed),
        accepted = sum(g, (r) => r.accepted);
      const status =
        g[0].depth === 65536 && g[0].outputs === 512 && g.length >= 5 && rate < 30
          ? 'FAIL'
          : 'UNVERIFIED';
      rows.push({
        name,
        draft,
        valid: g.length,
        median: rate,
        min_rate: Math.min(...g.map((r) => r.rate)),
        max_rate: Math.max(...g.map((r) => r.rate)),
        p50_ms: quantile(gaps, 0.5),
        p95_ms: quantile(gaps, 0.95),
        max_ms: Math.max(...gaps),
        wall_s: med('seconds'),
        prefill_s: med('prefill_ms') / 1000,
        ttft_s: med('ttft_ms') / 1000,
        draft_s: med('draft_s'),
        verify_s: med('verify_s'),
        aux_ms: med('aux_ms'),
        overlap_ms: med('overlap_ms'),
        accepted,
        proposed,
        acceptance: proposed ? accepted / proposed : null,
        matched: g.filter((r) => r.matched).length,
        hashes: new Set(g.map((r) => r.output_hash)).size,
        remaining_ms: Math.max(0, 1000 / rate - 1000 / 30),
        status,
      });
    }
  return rows;
}
function report(out, d) {
  d.summary = summarise(d);
  save(join(out, 'results.json'), d);
  const lines = [
    '# Four-model decode',
    '',
    'Engine ' + d.variant,
    '',
    '| Workload | Draft | Trials | Median tok/s | Gap p95 ms | Accepted | Status |',
    '|---|---:|---:|---:|---:|---:|---|',
  ];
  for (const s of d.summary)
    lines.push(
      '| ' +
        [
          s.name,
          s.draft,
          s.valid,
          s.median.toFixed(3),
          s.p95_ms.toFixed(2),
          s.accepted + '/' + s.proposed,
          s.status,
        ].join(' | ') +
        ' |',
    );
  fs.writeFileSync(join(out, 'RESULTS.md'), [...lines, '', ...d.errors, ''].join('\n'));
}
function execute(out, exe, models, jobs, prompts, data, reference, refdir) {
  const baseline = {};
  return drive({
    out,
    exe,
    args: models,
    env: { ...clean_env(), GGML_OP_OFFLOAD_MIN_BATCH: '32' },
    jobs,
    data,
    prefix: 'raw',
    report,
    prompt: (j) => [j.depth, j.outputs, j.draft, prompts[j.name]].join(' '),
    validate: ({ row, raw, ids, index, log }) => {
      verify(raw, row, data.variant);
      Object.assign(row, raw);
      verify_log(log, index, row, data.variant);
      const key = row.name + '-' + row.draft;
      baseline[key] ??= row.output_hash;
      check(baseline[key] === row.output_hash, 'Repeated greedy output changed');
      if (reference) {
        const source = reference.attempts[index];
        row.matched = row.output_hash === source.output_hash;
        if (row.matched) row.relative = row.rate / source.rate;
        else {
          const ref = json(join(refdir, numbered('raw', index))).ids;
          row.first_difference = ids.findIndex((v, i) => v !== ref[i]);
        }
      }
    },
    after: (log) => {
      check(
        log.includes('FY_AUX_PROBE phase=after'),
        'Auxiliary output consistency unconfirmed after decode',
      );
      data.aux_after = true;
    },
  });
}

function referenceFor(folder, d) {
  const path = join(folder, 'results.json'),
    ref = json(path);
  check(
    ref.variant === 'stock' &&
      ref.aux_after &&
      !ref.errors.length &&
      ref.attempts.length === d.schedule.length &&
      ref.attempts.every((r) => r.valid),
    'Incomplete stock baseline',
  );
  for (const k of ['protocol', 'schedule', 'settings', 'files', 'inputs'])
    check(equal(ref[k], d[k]), 'Unmatched reference ' + k);
  for (const k of ['revision', 'compiler', 'sources'])
    check(equal(ref.build[k], d.build[k]), 'Unmatched harness ' + k);
  check(equal(machine_key(ref.hardware), machine_key(d.hardware)), 'Hardware mismatch');
  check(
    equal(Object.keys(ref.build.dlls).sort(), Object.keys(d.build.dlls).sort()),
    'Different runtime file list',
  );
  for (const [name, sha] of Object.entries(d.build.dlls)) {
    if (name === 'llama.dll' || (d.variant === 'zen' && name === 'ggml-cpu.dll')) continue;
    check(ref.build.dlls[name] === sha, 'Unmatched runtime ' + name);
  }
  d.reference_sha256 = digest(path);
  return ref;
}
cli(import.meta, async (argv) => {
  const a = options(argv, ['root', 'models', 'out', 'variant'], {
    reference: null,
    case: 'all',
    widths: [3],
    depth: 65536,
    outputs: 512,
    warmups: 1,
    trials: 5,
  });
  check(
    ['stock', 'fork', 'zen'].includes(a.variant) && [...CASES, 'all'].includes(a.case),
    'Invalid variant or case',
  );
  check(
    a.widths.every((x) => /^[0-8]$/.test(x)),
    'Expected widths 0 through 8',
  );
  const widths = a.widths.map(Number);
  check(widths.length === new Set(widths).size, 'Duplicate widths');
  check(
    [512, 65536].includes(a.depth) &&
      a.outputs >= 1 &&
      a.outputs <= 512 &&
      [0, 1].includes(a.warmups) &&
      a.trials >= 1 &&
      a.trials <= 5,
    'Invalid depth, outputs, warmups or trials',
  );
  const root = resolve(a.root),
    area = join(root, 'parity'),
    out = resolve(a.out);
  fs.mkdirSync(dirname(out), { recursive: true });
  fs.mkdirSync(out);
  const names = a.case === 'all' ? CASES : [a.case],
    jobs = schedule(a.depth, a.outputs, widths, a.trials, a.warmups, names);
  const d = {
    started: utc(),
    variant: a.variant,
    protocol: 'four-model-mtp-1',
    schedule: jobs,
    names,
    widths,
    attempts: [],
    errors: [],
    aux_after: false,
    settings: {
      clock: 'llama_time_us / QueryPerformanceCounter',
      threads: 4,
      ubatch: 512,
      kv: 'f16',
      capacity: 66304,
      lookahead: 32,
      policy: 'host-ffn',
      mtp: 'shared-kv-cuda',
      projector: 'cpu',
      embedding: 'cpu',
      aux_threads_each: 1,
      aux_calls_per_trial: 1,
      offload_min_batch: 32,
      sampler: 'greedy first maximum, fixed-length including EOS',
    },
  };
  try {
    const folder = join(area, a.variant),
      build = (d.build = json(join(folder, 'build.json'))),
      exe = join(folder, 'parity.exe');
    check(build.engine === a.variant && digest(exe) === build.executable, 'Driver mismatch');
    for (const [name, sha] of Object.entries(build.dlls))
      check(
        name === basename(name) && digest(join(folder, name)) === sha,
        'Runtime mismatch at ' + name,
      );
    for (const [name, sha] of Object.entries(build.sources))
      check(
        digest(join(ROOT, 'integration/llama', name)) === sha,
        'Rebuild driver after modifying ' + name,
      );
    const prepared = json(join(area, 'inputs/manifest.json'));
    check(prepared.integration.base === build.revision, 'Incorrect tokenizer revision');
    d.files = prepared.files;
    const files = [];
    for (const [role, name] of Object.entries(FILES)) {
      const item = d.files[role],
        file = resolve(a.models, name),
        stat = fs.statSync(file, { bigint: true });
      check(
        name === item.name && Number(stat.size) === item.size && stat.mtimeNs === BigInt(item.modified),
        'File changed since hashing, run prepare_parity.mjs again',
      );
      files.push(file);
    }
    check(d.files.target.sha256 === OWNER, 'Different Gemma target');
    const prompts = {};
    d.inputs = {};
    for (const name of names) {
      const key = name + '-' + a.depth,
        buf = fs.readFileSync(join(area, 'inputs', key + '.bin'));
      check(buf.length === a.depth * 4, 'Wrong input length');
      const ids = Array.from({ length: a.depth }, (_, i) => buf.readUInt32LE(4 * i)),
        sha = ids_hash(ids);
      check(sha === prepared.inputs[key].sha256 && ids.every((x) => x < 262144), 'Input changed');
      d.inputs[name] = sha;
      prompts[name] = ids.join(' ') + '\n';
    }
    d.hardware = hardware();
    const reference = a.reference ? referenceFor(a.reference, d) : null;
    d.start_limits = plan_split(files[0], join(root, 'cuda23', 'fyodor-plan.exe')).limits;
    save(join(out, 'manifest.json'), d);
    check(
      d.start_limits.ram.free >= 15900 * MIB && d.start_limits.vram.free >= 12800 * MIB,
      'Insufficient headroom for all four models',
    );
    await execute(out, exe, files, jobs, prompts, d, reference, a.reference);
    if (d.summary.some((s) => s.status === 'FAIL')) process.exitCode = 1;
  } catch (e) {
    d.errors.push(e.message);
    console.error(e.message);
    process.exitCode = 2;
  } finally {
    d.finished = utc();
    report(out, d);
  }
});
