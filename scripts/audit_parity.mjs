import { join, resolve } from 'node:path';
import {
  ROOT,
  cli,
  options,
  digest,
  ids_hash,
  check,
  equal,
  median,
  sum,
  quantile,
  read as text,
  json,
  save,
} from './bench_common.mjs';

import { score_lookup } from './audit_split.mjs';
import { schedule, verify, verify_log, summarise } from './run_parity.mjs';
import { machine_key } from './run_split.mjs';
import { Vocab } from './prepare_decode_suite.mjs';
import { inspect, FILES } from './prepare_parity.mjs';
import { CASES, workload } from './qualify_decode.mjs';
import { numbered } from './bench_driver.mjs';
import { summary } from './monitor_split.mjs';

export function verify_probes(log, rows) {
  const probes = log
    .split(/\r?\n/)
    .filter((l) => l.startsWith('FY_AUX_PROBE '))
    .map((l) =>
      Object.fromEntries(
        l
          .trim()
          .split(/\s+/)
          .slice(1)
          .map((f) => f.split('=')),
      ),
    );
  check(
    equal(
      probes.map((p) => p.phase),
      ['before', ...rows.map(() => 'during'), 'after'],
    ),
    'Unexpected auxiliary sequence',
  );
  for (const [i, p] of probes.entries()) {
    check(
      equal([+p.image_tokens, +p.image_dim, +p.embedding_tokens, +p.embedding_dim], [70, 5376, 19, 768]),
      'Unexpected auxiliary output shape',
    );
    check(
      [p.image_cos, p.embedding_cos].every((x) => x >= 0.99999 && x <= 1.00000001),
      'Auxiliary result drifted',
    );
    const reported = +p.overlap_ms,
      duration = 1000 * (p.overlap_end - p.overlap_start);
    check(
      Math.abs(reported - duration) < 0.001 &&
        reported > 0 &&
        reported <= Math.min(p.image_ms, p.embedding_ms) + 0.001,
      'Inconsistent auxiliary clock',
    );
    const r = rows[i - 1];
    if (r)
      check(
        reported + 0.001 >= r.overlap_ms && Math.max(p.image_ms, p.embedding_ms) <= r.aux_ms + 0.001,
        'Auxiliary interval does not fit in decode',
      );
  }
}
const records = (path) =>
  text(path)
    .trimEnd()
    .split(/\r?\n/)
    .map((line) => JSON.parse(line));
export function read(dir, trials = 5) {
  const d = json(join(dir, 'results.json')),
    plan = json(join(dir, 'manifest.json'));
  for (const k of [
    'protocol',
    'files',
    'inputs',
    'schedule',
    'settings',
    'hardware',
    'build',
    'variant',
  ])
    check(k in d && equal(d[k], plan[k]), 'Predeclared configuration changed at ' + k);
  check(equal(d.schedule, schedule(65536, 512, [3], trials, 1, CASES)), 'Wrong primary order');
  const count = d.schedule.length;
  check(
    !d.errors.length &&
      d.aux_after &&
      d.monitor.exited &&
      d.monitor.exit_code === 0 &&
      d.attempts.length === count,
    'Incomplete process',
  );
  check(equal(d.attempts, records(join(dir, 'attempts.jsonl'))), 'Incomplete attempt log');
  const log = text(join(dir, 'run.log')).replaceAll('\r\n', '\n'),
    parts = log.split('FY_ROUND index=');
  check(
    parts.length === count + 1 &&
      log.split('FY_AUX_PROBE phase=during').length === count + 1 &&
      parts.at(-1).includes('FY_AUX_PROBE phase=after') &&
      !log.includes('FY_ERROR'),
    'Missing model activity',
  );
  check(
    [
      'embedding_dim=768',
      'image_dim=5376',
      'FY_AUX_LOAD_BEGIN projector_gpu=0 embedding_gpu=0 threads=1',
      'shared_kv=1 ctx=66304 ubatch=1 device=CUDA0',
    ].every((s) => log.includes(s)),
    'Different projector, embedding or MTP policy',
  );
  verify_probes(log, d.attempts);
  const hashes = {},
    ids = [];
  for (const [i, job] of d.schedule.entries()) {
    const row = d.attempts[i],
      part = parts[i + 1];
    check(row.valid && Object.keys(job).every((k) => row[k] === job[k]), 'Invalid attempt');
    check(
      part.startsWith(i + ' initial_depth=0 n=65536 outputs=512 draft=3\n'),
      'Incorrect round settings',
    );
    verify_log(parts[0] + 'FY_ROUND index=' + part, i, job, d.variant);
    const positions = part
      .split('\n')
      .filter((l) => l.startsWith('FY_PREFILL position='))
      .map((l) => Number(l.split('=')[1]));
    check(
      equal(
        positions,
        Array.from({ length: 16 }, (_, i) => 4096 * (i + 1)),
      ),
      'Incomplete prefill sequence',
    );
    const rec = json(join(dir, numbered('raw', i)));
    check(
      Math.abs(rec.ttft_ms - rec.prefill_ms - rec.handoff_ms) < 0.001 && rec.handoff_ms >= 0,
      'Invalid wall-clock handoff',
    );
    ids.push(rec.ids);
    verify(rec, job, d.variant);
    if (d.variant === 'zen') {
      let position = 0,
        full = 0;
      for (const k of rec.groups) {
        if (position <= 508) full++;
        position += k;
      }
      check(rec.four_calls === 181 * full, 'Incomplete four-column verification');
    }
    check(
      Object.keys(rec).every((k) => equal(row[k], rec[k])),
      'Report differs from driver',
    );
    hashes[row.name] ??= row.output_hash;
    check(hashes[row.name] === row.output_hash, 'Unstable outputs');
  }
  check(equal(summarise(d), d.summary), 'Summary differs from trial rows');
  return [d, ids];
}
function instant(iso) {
  // Preserve microseconds for samples on a trial boundary.
  const millis = Date.parse(iso);
  check(Number.isFinite(millis), 'Invalid timestamp');
  const digits = iso.match(/\.(\d+)/)?.[1] ?? '';
  return millis * 1000 + Number(digits.padEnd(6, '0').slice(3, 6));
}
export function minimum_vram(dir, rows) {
  const samples = records(join(dir, 'monitor.jsonl'))
    .filter((s) => s.gpus?.length)
    .map((s) => [instant(s.utc), s.gpus[0].free_mib]);
  return rows.map((row) => {
    const start = instant(row.started),
      end = instant(row.finished),
      window = samples.filter(([t]) => t >= start && t <= end).map(([, m]) => m);
    check(window.length && window.every(Number.isFinite), 'No VRAM samples for attempt');
    return Math.min(...window);
  });
}
function extend(dir, primary, trials, rule, rows, free) {
  const [extra, ids] = read(dir, trials);
  check(instant(rule.declared) < instant(extra.started), 'Late selection rule');
  for (const k of ['variant', 'protocol', 'settings', 'files', 'inputs', 'build'])
    check(equal(primary[k], extra[k]), 'Supplement changed ' + k);
  check(
    equal(machine_key(primary.hardware), machine_key(extra.hardware)),
    'Supplement hardware changed',
  );
  for (const [i, row] of extra.attempts.entries()) {
    const [first, original] = rows[CASES.indexOf(row.name)];
    check(
      equal(ids[i], original) && equal(row.groups, first.groups),
      'Session replay differs from original',
    );
    rows.push([row, ids[i]]);
  }
  free.push(...minimum_vram(dir, extra.attempts));
  return extra.monitor;
}
function metrics(pairs) {
  const g = pairs.map(([r]) => r),
    med = (k) => median(g.map((r) => r[k])),
    gaps = g.flatMap((r) => r.gaps_ms);
  const accepted = sum(g, (r) => r.accepted),
    proposed = sum(g, (r) => r.proposed),
    cycles = sum(g, (r) => r.cycles);
  return {
    output_hash: g[0].output_hash,
    rates: g.map((r) => r.rate),
    median: med('rate'),
    p50_ms: quantile(gaps, 0.5),
    p95_ms: quantile(gaps, 0.95),
    max_ms: Math.max(...gaps),
    prefill_s: med('prefill_ms') / 1000,
    ttft_s: med('ttft_ms') / 1000,
    decode_s: med('seconds'),
    verify_s: med('verify_s'),
    draft_s: med('draft_s'),
    aux_s: med('aux_ms') / 1000,
    min_overlap_ms: Math.min(...g.map((r) => r.overlap_ms)),
    accepted,
    proposed,
    acceptance: accepted / proposed,
    cycles,
    rollbacks: sum(g, (r) => r.rollbacks),
    kernel_calls: sum(g, (r) => r.four_calls),
    handoff_ms: med('handoff_ms'),
    peak_rss_bytes: Math.max(...g.map((r) => r.peak_rss_bytes ?? 0)),
    effective_tokens_per_cycle: 2560 / cycles,
    remaining_ms: Math.max(0, 1000 / med('rate') - 1000 / 30),
  };
}
export function compare(stock, candidate, supplement, selection, extraCandidate) {
  check(
    Boolean(supplement) === Boolean(selection) && (!extraCandidate || selection),
    'Provide a selection rule and supplementary stock results together',
  );
  const [a, left] = read(stock),
    [b, right] = read(candidate);
  check(a.variant === 'stock' && ['fork', 'zen'].includes(b.variant), 'Wrong engine pair');
  check(b.reference_sha256 === digest(join(stock, 'results.json')), 'Stock report mismatch');
  for (const k of ['protocol', 'schedule', 'settings', 'files', 'inputs'])
    check(equal(a[k], b[k]), 'Pair differs at ' + k);
  for (const k of ['revision', 'compiler', 'sources'])
    check(equal(a.build[k], b.build[k]), 'Different driver ' + k);
  check(equal(b.build.flags, [...a.build.flags, '-DFY_FORK']), 'Unexpected driver flags');
  check(equal(machine_key(a.hardware), machine_key(b.hardware)), 'Hardware changed');
  check(
    equal(Object.keys(a.build.dlls).sort(), Object.keys(b.build.dlls).sort()),
    'Different runtime file list',
  );
  const changed = Object.keys(a.build.dlls).filter((k) => a.build.dlls[k] !== b.build.dlls[k]);
  check(
    equal(changed.toSorted(), b.variant === 'zen' ? ['ggml-cpu.dll', 'llama.dll'] : ['llama.dll']),
    'Unexpected runtime change',
  );
  const stockRows = a.attempts.map((r, i) => [r, left[i]]),
    candidateRows = b.attempts.map((r, i) => [r, right[i]]);
  let adjusted;
  if (supplement) {
    const rule = json(selection);
    check(rule.floor_mib === 900 && rule.additional_stock_rounds === 2, 'Wrong selection plan');
    const free = minimum_vram(stock, a.attempts),
      freeB = minimum_vram(candidate, b.attempts);
    adjusted = {
      rule,
      stock_mib: free,
      candidate_mib: freeB,
      supplement_sha256: digest(join(supplement, 'results.json')),
      supplement_monitor: extend(supplement, a, 2, rule, stockRows, free),
    };
    if (extraCandidate) {
      adjusted.candidate_supplement_sha256 = digest(join(extraCandidate, 'results.json'));
      adjusted.candidate_supplement_monitor = extend(extraCandidate, b, 1, rule, candidateRows, freeB);
    }
    for (const [rows, memory, k] of [
      [stockRows, free, 'excluded'],
      [candidateRows, freeB, 'excluded_candidate'],
    ])
      adjusted[k] = rows.flatMap(([trial], i) =>
        !trial.warmup && memory[i] < rule.floor_mib ? [i] : [],
      );
  }
  const results = [];
  let lookups = [];
  for (const name of CASES) {
    const idx = a.schedule.flatMap((job, i) => (job.name === name && !job.warmup ? [i] : []));
    check(
      idx.every((i) => b.attempts[i].matched === equal(left[i], right[i])),
      'Misreported parity',
    );
    const row = { name },
      pairs = {};
    for (const [k, rows, exclusion] of [
      ['stock', stockRows, 'excluded'],
      ['candidate', candidateRows, 'excluded_candidate'],
    ]) {
      let eligible = idx;
      if (adjusted) {
        row['original_' + k + '_median'] = median(idx.map((i) => rows[i][0].rate));
        eligible = rows.flatMap(([trial], i) =>
          trial.name === name && !trial.warmup && !adjusted[exclusion].includes(i) ? [i] : [],
        );
        check(eligible.length >= 5, 'Insufficient uncontended trials for ' + k + ' ' + name);
        row[k + '_indices'] = eligible.slice(0, 5);
        row['unused_' + k + '_indices'] = eligible.slice(5);
      }
      pairs[k] = eligible.slice(0, 5).map((i) => rows[i]);
      row[k] = metrics(pairs[k]);
    }
    const ids = pairs.stock.map(([, s], i) => [s, pairs.candidate[i][1]]);
    if (name === 'retrieval') lookups = ids;
    row.matched = ids.filter(([s, t]) => equal(s, t)).length;
    row.first_different_index =
      ids.map(([s, t]) => s.findIndex((x, i) => x !== t[i])).find((k) => k >= 0) ?? null;
    row.identical_commit_groups = pairs.stock.filter(([p], i) =>
      equal(p.groups, pairs.candidate[i][0].groups),
    ).length;
    row.output_parity = row.matched === 5 && row.identical_commit_groups === 5;
    row.speedup = row.output_parity ? row.candidate.median / row.stock.median : null;
    row.baseline_parity = row.output_parity && row.speedup >= 1;
    results.push(row);
  }
  const result = {
    protocol: a.protocol,
    files: a.files,
    inputs: a.inputs,
    settings: a.settings,
    changed_dlls: changed,
    results,
    matched_with_warmups: left.filter((s, i) => equal(s, right[i])).length,
    pairs: 15,
    matched: sum(results, (g) => g.matched),
    outputs_per_engine: 15 * 512,
    output_parity: results.every((r) => r.output_parity),
    baseline_parity: results.every((r) => r.baseline_parity),
    candidate_gate: results.some((r) => r.candidate.median < 30) ? 'FAIL' : 'UNVERIFIED',
  };
  for (const [k, data, dir] of [
    ['stock', a, stock],
    ['candidate', b, candidate],
  ]) {
    const m = data.monitor,
      gpus = Object.values(m.gpus);
    check(gpus.length === 1, 'Expected one GPU');
    result[k] = {
      build: data.build,
      sha256: digest(join(dir, 'results.json')),
      peak_process_bytes: m.memory.peak_working_set_bytes.max,
      free_ram_min_bytes: m.memory.ram_available_bytes.min,
      free_gpu_min_mib: gpus[0].free_mib.min,
      samples: m.samples,
    };
  }
  if (adjusted) result.selection = adjusted;
  return [result, lookups];
}

export function desktop_report(data) {
  const labels = { stock: 'llama.cpp + MTP', candidate: 'Fyodor + MTP' },
    summary = [];
  for (const r of data.results)
    for (const [key, config] of Object.entries(labels)) {
      const s = r[key],
        missed = s.median < 30;
      summary.push({
        config,
        workload: r.name,
        size: 65536,
        trials: s.rates.length,
        median: s.median,
        p95_ms: s.p95_ms,
        peak_rss_bytes: s.peak_rss_bytes,
        status: missed ? 'FAIL' : 'UNVERIFIED',
        reason: missed ? 'Median below 30 tok/s' : '',
      });
    }
  return {
    model: data.files.target.name,
    mode: 'hardware',
    protocol: data.protocol,
    configs: Object.fromEntries(Object.values(labels).map((label) => [label, { kv: 'f16' }])),
    summary,
    blockers: data.baseline_parity ? [] : ['Baseline parity failed.'],
    baseline_parity: data.baseline_parity,
    screened: 'selection' in data,
  };
}
export function verify_files(root, models, data) {
  for (const [role, name] of Object.entries(FILES))
    check(equal(inspect(join(models, name)), data.files[role]), 'Model changed during benchmark');
  for (const key of ['stock', 'candidate']) {
    const build = data[key].build,
      dir = join(root, 'parity', build.engine);
    check(equal(json(join(dir, 'build.json')), build), 'Staged manifest changed');
    check(digest(join(dir, 'parity.exe')) === build.executable, 'Staged driver changed');
    for (const [name, sha] of Object.entries(build.dlls))
      check(digest(join(dir, name)) === sha, 'Staged library changed at ' + name);
    for (const [name, sha] of Object.entries(build.sources))
      check(digest(join(ROOT, 'integration/llama', name)) === sha, 'Driver source changed at ' + name);
  }
}
cli(import.meta, (argv) => {
  const a = options(argv, ['root', 'stock', 'candidate', 'suite', 'models', 'out'], {
    extra_stock: null,
    extra_candidate: null,
    selection: null,
    desktop: null,
    original_out: null,
  });
  for (const dir of [a.stock, a.candidate, a.extra_stock, a.extra_candidate])
    if (dir) {
      const trace = summary(join(dir, 'monitor.jsonl'));
      check(
        equal(trace, json(join(dir, 'results.json')).monitor) && trace.gpu_missing_samples === 0,
        'Missing or inconsistent device samples',
      );
    }
  const [data, lookups] = compare(a.stock, a.candidate, a.extra_stock, a.selection, a.extra_candidate);
  const reports = [[a.out, data, lookups]];
  if (a.original_out) reports.push([a.original_out, ...compare(a.stock, a.candidate)]);
  verify_files(a.root, a.models, data);
  const vocab = new Vocab(resolve(a.root), resolve(a.models, FILES.target)),
    prompts = {};
  for (const name of CASES) {
    const body = (prompts[name] = workload(a.suite, name, 65536)),
      ids = vocab.tokenize(body, true);
    check(ids.length === 65536 && ids_hash(ids) === data.inputs[name], 'Different workload at ' + name);
  }
  for (const [path, report, pairs] of reports) {
    for (const [i, key] of ['stock', 'candidate'].entries())
      report[key].lookup = score_lookup(
        vocab,
        prompts.retrieval,
        pairs.map((pair) => pair[i]),
      );
    save(path, report);
  }
  if (a.desktop) save(a.desktop, desktop_report(data));
  console.log('Verified pairs', data.matched, '/', data.pairs);
  console.log('Output parity', data.output_parity, 'baseline parity', data.baseline_parity);
  for (const r of data.results) console.log(r.name, r.stock.median, r.candidate.median, r.speedup);
  if (!data.baseline_parity) process.exitCode = 1;
});
