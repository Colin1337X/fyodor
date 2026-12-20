import fs from 'node:fs';
import { join, resolve, dirname, basename } from 'node:path';
import {
  ROOT,
  EXE,
  cli,
  options,
  exec,
  clean_env,
  digest,
  ids_hash,
  check,
  equal,
  sum,
  utc,
  timestamp,
  read,
  json,
  save,
} from './bench_common.mjs';

import { delimiter } from 'node:path';
import * as bench from './qualify_decode.mjs';
import { MIB, plan_split, UBATCHES } from './split_budget.mjs';
import { summary } from './monitor_split.mjs';
import { drive, numbered } from './bench_driver.mjs';
const ENGINES = { fork: 'llama-fyodor', stock: 'llama-stock', b10809: 'llama-b10809' };
export const DEPTH = 65536,
  OUTPUTS = 512;
export function buffers(log) {
  const values = {};
  for (const [, backend, kind, size] of log.matchAll(
    /\b(CUDA0|CPU|CUDA_Host)\s+(model|KV|compute)\s+buffer size\s*=\s*([0-9.]+) MiB/g,
  )) {
    const key = backend + '_' + kind;
    values[key] = +((values[key] ?? 0) + Number(size)).toFixed(2);
  }
  return values;
}
export function validate(r, c, log, e) {
  bench.verify(r, c, DEPTH, OUTPUTS);
  check(
    r.allocated_context >= DEPTH + OUTPUTS + 32 && r.ubatch === c.ubatch,
    'Insufficient capacity or a different microbatch size',
  );
  check(
    r.execution === c.execution &&
      r.gpu_layers === c.layers &&
      r.vram_free_before > r.vram_free_weights &&
      r.vram_free_weights > r.vram_free_context &&
      r.vram_free_context > 0,
    'Requested device placement did not execute',
  );
  check(/flash_attn\s*=\s*enabled/.test(log), 'Flash attention unconfirmed');
  const measured = (r.buffer_mib = buffers(log));
  for (const [key, estimate] of Object.entries({
    CPU_model: e.ram.weights,
    CUDA0_model: e.vram.weights,
    CUDA0_KV: e.vram.kv,
    CPU_KV: e.ram.kv,
  })) {
    const delta = estimate - (measured[key] ?? 0) * MIB;
    if (key === 'CPU_model' && e.tied_output_copy_bytes) {
      r.cpu_output_table_reused = Math.abs(delta - e.tied_output_copy_bytes) <= 2 * MIB;
      if (r.cpu_output_table_reused) continue;
    }
    check(Math.abs(delta) <= 2 * MIB, 'Unexpected allocation for ' + key);
  }
  if (c.engine === 'llama-fyodor')
    check(
      Math.abs(r.device_weights_bytes - e.vram.weights) <= 2 * MIB &&
        Math.abs(r.device_kv_bytes - e.vram.kv) <= 2 * MIB,
      'Fork buffer counters disagree with selected placement',
    );
  else if (!r.device_weights_bytes)
    for (const key of ['device_weights_bytes', 'device_kv_bytes', 'device_scratch_bytes']) delete r[key];
  check(r.prefill_ms > 0, 'Invalid prefill time');
  r.output_hash = ids_hash(r.ids);
  delete r.ids;
  r.prefill_rate = (1000 * DEPTH) / r.prefill_ms;
}
export function plan_config(engine, policy, threads = 4, ubatch = 512) {
  const host = policy === 'host-ffn';
  check(
    Object.hasOwn(ENGINES, engine) && threads >= 1 && threads <= 64 && UBATCHES.includes(ubatch),
    'Invalid engine, threads or microbatch',
  );
  check(host || /^([1-9]|[1-5][0-9]|60)$/.test(policy), 'Use host-ffn or 1 through 60 GPU layers');
  return {
    engine: ENGINES[engine],
    compute: 'split',
    page: 0,
    kv: 'f16',
    policy,
    execution: host ? 'cuda-attn-cpu-ffn' : 'cpu-cuda-layers',
    layers: host ? 60 : Number(policy),
    threads,
    ubatch,
  };
}
export function runtime(root, engine, c, rounds) {
  const dir = join(root, 'split', engine),
    exe = join(dir, 'fyodor-split.exe'),
    { library_dir: lib, ...record } = json(join(dir, 'driver.json'));
  check(
    record.engine === engine &&
      record.driver_sha256 === digest(exe) &&
      record.source_sha256 === digest(join(ROOT, 'backend/core/decode_trial.c')),
    'Rebuild the matching split driver',
  );
  if (engine !== 'b10809')
    check(
      equal(record.integration, json(join(ROOT, 'integration/llama/manifest.json'))),
      'Split build revision mismatch',
    );
  for (const [name, key] of Object.entries(record.libraries))
    check(
      name === basename(name) && digest(join(lib, name)) === key,
      'Runtime library changed since linking',
    );
  const env = {
    ...clean_env(),
    PATH: lib + delimiter + process.env.PATH,
    FYODOR_GGML_PLUGINS: lib,
    FYODOR_SPLIT: c.policy,
    NYA_CPU_THREADS: String(c.threads),
    FYODOR_ROUNDS: String(rounds),
    FYODOR_UBATCH: String(c.ubatch),
    GGML_OP_OFFLOAD_MIN_BATCH: '32',
  };
  return { exe, env, record };
}
function inputs(suite, exe, env, model, names, root) {
  const index = json(join(suite, 'manifest.json')).cases,
    hashes = [],
    prompts = {};
  for (const name of names) {
    const body = bench.workload(suite, name, DEPTH);
    const tokens = exec(exe, [model, '--encode'], { env, input: body, timeout: 180000 })
        .trim()
        .split(/\s+/)
        .map(Number),
      ids = ids_hash(tokens);
    const chunks = new Set();
    for (let i = 0; i < tokens.length; i += 32) chunks.add(tokens.slice(i, i + 32).join(','));
    check(
      tokens.length === DEPTH &&
        ids === index[name + '-' + DEPTH + '.txt'].ids_sha256 &&
        !hashes.some((h) => h.ids === ids) &&
        tokens.every((t) => Number.isInteger(t) && t >= 0 && t < 262144) &&
        new Set(tokens).size >= 80 &&
        chunks.size >= Math.floor(DEPTH / 40),
      'Invalid held-out input for ' + name,
    );
    for (const folder of ['stock/bin', 'fork/bin', 'c23'])
      check(
        equal(bench.encode(join(root, folder, 'fyodor-trial' + EXE), model, body), tokens),
        name + ' tokenizer mismatch',
      );
    prompts[name] = tokens.join(' ') + '\n';
    hashes.push({ name, size: DEPTH, count: tokens.length, ids });
  }
  return { prompts, hashes };
}
export function schedule(names, warmups, trials) {
  const rounds = [];
  for (let r = 0 - warmups; r < trials; r++) for (const n of names) rounds.push([r, n]);
  return rounds;
}
export function machine_key(h) {
  const gpu = h.gpu_snapshot?.split(',').slice(0, 3);
  check(gpu?.length === 3 && gpu.every(Boolean), 'Missing GPU identity for resume');
  return [h.os, h.cpu, h.logical_processors, h.dimms, gpu];
}
export function resume(source, out, d, c, policy, rounds) {
  const file = join(source, 'manifest.json'),
    old = json(file);
  check(old.scope === 'primary' && d.scope === 'primary', 'Only a primary run can be resumed');
  for (const k of [
    'mode',
    'protocol',
    'model_sha256',
    'build',
    'inputs',
    'configs',
    'warmups',
    'repetitions',
    'sampler',
    'seed',
    'sizes',
    'outputs',
    'lookahead',
  ])
    check(k in old && equal(old[k], d[k]), 'Incompatible prior run at ' + k);
  check(equal(machine_key(old.hardware), machine_key(d.hardware)), 'Different machine or driver');
  const rows = read(join(source, 'attempts.jsonl'))
      .trimEnd()
      .split(/\r?\n/)
      .map((line) => JSON.parse(line)),
    prev = old.schedule,
    n = rows.length;
  check(
    n && n < prev.length && !fs.existsSync(join(source, numbered('driver', n))),
    'Expected an interrupted run with a complete attempt prefix',
  );
  const sessions = old.previous_sessions ?? [],
    start = sum(sessions, (s) => s.completed);
  check(start < n, 'No new completed trials in prior session');
  const prefix = rows.map((r) => [r.round, r.name]),
    measured = prefix.filter(([r]) => r >= 0),
    planned = rounds.filter(([r]) => r >= 0),
    warmups = rounds.filter(([r]) => r < 0);
  check(
    equal(prefix, prev.slice(0, n)) &&
      equal(measured, planned.slice(0, measured.length)) &&
      equal(prev.slice(start, start + warmups.length), warmups) &&
      equal(prev.slice(n), planned.slice(measured.length)),
    'Inconsistent interrupted schedule or incomplete warmup',
  );
  const trace = summary(join(source, 'monitor.jsonl'));
  check(!trace.exited, 'Cannot resume an exited driver as an interruption');
  const log = read(join(source, 'run.log'));
  check(
    log.includes('FY_ROUND index=' + (n - start) + ' initial_depth=0'),
    'Missing evidence for interrupted attempt',
  );
  const pending = log.split('FY_ROUND').at(-1);
  sessions.push({
    completed: n - start,
    started: old.started,
    interrupted: {
      round: prev[n][0],
      name: prev[n][1],
      last_prefill: Math.max(
        0,
        ...Array.from(pending.matchAll(/FY_PREFILL position=(\d+)/g), (m) => +m[1]),
      ),
      status: 'interrupted without a driver result',
    },
    manifest_sha256: digest(file),
    monitor: trace,
    limits: old.limits,
    placement: old.placement,
  });
  let offset = 0;
  const hashes = {};
  for (const [number, session] of sessions.entries()) {
    const part = number === sessions.length - 1 ? log : read(join(source, 'session-' + number + '.log'));
    for (let idx = 0; idx < session.completed; idx++) {
      const i = offset + idx,
        row = rows[i],
        [round, name] = prefix[i];
      check(
        row.valid &&
          row.config === Object.keys(d.configs)[0] &&
          row.size === DEPTH &&
          row.warmup === round < 0 &&
          part.includes('FY_ROUND index=' + idx + ' initial_depth=0'),
        'Unverified prior trial',
      );
      const raw = json(join(source, numbered('driver', i)));
      validate(raw, c, part.slice(0, 131072), policy);
      hashes[name] ??= raw.output_hash;
      check(
        Object.keys(raw).every((k) => equal(row[k], raw[k])) && hashes[name] === raw.output_hash,
        'Prior driver evidence mismatch',
      );
    }
    offset += session.completed;
  }
  check(offset === n, 'Unaccounted prior attempts');
  for (const number of sessions.keys()) {
    const prior = 'session-' + number + '.log';
    fs.copyFileSync(join(source, number === sessions.length - 1 ? 'run.log' : prior), join(out, prior));
  }
  for (const i of rows.keys()) {
    const f = numbered('driver', i);
    fs.copyFileSync(join(source, f), join(out, f));
  }
  const remaining = warmups.concat(planned.slice(measured.length));
  Object.assign(d, { previous_sessions: sessions, attempts: rows, schedule: prefix.concat(remaining) });
  console.log(
    'Verified',
    measured.length,
    'timed trials. Running',
    remaining.length,
    'attempts including restart warmups.',
  );
  return remaining;
}

function report(out, d) {
  bench.assess(d);
  if (d.summary.some((s) => s.trials >= 5 && s.reason === 'Median below 30 tok/s')) {
    d.selected_gate = 'FAIL';
    if (d.model_sha256 === bench.REFERENCE) d.reference_gate = 'FAIL';
  }
  bench.finish(out, d);
}
function execute(exe, env, model, prompts, rounds, out, data, cfg, policy) {
  const config = Object.keys(data.configs)[0],
    baseline = {};
  for (const [i, row] of data.attempts.entries()) baseline[row.name] ??= i;
  return drive({
    out,
    exe,
    args: [model, DEPTH, OUTPUTS],
    env,
    jobs: rounds.map(([round, name]) => ({ config, name, round, size: DEPTH, warmup: round < 0 })),
    data,
    prefix: 'driver',
    report,
    prompt: (job) => prompts[job.name],
    validate: ({ row, raw, ids, index, log }) => {
      check(log.includes('FY_ROUND index=' + index + ' initial_depth=0'), 'Unverified cache reset');
      validate(raw, cfg, log.slice(0, 131072), policy);
      Object.assign(row, raw);
      const previous = (baseline[row.name] ??= data.attempts.length);
      if (previous !== data.attempts.length && data.attempts[previous].output_hash !== row.output_hash) {
        const first = json(join(out, numbered('driver', previous))).ids;
        row.first_divergence = ids.findIndex((v, i) => v !== first[i]);
        throw new Error('Greedy output diverged at token index ' + row.first_divergence);
      }
    },
  });
}
cli(import.meta, async (argv) => {
  const a = options(argv, ['root', 'model', 'suite'], {
    engine: 'fork',
    split: 'host-ffn',
    threads: 4,
    ubatch: 512,
    case: 'all',
    diagnostic: false,
    out: null,
    resume: null,
  });
  check([...bench.CASES, 'all'].includes(a.case), 'Invalid case');
  const root = resolve(a.root),
    model = resolve(a.model),
    names = a.case === 'all' ? bench.CASES : [a.case];
  const trials = a.diagnostic ? 1 : 5,
    warmups = a.diagnostic ? 0 : 1;
  let rounds = schedule(names, warmups, trials);
  const cfg = plan_config(a.engine, a.split, a.threads, a.ubatch),
    label = a.engine + '-' + a.split;
  const out = a.out || join(root, 'split', 'run-' + timestamp() + '-' + process.pid);
  fs.mkdirSync(dirname(out), { recursive: true });
  fs.mkdirSync(out);
  console.log('Evidence', out);
  const d = {
    mode: 'hardware',
    model: basename(model),
    selected_gate: 'UNVERIFIED',
    reference_gate: 'UNVERIFIED',
    protocol: 'split-64k-v1',
    sizes: [DEPTH],
    outputs: OUTPUTS,
    lookahead: 32,
    started: utc(),
    sampler: 'greedy, first maximum, fixed length including EOS',
    seed: 42,
    configs: { [label]: cfg },
    warmups,
    repetitions: trials,
    attempts: [],
    blockers: [],
    schedule: rounds,
    scope: a.diagnostic ? 'diagnostic' : 'primary',
  };
  try {
    const { exe, env, record } = runtime(root, a.engine, cfg, rounds.length);
    d.build = record;
    const stat = fs.statSync(model, { bigint: true });
    d.model_sha256 = digest(model);
    check([bench.OWNER, bench.REFERENCE].includes(d.model_sha256), 'Unexpected model identity');
    const { prompts, hashes } = inputs(a.suite, exe, env, model, names, root);
    d.inputs = hashes;
    d.hardware = bench.hardware();
    const plan = plan_split(model, join(root, 'cuda23', 'fyodor-plan' + EXE), { ubatch: a.ubatch });
    const policy = (d.placement = {
      ...plan.plans[a.split],
      tied_output_copy_bytes: plan.tied_output_copy_bytes,
    });
    d.limits = plan.limits;
    save(join(out, 'budget.json'), plan);
    check(policy.fit, 'Selected split exceeds free RAM or VRAM including reserves');
    if (a.resume) {
      rounds = resume(a.resume, out, d, cfg, policy, rounds);
      env.FYODOR_ROUNDS = String(rounds.length);
    }
    save(join(out, 'manifest.json'), d);
    const after = fs.statSync(model, { bigint: true });
    check(stat.size === after.size && stat.mtimeNs === after.mtimeNs, 'Model changed during preflight');
    await execute(exe, env, model, prompts, rounds, out, d, cfg, policy);
    if (d.selected_gate === 'FAIL') process.exitCode = 1;
  } catch (e) {
    d.blockers.push(e.message);
    console.error(e.message + '. See ' + out + ' for the attempt record and driver logs.');
    process.exitCode = 2;
  } finally {
    d.finished = utc();
    report(out, d);
  }
});
