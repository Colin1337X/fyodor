// Run fyodor-bench and the official llama-bench serially on one local GGUF.
import { execFile, spawn } from 'node:child_process';
import { once } from 'node:events';
import { closeSync, mkdirSync, openSync } from 'node:fs';
import { arch, release, type } from 'node:os';
import { dirname, join } from 'node:path';
import { createInterface } from 'node:readline';
import { promisify } from 'node:util';
import { check, cli, digest, json, options, save, utc } from '../../scripts/bench_common.mjs';
import { sampler } from '../../scripts/monitor_split.mjs';

const query = promisify(execFile);
const deviceKey = 'whole_device_index_util_percent_used_mib_free_mib_pstate_sm_mhz_mem_mhz_watts_celsius';

// Telemetry is best effort. Device-wide values also include unrelated applications.
async function sampleResources(engine, helper) {
  const start = performance.now(), samples = [];
  let pending;
  function record(memory = null) {
    const row = { seconds_since_launch: (performance.now() - start) / 1000, process_ram_bytes: memory };
    samples.push(row);
    if (pending) return;
    pending = query('nvidia-smi', [
      '--query-gpu=index,utilization.gpu,memory.used,memory.free,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu',
      '--format=csv,noheader,nounits',
    ], { windowsHide: true, timeout: 2000 }).then(({ stdout }) => {
      row[deviceKey] = stdout.trim().split(/\r?\n/).filter(Boolean);
    }).catch(() => {}).finally(() => { pending = undefined; });
  }

  if (helper) {
    const monitor = spawn(helper, [String(engine.pid), '1'], {
      windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'],
    });
    monitor.on('error', () => {}); // Fall back to device-only samples if unavailable.
    for await (const line of createInterface({ input: monitor.stdout, crlfDelay: Infinity })) {
      const m = JSON.parse(line);
      if (m.event === 'sample') record(m.working_set_bytes == null ? null : {
        peak_working_set: m.peak_working_set_bytes,
        working_set: m.working_set_bytes,
        private_bytes: m.private_commit_bytes,
      });
    }
  }
  if (!samples.length) record();
  if (engine.exitCode === null && engine.signalCode === null) {
    const timer = setInterval(record, 1000);
    try { await once(engine, 'exit'); } finally { clearInterval(timer); }
  }
  await pending;
  return samples;
}

// Direct descriptors preserve the original bytes on failures and avoid a pipe
// buffer limit. Validate stdout only after saving the logs and resource trace.
async function runEngine(output, name, [exe, ...args], env, helper) {
  const base = join(output, name);
  const files = [];
  let child;
  try {
    files.push(openSync(base + '.json', 'wx'));
    files.push(openSync(base + '.log', 'wx'));
    child = spawn(exe, args, { env, windowsHide: true, stdio: ['ignore', ...files] });
  } finally {
    for (const fd of files) closeSync(fd);
  }
  const [[code, signal], resources] = await Promise.all([
    once(child, 'close'),
    child.pid ? sampleResources(child, helper) : [],
  ]);
  save(base + '-resources.json', resources);
  check(code === 0, name + ' failed (' + (signal ?? code) + '). Inspect ' + base + '.log');
  try { return json(base + '.json'); } catch {
    throw new Error('Invalid JSON from ' + name + '. Inspect ' + base + '.json');
  }
}

const positive = value => Number.isFinite(value) && value > 0;

// llama-bench reports one row per workload, while Fyodor reports one object.
// Both must match the requested run before their token rates can be compared.
export function validateReport(name, report, settings) {
  const { backend, prompt, generate, context, repetitions, warmup, threads, batch } = settings;
  const tests = [['pp', prompt], ['tg', generate]].filter(([, count]) => count > 0);
  if (name === 'fyodor') {
    check(report?.schema_version === 1 && report.backend === backend && report.kv_type === 'f32',
      'Fyodor requires a matching backend and f32 KV report');
    check(report.warmup === warmup && report.repetitions === repetitions &&
      Array.isArray(report.results) && report.results.length === tests.length,
      'Fyodor workload or repetition mismatch');
    for (const [kind, count] of tests) {
      const row = report.results.find(r => r?.test === kind + count);
      check(row?.tokens === count && row.prefix_tokens === (kind === 'tg' ? context : 0) &&
        positive(row.tokens_per_second) && positive(row.elapsed_seconds),
        'Invalid Fyodor measurement for ' + kind + count);
    }
    return;
  }
  check(name === 'llama' && Array.isArray(report) && report.length === tests.length,
    'Expected a llama-bench result for each workload');
  for (const [kind, count] of tests) {
    const row = report.find(r => r?.n_prompt === (kind === 'pp' ? count : 0) &&
      r.n_gen === (kind === 'tg' ? count : 0));
    check(row && typeof row.backends === 'string' &&
      row.backends.toLowerCase().split(',').map(s => s.trim()).includes(backend) &&
      row.n_gpu_layers === (backend === 'cpu' ? 0 : 99) &&
      row.type_k === 'f16' && row.type_v === 'f16', 'llama-bench backend or KV mismatch');
    check(row.n_depth === context && row.n_batch === batch && row.n_ubatch === batch &&
      row.n_threads === threads && positive(row.avg_ts) && Array.isArray(row.samples_ts) &&
      row.samples_ts.length === repetitions && row.samples_ts.every(positive),
      'Invalid llama-bench measurement for ' + kind + count);
  }
}

export function workload(argv) {
  const a = options(argv, ['fyodor', 'llama', 'model', 'output'], {
    backend: 'cpu', threads: 6, prompt: 512, generate: 128, repetitions: 3,
    warmup: 1, context: 0, batch: 512,
  }, 'Run both engines serially. --warmup sets Fyodor repetitions only.');
  check(!a._.length, 'Unexpected positional arguments');
  check(['cpu', 'cuda', 'vulkan'].includes(a.backend), 'Expected --backend cpu, cuda or vulkan');
  check(a.threads > 0 && a.batch > 0 && a.repetitions > 0 && a.repetitions <= 1000 &&
    a.warmup >= 0 && a.warmup <= 1000 && Math.min(a.context, a.prompt, a.generate) >= 0 &&
    a.prompt + a.generate > 0, 'Invalid workload size');
  // Windows folds environment names case-insensitively when spawning children.
  const env = Object.fromEntries(Object.entries(process.env).filter(([k]) => k.toUpperCase() !== 'NYA_KV_TYPE'));
  Object.assign(env, { NYA_KV_TYPE: 'f32', NYA_CPU_THREADS: String(a.threads),
    NYA_CUDA_BATCH: String(a.batch), NYA_CPU_BATCH: String(a.batch) });
  const common = ['-p', a.prompt, '-n', a.generate, '-r', a.repetitions];
  const commands = {
    fyodor: [a.fyodor, '-m', a.model, '-b', a.backend, ...common,
      '--context', a.context, '--warmup', a.warmup, '--json'].map(String),
    llama: [a.llama, '-m', a.model, ...common, '-d', a.context, '-t', a.threads,
      '-b', a.batch, '-ub', a.batch, '-ngl', a.backend === 'cpu' ? 0 : 99,
      '-ctk', 'f16', '-ctv', 'f16', '-fa', 'off', '-o', 'json'].map(String),
  };
  const { output, model, fyodor, llama, _, ...settings } = a;
  return { output, model, env, commands, settings };
}

export async function compare({ output, model, env, commands, settings }) {
  check(env.NYA_KV_TYPE === 'f32', 'Fyodor comparison requires NYA_KV_TYPE=f32');
  mkdirSync(dirname(output), { recursive: true });
  mkdirSync(output); // Never overwrite prior evidence.
  const model_sha256 = digest(model);
  save(join(output, 'metadata.json'), {
    timestamp: utc(), platform: [type(), release(), arch()].join('-'),
    model_sha256, commands,
    environment: Object.fromEntries(Object.entries(env).filter(([k]) =>
      k === 'NYA_KV_TYPE' || /^NYA_(CPU|CUDA|INFERENCE)_/.test(k))),
    caveats: [
      'Fyodor KV is F32. llama-bench b10809 rejects F32 KV, so it uses F16.',
      'Both use synthetic token IDs, but their deterministic token sequences differ.',
      'llama warmup policy differs. Use enough repetitions and report variance.',
      'llama-bench reports available backends and requested GPU layers. These do not prove full offload.',
    ],
  });
  let helper;
  if (process.platform === 'win32') {
    try { helper = sampler(); } catch { console.warn('Windows process RAM sampler unavailable.'); }
  }
  for (const name of ['fyodor', 'llama']) {
    const report = await runEngine(output, name, commands[name], env, helper);
    validateReport(name, report, settings);
  }
}

cli(import.meta, async argv => {
  const job = workload(argv);
  await compare(job);
  console.log(job.output);
});
