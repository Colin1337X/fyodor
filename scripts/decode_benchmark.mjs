// Run or report the pinned, normal-speed Gemma decode comparison (Node.js 22+).
import fs from 'node:fs';
import os from 'node:os';
import { delimiter, dirname, extname, join, relative, resolve, win32 } from 'node:path';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { performance } from 'node:perf_hooks';
import { setTimeout as delay } from 'node:timers/promises';
import { ROOT, check, cli, digest, equal, exec, json, options, read, stringify, utc } from './bench_common.mjs';
import { CONTEXTS, MODES, OUTPUT_TOKENS, caseOrder, inspectAttempt, inspectPair, promptIds } from './decode_validators.mjs';

const BENCH = join(ROOT, 'backend/benchmarks');
const REFERENCE = join(BENCH, 'aligned-prefix-runtime-20261114');
const NATIVE_SOURCE = join(BENCH, 'mtp-joint-base-v2-20261114/generation.c');
const REFERENCE_REVISION = '5266f24da75dc449bd56cbed7addb9c8e4a6a73e';
const TARGET_MODEL = win32.normalize('E:/models/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf');
const DRAFT_MODEL = win32.join(win32.dirname(TARGET_MODEL), 'mtp-gemma-4-12B-it.gguf');
const TARGET_PERCENT = 125;
const contexts = Object.keys(CONTEXTS);
const positive = n => Number.isFinite(n) && n > 0;
const sha = value => typeof value === 'string' && /^[a-f0-9]{64}$/.test(value);
const writeJson = (path, value) => fs.writeFileSync(path, stringify(value), {flag: 'wx'});

export function attemptOrder(paired) {
  const groups = paired ? [['fyodor', 'llama'], ['llama', 'fyodor']] : [['fyodor']];
  return contexts.flatMap(context =>
    groups.flatMap((engines, block) => engines.map(engine => [context, block, engine])));
}
const attemptName = (context, block, engine) => [context, block + 1, engine].join('-');
function commandsFor(paired, paths) {
  return Object.fromEntries(attemptOrder(paired).map(([context, block, engine]) => [
    attemptName(context, block, engine),
    [paths[engine], ...(engine === 'llama' ? [TARGET_MODEL] : []), context],
  ]));
}

function summary(decode_ms) {
  check(decode_ms.length && decode_ms.every(positive), 'Missing or invalid decode durations');
  const rates = decode_ms.map(ms => OUTPUT_TOKENS * 1000 / ms);
  check(rates.every(positive), 'Invalid decode throughput');
  const repetitions = rates.length;
  // Center on an observation so nearly equal rates keep their low-order bits.
  const tokens_per_second = rates[0] + rates.reduce((sum, rate) => sum + (rate - rates[0]), 0) / repetitions;
  const variance = rates.reduce((sum, rate) => sum + (rate - tokens_per_second) ** 2, 0);
  const stdev = repetitions > 1 ? Math.sqrt(variance / (repetitions - 1)) : null;
  return {repetitions, tokens_per_second, stdev, decode_ms};
}

export function historical(path) {
  const source = json(path);
  check(source.instrumented === false && source.accepted_benchmark === false,
    'Unexpected historical benchmark evidence type');
  check(source.status === 'completed', 'Historical run did not complete');
  check(sha(source.binary_sha256) && 'binary' in source && 'environment' in source, 'Missing archived binary identity');
  check(equal(source.runs.map(row => row.context), contexts), 'Incomplete historical contexts');
  const result = {kind: 'historical normal-speed archive', accepted_benchmark: false,
    comparison: 'unavailable', contexts: {}, source_sha256: digest(path),
    reasons: ['No fresh matching llama.cpp reference or continuous per-process GPU audit.'],
    recorded_binary: source.binary, recorded_binary_sha256: source.binary_sha256, recorded_settings: source.environment};
  for (const {context, status, exit_code, cases, decode_measurements} of source.runs) {
    check(status === 'completed' && exit_code === 0, context + ' historical process failed');
    for (const [rows, prompt, generated] of [
      [cases, 'prompt', 'generated'], [decode_measurements, 'prompt_tokens', 'generated_tokens'],
    ]) {
      check(equal(rows.map(row => [row.round, row.mode]), caseOrder()), context + ' historical case inventory differs');
      check(rows.every(row => row[prompt] === CONTEXTS[context] && row[generated] === OUTPUT_TOKENS),
        context + ' historical workload differs');
    }
    check(cases.every(row => row.parity === true), context + ' output parity failed');
    const fyodor = {};
    for (const mode of MODES) {
      fyodor[mode] = summary(decode_measurements.filter(row => row.mode === mode).map(row => row.decode_ms));
    }
    result.contexts[context] = {fyodor};
  }
  return result;
}

export function inventory(folder) {
  const reports = new Set(['seal.json', 'RESULTS.md', 'results.json']);
  const entries = fs.readdirSync(folder, {recursive: true}).sort();
  return Object.fromEntries(entries.filter(name => !reports.has(name) && fs.statSync(join(folder, name)).isFile())
    .map(name => [name.replaceAll('\\', '/'), digest(join(folder, name))]));
}

export function workload() {
  return {prompt_family: 'Gemma chat Moon prompt, long adds 4090 repetitions of Hello. ',
    prompt_tokens: CONTEXTS, output_tokens: OUTPUT_TOKENS, sampling: 'greedy',
    metric: 'mean per-round output tokens/s; model load and prefill excluded',
    timing: 'decode loop including first token selected from prefill logits',
    warmup_round: 0, timed_rounds: [1, 2], fyodor_modes: MODES, fyodor_kv: 'F32',
    reference: {threads: 6, batch: 512, ubatch: 512, kv: 'F32', flash_attention: false, gpu: 'CUDA0', gpu_layers: 99}};
}

export function normalizeSettings(source) {
  const values = Object.hasOwn(source, 'environment') ? source.environment : source;
  check(values && typeof values === 'object' && !Array.isArray(values) &&
    Object.entries(values).every(([key, value]) =>
      /^NYA_[A-Z0-9_]+$/.test(key) && typeof value === 'string' && !value.includes('\0')),
    'Expected explicit NYA_ string settings');
  const settings = Object.fromEntries(Object.entries(values).filter(([key]) => !/PROFILE|TRACE|DEBUG|SANIT|SYNC/.test(key)));
  return {...settings, NYA_COMPUTE: 'cuda', NYA_CPU_THREADS: '6', NYA_CUDA_BATCH: '512', NYA_KV_TYPE: 'f32',
    NYA_CUDA_PROFILE: '0', NYA_GENERATION_PROFILE: '1', NYA_MTP_TRACE: '1', NYA_BENCH_MODE_SET: 'joint-base'};
}

function validateManifest(manifest) {
  const {schema, kind, paired, settings, models, executables} = manifest;
  check(schema === 1 && kind === 'normal-speed-generation', 'Unsupported run manifest');
  check(equal(manifest.workload, workload()) && typeof paired === 'boolean', 'Run workload differs from this report contract');
  check(equal(settings, normalizeSettings(settings)), 'Invalid normal timing settings');
  check(equal(Object.keys(models).map(name => win32.basename(name)).sort(),
    [win32.basename(TARGET_MODEL), win32.basename(DRAFT_MODEL)].sort()) &&
    Object.values(models).every(model => sha(model.sha256) && Number.isSafeInteger(model.size) && model.size > 0),
    'Missing model identity');
  check(equal(Object.keys(executables).sort(), paired ? ['fyodor', 'llama'] : ['fyodor']), 'Missing executable identity');
  const paths = {};
  for (const [name, engine] of Object.entries(executables)) {
    check(sha(engine.sha256) && manifest.input_sha256[engine.path] === engine.sha256, 'Invalid executable hash');
    paths[name] = engine.path;
  }
  check(equal(manifest.commands, commandsFor(paired, paths)), 'Incomplete or unexpected benchmark commands');
  check(typeof manifest.started_utc === 'string', 'Missing run start');
}

const emptyReport = () => ({kind: 'fresh normal-speed generation', accepted_benchmark: false,
  comparison: 'unavailable', contexts: {}, reasons: [], target_met: false});

function warmedRates(blocks) {
  const cell = {fyodor: {}};
  const warmed = engine => blocks.flatMap(block => block[engine]?.rows.filter(row => row.round > 0) ?? []);
  for (const mode of MODES) {
    const times = warmed('fyodor').filter(row => row.mode === mode).map(row => row.interval.milliseconds);
    if (times.length) cell.fyodor[mode] = summary(times);
  }
  const times = warmed('llama').map(row => row.decode_ms);
  if (times.length) cell.llama = summary(times);
  return cell;
}

export function saved(folder) {
  const result = emptyReport();
  const seal = json(join(folder, 'seal.json'));
  check(equal(inventory(folder), seal.sha256), 'Run evidence changed or is incomplete');
  const manifest = json(join(folder, 'manifest.json'));
  validateManifest(manifest);
  result.manifest_sha256 = seal.sha256['manifest.json'];
  result.started_utc = manifest.started_utc;
  result.reference_revision = manifest.reference_revision ?? null;
  check(Array.isArray(seal.errors), 'Missing run error record');
  result.reasons.push(...seal.errors);
  if (!manifest.paired) result.reasons.push('Native-only run has no fresh llama.cpp denominator.');
  const measured = Object.fromEntries(contexts.map(context => [context, [{}, {}]]));
  let previousEnd = 0;
  for (const [context, block, engine] of attemptOrder(manifest.paired)) {
    try {
      const ids = manifest.paired ? promptIds(folder, context) : null;
      const name = attemptName(context, block, engine), attempt = join(folder, name);
      const run = json(join(attempt, 'process.json'));
      check(equal(run.command, manifest.commands[name]) && run.context === context, 'Transcribed command or context differs');
      const row = inspectAttempt(attempt, context, engine, ids, run);
      check(row.bounds[0] >= previousEnd, 'Engine order changed or process lifetimes overlap');
      previousEnd = row.bounds[1];
      measured[context][block][engine] = row;
      for (const reason of row.reasons) result.reasons.push(name + ': ' + reason);
    } catch (error) {
      result.reasons.push(context + ', block ' + (block + 1) + ', ' + engine + ': ' + error.message);
    }
  }
  for (const context of contexts) result.contexts[context] = warmedRates(measured[context]);
  if (!manifest.paired || result.reasons.length) return result;
  try {
    check(manifest.reference_revision === REFERENCE_REVISION, 'Unexpected reference revision');
    for (const context of contexts) {
      const outputs = measured[context].map(({fyodor, llama}) => inspectPair(fyodor, llama, context));
      check(outputs[0] === outputs[1], context + ' output differs across engine orders');
      result.contexts[context].output_sha256 = outputs[0];
    }
    const cells = Object.values(result.contexts);
    for (const cell of cells) {
      for (const rate of Object.values(cell.fyodor)) {
        rate.percent_of_llama = 100 * rate.tokens_per_second / cell.llama.tokens_per_second;
      }
    }
    result.comparison = 'fresh comparable generation';
    result.target_met = MODES.some(mode => cells.every(cell => cell.fyodor[mode].percent_of_llama >= TARGET_PERCENT));
  } catch (error) {
    result.reasons.push(error.message);
  }
  return result;
}

function checkProof(proof, path) {
  const key = Object.keys(proof.sha256).find(name => resolve(ROOT, name).toLowerCase() === resolve(path).toLowerCase());
  check(key && digest(path) === proof.sha256[key], 'Artifact absent from supplied proof or hash changed: ' + path);
}

function copyPromptProof(folder) {
  const source = join(REFERENCE, 'prompt-token-parity');
  const proofPath = join(source, 'result.json'), proof = json(proofPath);
  check(resolve(proof.model) === TARGET_MODEL && proof.cpu_only === true, 'Prompt proof model or method differs');
  fs.copyFileSync(proofPath, join(folder, 'prompt-proof.json'));
  const start = '<|turn>user\n';
  const end = 'Write a numbered list of twenty concise facts about the Moon.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>';
  for (const path of [NATIVE_SOURCE, join(REFERENCE, 'llama_generation.c')]) {
    const code = read(path);
    check([start, 'Hello. ', end].every(fragment => code.includes(JSON.stringify(fragment))) && code.includes('i<4090'),
      'Prompt constructor differs: ' + path);
  }
  for (const context of contexts) {
    const path = join(source, context + '.txt');
    checkProof(proof, path);
    const expected = start + (context === 'long' ? 'Hello. '.repeat(4090) : '') + end;
    check(fs.readFileSync(path).equals(Buffer.from(expected)), context + ' prompt bytes differ');
    for (const engine of ['fyodor', 'llama']) {
      const name = context + '-' + engine;
      const tokens = join(source, name + '.stdout');
      checkProof(proof, tokens);
      fs.copyFileSync(tokens, join(folder, name + '.ids'));
    }
    promptIds(folder, context);
  }
}

// Keep the same handle open for both identity checks and the streaming digest.
// Preserve nanoseconds as an exact integer in the JSON manifest.
function modelIdentity(path, expected) {
  const fd = fs.openSync(path, 'r');
  try {
    const signature = ({size, mtimeNs, ino, dev}) => [size, mtimeNs, ino, dev];
    const before = signature(fs.fstatSync(fd, {bigint: true}));
    const hash = createHash('sha256'), buffer = Buffer.allocUnsafe(8 << 20);
    for (;;) {
      const count = fs.readSync(fd, buffer, 0, buffer.length, null);
      if (!count) break;
      hash.update(buffer.subarray(0, count));
    }
    const after = signature(fs.fstatSync(fd, {bigint: true}));
    check(equal(before, after) && equal(after, signature(fs.statSync(path, {bigint: true}))),
      'Model changed during hashing: ' + path);
    const sha256 = hash.digest('hex');
    check(sha256 === expected, 'Model identity mismatch: ' + path);
    return {sha256, size: Number(after[0]), mtime_ns: after[1]};
  } finally {
    fs.closeSync(fd);
  }
}

function referenceBuild(folder, inputs) {
  const buildPath = join(REFERENCE, 'llama-generation-build.json'), build = json(buildPath);
  check(build.upstream_revision === REFERENCE_REVISION, 'Unexpected reference revision');
  const reference = join(ROOT, 'build-cuda/aligned-generation-20261114/llama-generation-c17.exe');
  const libraries = join(ROOT, '.tools/llama-b10809-cuda');
  const dlls = dir => fs.readdirSync(dir).filter(file => /\.dll$/i.test(file)).map(file => join(dir, file));
  for (const path of [reference, join(REFERENCE, 'llama_generation.c'), ...dlls(libraries)]) {
    if (!/\.dll$/i.test(path) || Object.hasOwn(build.sha256, relative(ROOT, path))) checkProof(build, path);
    inputs.add(path);
  }
  for (const file of ['llama.dll', 'ggml.dll', 'ggml-base.dll', 'ggml-cuda.dll', 'cublas64_13.dll', 'cublasLt64_13.dll']) {
    checkProof(build, join(libraries, file));
  }
  check(!dlls(dirname(reference)).length, 'Unexpected DLL beside reference executable');
  check(!dlls(ROOT).length, 'Unexpected DLL in benchmark working directory');
  fs.copyFileSync(buildPath, join(folder, 'llama-build-proof.json'));
  copyPromptProof(folder);
  inputs.add(buildPath);
  return {reference, libraries};
}

function prepare(args, folder) {
  const paired = !args.native_only, settings = normalizeSettings(json(args.settings));
  const binary = resolve(args.fyodor);
  check(extname(binary).toLowerCase() === '.exe', 'Expected a normal native benchmark executable');
  const proof = json(args.fyodor_build);
  check(proof.build_passed === true, 'Native build proof did not pass');
  for (const path of [binary, NATIVE_SOURCE]) checkProof(proof, path);
  const includes = (command, path) => command.some(arg => win32.normalize(arg).toLowerCase() === path.toLowerCase());
  const commands = proof.commands.filter(command => includes(command, binary));
  check(commands.length === 1 && includes(commands[0], NATIVE_SOURCE), 'Native executable lacks matching build command');
  check(!commands[0].some(arg => /sanitize|instrument-functions|memcheck/i.test(arg)),
    'Native build command indicates diagnostic instrumentation');
  const banner = fs.readFileSync(binary);
  check(banner.includes('Generation interval:') && !banner.includes('SANITIZER_MODULE'),
    'Binary lacks native timing endpoints or contains a sanitizer marker');
  fs.copyFileSync(args.fyodor_build, join(folder, 'fyodor-build-proof.json'));
  const provenance = join(BENCH, 'mtp-resident-target-20261113/model-results.json'), recorded = json(provenance);
  check(resolve(recorded.target) === TARGET_MODEL, 'Unexpected model identities');
  const models = {
    [TARGET_MODEL]: modelIdentity(TARGET_MODEL, recorded.target_sha256),
    [DRAFT_MODEL]: modelIdentity(DRAFT_MODEL, recorded.hashes[DRAFT_MODEL]),
  };
  const inputs = new Set([binary, NATIVE_SOURCE, provenance, resolve(args.fyodor_build), resolve(args.settings)]);
  for (const name of ['decode_benchmark.mjs', 'decode_validators.mjs', 'decode_monitor.mjs',
    'decode_monitor_win32.c', 'bench_common.mjs', 'training_metrics.mjs']) inputs.add(join(import.meta.dirname, name));
  for (const key of ['NYA_CUDA_BLAS_LIBRARY', 'NYA_CUDA_NVRTC']) {
    if (key in settings) inputs.add(resolve(settings[key]));
  }
  const exclude = /^(NYA_|LLAMA_|GGML_|CUDA_|NV_|NVIDIA_|COMPUTE_SANITIZER|NSIGHT_|CUPTI_|PATH$)/i;
  const common = Object.fromEntries(Object.entries(process.env).filter(([key]) => !exclude.test(key)));
  common.PATH = process.env.PATH;
  const env = {fyodor: {...common, ...settings}}, paths = {fyodor: binary};
  if (paired) {
    const {reference, libraries} = referenceBuild(folder, inputs);
    paths.llama = reference;
    env.llama = {...common, PATH: libraries + delimiter + common.PATH};
  }
  const git = (...args) => exec('git', args, {cwd: ROOT}).trimEnd();
  const status = git('status', '--porcelain=v1', '-uno');
  const manifest = {
    schema: 1, kind: 'normal-speed-generation', paired, started_utc: utc(),
    workload: workload(), working_directory: ROOT, commands: commandsFor(paired, paths),
    reference_revision: paired ? REFERENCE_REVISION : null,
    runner_checkout: {revision: git('rev-parse', 'HEAD'), tracked_status: status ? status.split(/\r?\n/) : []},
    platform: os.version(), processor: os.cpus()[0].model, settings,
    normal_timing: 'Direct child launch; generation timing endpoints enabled; kernel profiling disabled',
    child_paths: Object.fromEntries(Object.entries(env).map(([key, value]) => [key, value.PATH])),
    models,
    executables: Object.fromEntries(Object.entries(paths).map(([key, path]) => [key, {path, sha256: digest(path)}])),
    input_sha256: Object.fromEntries([...inputs].sort().map(path => [path, digest(path)])),
  };
  return {manifest, env};
}

// On Windows libuv's monotonic clock uses QueryPerformanceCounter, the same
// clock as both benchmark executables and the PDH collector.
const qpc = () => Number(process.hrtime.bigint()) / 1e9;
async function observeChild(folder, row, env, timeout, gate, observer, signal) {
  const [binary, ...args] = row.command;
  const stdout = fs.openSync(join(folder, 'stdout.log'), 'wx');
  let stderr, child;
  try {
    stderr = fs.openSync(join(folder, 'stderr.log'), 'wx');
    signal.throwIfAborted();
    row.spawn_before_seconds = qpc();
    child = spawn(binary, args, {cwd: ROOT, env, windowsHide: true, stdio: ['ignore', stdout, stderr]});
    row.spawn_after_seconds = qpc();
    row.process_id = child.pid;
  } finally {
    fs.closeSync(stdout);
    if (stderr !== undefined) fs.closeSync(stderr);
  }
  let error;
  const done = new Promise(resolve => {
    child.once('exit', resolve);
    child.once('error', cause => { error = cause; resolve(); });
  });
  if (!child.pid) {
    await done;
    throw error ?? new Error('Child failed to spawn');
  }
  const running = () => child.exitCode === null && child.signalCode === null;
  try {
    gate.setActivePid(child.pid);
    const deadline = performance.now() + timeout * 1000;
    row.samples = [];
    while (running()) {
      signal.throwIfAborted();
      if (observer) await observer.checkAlive();
      const sample = await gate.snapshot();
      row.samples.push(sample);
      const competitors = gate.competitors(sample);
      if (competitors.length) {
        row.competing_processes.push(...competitors);
        throw new Error('Competing GPU activity observed');
      }
      const remaining = deadline - performance.now();
      check(remaining > 0, 'Benchmark child exceeded its timeout');
      await Promise.race([done, delay(Math.min(1000, remaining), null, {ref: false, signal})]);
      if (error) throw error;
    }
  } finally {
    if (running()) {
      row.terminated_by_observer = true;
      child.kill('SIGKILL');
      await Promise.race([done, delay(15000, null, {ref: false})]);
    }
    row.exit_observed_seconds = qpc();
    row.exit_code = child.exitCode;
    gate.setActivePid(null);
  }
  check(child.exitCode === 0, 'Benchmark child exited with ' + (child.exitCode ?? child.signalCode));
}

export async function collectAttempt(folder, context, command, env, gate, capture, timeout, signal) {
  fs.mkdirSync(folder);
  const row = {context, command, observer_clock: 'qpc', monitoring: Boolean(capture), competing_processes: [], started_utc: utc()};
  try {
    await gate.configure(folder);
    row.preflight = await gate.idle();
    signal.throwIfAborted();
    const observer = capture ? await capture(folder) : null;
    let workloadError;
    try {
      await observeChild(folder, row, env, timeout, gate, observer, signal);
    } catch (error) {
      workloadError = error;
      throw error;
    } finally {
      if (observer) await observer.stop(workloadError);
    }
    row.postflight = await gate.idle();
    signal.throwIfAborted();
    row.idle_gate_passed = true;
  } catch (error) {
    row.observer_error = error.message;
    throw error;
  } finally {
    row.finished_utc = utc();
    writeJson(join(folder, 'process.json'), row);
  }
}

export function render(result) {
  const lines = ['# Normal-speed Gemma decode benchmark', '',
    'Evidence: ' + result.kind + '. Comparison: ' + result.comparison + '.', '',
    '| Context | Prompt tokens | Engine / mode | Outputs | Repetitions | Mean tok/s | SD | % of llama.cpp |',
    '|---|---:|---|---:|---:|---:|---:|---:|'];
  for (const [context, cell] of Object.entries(result.contexts)) {
    const modes = {...cell.fyodor};
    if (cell.llama) modes['llama.cpp'] = cell.llama;
    for (const [mode, rate] of Object.entries(modes)) {
      const sd = rate.stdev?.toFixed(3) ?? '—';
      const percent = 'percent_of_llama' in rate ? rate.percent_of_llama.toFixed(2) + '%' : '—';
      lines.push('| ' + [context, CONTEXTS[context], mode, OUTPUT_TOKENS, rate.repetitions,
        rate.tokens_per_second.toFixed(3), sd, percent].join(' | ') + ' |');
    }
  }
  lines.push('', 'Each rate measures the decode loop, including the first token selected from prefill logits.',
    'Fresh results use warmed rounds and a pinned llama.cpp b10809 CUDA build with F32 KV and flash attention off.',
    'This report covers the 32-output generation workload. Fixed-forward scorecard entries use a separate workload.');
  if (result.comparison === 'fresh comparable generation') {
    lines.push('', '125% on both contexts for one mode: ' + (result.target_met ? 'met' : 'unmet') + '.',
      'CPU and thermal equivalence remain subject to review of retained telemetry.');
  }
  if (result.reasons.length) lines.push('', ...result.reasons.map(reason => '- ' + reason));
  return lines.join('\n') + '\n';
}

function saveReport(folder, result) {
  writeJson(join(folder, 'results.json'), result);
  fs.writeFileSync(join(folder, 'RESULTS.md'), render(result), {flag: 'wx'});
}

async function run(args) {
  check(process.platform === 'win32', 'Normal benchmark capture requires Windows QPC and PDH');
  check(positive(args.timeout), 'The process timeout must be positive');
  const base = resolve(args.output);
  fs.mkdirSync(base, {recursive: true});
  const stamp = new Date().toISOString().replace(/[-:]/g, '').replace('.', '-').replace('Z', '000Z');
  const folder = join(base, 'decode-' + stamp);
  fs.mkdirSync(folder);
  console.log(folder);
  const errors = [], controller = new AbortController();
  const cancel = () => controller.abort(new Error('Benchmark interrupted'));
  process.on('SIGINT', cancel);
  process.on('SIGTERM', cancel);
  try {
    const {manifest, env} = prepare(args, folder);
    writeJson(join(folder, 'manifest.json'), manifest);
    const {gate, capture} = await import('./decode_monitor.mjs');
    for (const [context, block, engine] of attemptOrder(manifest.paired)) {
      controller.signal.throwIfAborted();
      const name = attemptName(context, block, engine);
      console.log(name);
      await collectAttempt(join(folder, name), context, manifest.commands[name], env[engine],
        gate, manifest.paired ? capture : null, args.timeout, controller.signal);
    }
    for (const [path, sha256] of Object.entries(manifest.input_sha256)) {
      check(digest(path) === sha256, 'Input changed during benchmark: ' + path);
    }
    for (const [path, identity] of Object.entries(manifest.models)) {
      const stat = fs.statSync(path, {bigint: true});
      check(stat.size === BigInt(identity.size) && stat.mtimeNs === identity.mtime_ns,
        'Model changed during benchmark: ' + path);
    }
  } catch (error) {
    errors.push(error.message);
  } finally {
    process.off('SIGINT', cancel);
    process.off('SIGTERM', cancel);
    writeJson(join(folder, 'seal.json'), {finished_utc: utc(), errors, sha256: inventory(folder)});
  }
  const result = fs.existsSync(join(folder, 'manifest.json')) ? saved(folder) : {...emptyReport(), reasons: errors};
  saveReport(folder, result);
  check(!errors.length, errors.join('; '));
  if (args.native_only) return contexts.every(context => equal(Object.keys(result.contexts[context].fyodor), MODES));
  return result.comparison === 'fresh comparable generation';
}

cli(import.meta, async ([action, ...argv]) => {
  try {
    if (action === '--help' || action === '-h') {
      console.log('Usage: node scripts/decode_benchmark.mjs {run,report} [options]\n' +
        '  run      Run normal decode and save a new evidence folder\n' +
        '  report   Recompute a report from a sealed run or archived results.json');
    } else if (action === 'run') {
      const args = options(argv, ['fyodor', 'fyodor_build', 'settings'],
        {native_only: false, output: join(ROOT, 'saved-results'), timeout: '1800'},
        'run [options]\n  --timeout is in seconds per process');
      check(!args._.length, 'Unexpected positional arguments');
      args.timeout = Number(args.timeout);
      if (!await run(args)) process.exitCode = 1;
    } else {
      check(action === 'report', 'Expected run or report');
      const args = options(argv, [], {output: null}, 'report EVIDENCE [--output NEW_DIRECTORY]');
      check(args._.length === 1, 'Expected a single evidence path');
      const [path] = args._;
      const result = fs.statSync(path).isDirectory() ? saved(path) : historical(path);
      if (args.output) {
        fs.mkdirSync(dirname(resolve(args.output)), {recursive: true});
        fs.mkdirSync(args.output);
        saveReport(args.output, result);
      } else {
        process.stdout.write(render(result));
      }
    }
  } catch (error) {
    throw new Error('Decode benchmark rejected: ' + error.message, {cause: error});
  }
});
