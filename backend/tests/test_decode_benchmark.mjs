// Offline regressions for the normal-speed decode evidence contract.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import {
  attemptOrder, collectAttempt, historical, inventory, normalizeSettings, saved, workload,
} from '../../scripts/decode_benchmark.mjs';
import { CONTEXTS, MODES, caseOrder, inspectAttempt } from '../../scripts/decode_validators.mjs';

function temporary(t) {
  const folder = fs.mkdtempSync(join(tmpdir(), 'fyodor-decode-'));
  t.after(() => fs.rmSync(folder, {recursive: true, force: true}));
  return folder;
}
const write = (path, data) => fs.writeFileSync(path, typeof data === 'string' ? data : JSON.stringify(data));

function archivedResult() {
  const runs = Object.entries(CONTEXTS).map(([context, count]) => {
    const cases = caseOrder().map(([round, mode]) => ({round, mode, prompt: count, generated: 32, parity: true}));
    const decode_measurements = cases.map(({round, mode}) =>
      ({round, mode, prompt_tokens: count, generated_tokens: 32, decode_ms: 1000}));
    return {context, status: 'completed', exit_code: 0, cases, decode_measurements,
      summaries: [{mean_tokens_per_second: 999999}]};
  });
  return {instrumented: false, accepted_benchmark: false, status: 'completed',
    binary: 'normal.exe', binary_sha256: 'a'.repeat(64), environment: {}, runs};
}

test('archive derives rates and has no denominator', t => {
  const path = join(temporary(t), 'archive.json');
  write(path, {...archivedResult(), llama_tokens_per_second: 1});
  const result = historical(path);
  assert.equal(result.comparison, 'unavailable');
  assert.equal(result.accepted_benchmark, false);
  const mode = result.contexts.short.fyodor.ordinary;
  assert.equal(mode.tokens_per_second, 32);
  assert.ok(!('percent_of_llama' in mode));
});

test('archive rejects wrong inventory, workload, parity or duration', t => {
  const path = join(temporary(t), 'archive.json');
  for (const mutate of [
    row => row.cases.reverse(),
    row => row.cases[0].parity = 1,
    row => row.decode_measurements[0].prompt_tokens = 8205,
    row => row.decode_measurements[0].generated_tokens = 31,
    row => row.decode_measurements[0].decode_ms = true,
    row => row.decode_measurements[0].decode_ms = 0,
  ]) {
    const source = archivedResult();
    mutate(source.runs[0]);
    write(path, source);
    assert.throws(() => historical(path));
  }
  write(path, JSON.stringify(archivedResult()).replace('"decode_ms":1000', '"decode_ms":NaN'));
  assert.throws(() => historical(path));
});

test('manifest normalization disables injected profile settings', () => {
  const settings = normalizeSettings({NYA_CUDA_PROFILE: '1', NYA_CUDA_DEBUG: '1', NYA_CUDA_CACHED_QUERY: '0'});
  assert.deepEqual(settings, normalizeSettings(settings));
  assert.equal(settings.NYA_CUDA_PROFILE, '0');
  assert.equal(settings.NYA_KV_TYPE, 'f32');
  assert.equal(settings.NYA_CUDA_CACHED_QUERY, '0');
  assert.ok(!('NYA_CUDA_DEBUG' in settings));
  assert.throws(() => normalizeSettings({CUDA_LAUNCH_BLOCKING: '1'}));
});

test('schedule reverses engine order for each context', () => {
  assert.deepEqual(attemptOrder(true), [
    ['short', 0, 'fyodor'], ['short', 0, 'llama'], ['short', 1, 'llama'], ['short', 1, 'fyodor'],
    ['long', 0, 'fyodor'], ['long', 0, 'llama'], ['long', 1, 'llama'], ['long', 1, 'fyodor'],
  ]);
});

test('sealed evidence rejects changed artifact', t => {
  const folder = temporary(t);
  write(join(folder, 'manifest.json'), {schema: 1});
  write(join(folder, 'seal.json'), {sha256: inventory(folder)});
  write(join(folder, 'manifest.json'), {});
  assert.throws(() => saved(folder), /evidence changed/);
});

const processRecord = begin => ({
  process_id: 123, observer_clock: 'qpc', spawn_before_seconds: begin,
  spawn_after_seconds: begin + 0.25, exit_observed_seconds: begin + 15, exit_code: 0,
  monitoring: true, idle_gate_passed: true, competing_processes: [],
});

function referenceLogs(ids, begin) {
  const lines = ['PROMPT_IDS ' + ids.join(' ')];
  for (let round = 0; round < 3; round++) {
    const start = begin + round + 1;
    lines.push(JSON.stringify({round, prompt: ids.length, generated: 32, eos: false,
      start, end: start + 0.5, decode_ms: 500, ids: Array(32).fill(1), text_hex: '61'}));
  }
  return lines.join('\n');
}

test('complete reference times without monitoring stay diagnostic', t => {
  const folder = temporary(t), ids = Array(CONTEXTS.short).fill(0);
  write(join(folder, 'process.json'), {...processRecord(1), monitoring: false});
  write(join(folder, 'stdout.log'), referenceLogs(ids, 1));
  write(join(folder, 'stderr.log'), '');
  const row = inspectAttempt(folder, 'short', 'llama', ids);
  assert.ok(row.reasons.includes('missing successful cooperative termination'));
  assert.ok(row.rows.every(obs => !obs.coverage.sampled_coverage_clear));
});

const luid = 'luid_0x00000000_0x00013020';
function monitorSamples(begin) {
  const rows = [{kind: 'header', provider: 'PDH wildcard array', adapter_luid: luid}];
  for (let t = begin; t <= begin + 15; t++) {
    rows.push({kind: 'sample', qpc_observed_seconds: t,
      target_counters: [{instance: 'pid_123_' + luid + '_eng_0', process_id: 123, status: 0, engine_percent: 5}]});
  }
  rows.push({kind: 'end', failed: false, requested_stop: true});
  return rows.map(row => JSON.stringify(row)).join('\n') + '\n';
}

function nativeLogs(prompt, begin) {
  const stdout = ['startup', 'TEXT a'], stderr = ['CUDA native metadata Q4: selected'];
  for (const [index, [round, mode]] of caseOrder().entries()) {
    stdout.push(JSON.stringify({round, mode, prompt, generated: 32, parity: true}));
    stderr.push('CASE round=' + round + ' mode=' + mode);
    const mtp = mode !== 'ordinary';
    if (mtp) {
      stderr.push('MTP target: resident borrowed KV; assistant: host/assisted',
        'MTP verification: ' + (mode === 'mtp-serial2' ? 'serial' : 'batched') + '; proposal window=' + mode.at(-1));
      if (mode === 'mtp-joint3') stderr.push('MTP joint base: enabled; proposal window=3');
    }
    const signature = 'mode=' + (mtp ? 'mtp' : 'ordinary') + ' prompt=' + prompt + ' generated=32';
    const start = begin + index + 1;
    const duration = round ? .25 : .75;
    stderr.push('Generation profile: ' + signature + ' decode_loop_ms=' + (duration * 1000),
      'Generation interval: ' + signature + ' clock=qpc start_seconds=' + start + ' end_seconds=' + (start + duration) + ' valid=1');
  }
  return [stdout.join('\r\n'), stderr.join('\r\n')];
}

const seal = folder => write(join(folder, 'seal.json'), {errors: [], sha256: inventory(folder)});
function pairedFixture(folder) {
  const model = 'E:\\models\\Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf';
  const sha256 = 'a'.repeat(64), identity = {sha256, size: 1};
  const manifest = {
    schema: 1, kind: 'normal-speed-generation', paired: true, started_utc: '2026-11-14T12:00:00Z',
    settings: normalizeSettings({}), workload: workload(), commands: {},
    reference_revision: '5266f24da75dc449bd56cbed7addb9c8e4a6a73e',
    models: {[model]: identity, 'mtp-gemma-4-12B-it.gguf': identity},
    executables: {fyodor: {path: 'fyodor.exe', sha256}, llama: {path: 'llama.exe', sha256}},
    input_sha256: {'fyodor.exe': sha256, 'llama.exe': sha256},
  };
  for (const [index, [context, block, engine]] of attemptOrder(true).entries()) {
    const ids = Array(CONTEXTS[context]).fill(0);
    write(join(folder, context + '-' + engine + '.ids'), ids.join(' '));
    const name = [context, block + 1, engine].join('-'), path = join(folder, name), begin = index * 20 + 1;
    fs.mkdirSync(path);
    const command = engine === 'fyodor' ? ['fyodor.exe', context] : ['llama.exe', model, context];
    manifest.commands[name] = command;
    write(join(path, 'process.json'), {...processRecord(begin), context, command});
    const [out, err] = engine === 'fyodor' ? nativeLogs(ids.length, begin) : [referenceLogs(ids, begin), ''];
    write(join(path, 'stdout.log'), out);
    write(join(path, 'stderr.log'), err);
    write(join(path, 'gpu-monitor.json'), {adapter: {counter_luid: luid}, ready: true, successful_stop: true, errors: []});
    write(join(path, 'gpu-pdh.jsonl'), monitorSamples(begin));
  }
  write(join(folder, 'manifest.json'), manifest);
  seal(folder);
}

test('paired reports require matching outputs, clocks, dispatch and positive attributed GPU samples', t => {
  const folder = temporary(t);
  pairedFixture(folder);
  const report = saved(folder);
  assert.deepEqual(report.reasons, []);
  assert.equal(report.comparison, 'fresh comparable generation');
  assert.equal(report.accepted_benchmark, false);
  assert.equal(report.target_met, true);
  for (const cell of Object.values(report.contexts)) {
    assert.equal(cell.llama.tokens_per_second, 64);
    for (const mode of MODES) {
      assert.equal(cell.fyodor[mode].repetitions, 4);
      assert.equal(cell.fyodor[mode].percent_of_llama, 200);
    }
  }
  const changes = [
    ['short-1-llama/stdout.log', text => text.replaceAll('"61"', '"62"'), /output bytes differ/],
    ['short-1-llama/stdout.log', text => text.replace('"61"', '"61x"'), /Invalid generated text/],
    ['short-2-fyodor/stderr.log', text => text.replace('clock=qpc', 'clock=monotonic'), /Wrong or failed clock/],
    ['short-2-fyodor/stderr.log', text => text.replace('decode_loop_ms=750', 'decode_loop_ms=749'), /duration/],
    ['short-2-fyodor/stderr.log', text => text.replace('joint base: enabled', 'joint base: disabled'), /dispatch missing/],
    ['long-1-llama/gpu-pdh.jsonl', text => text.replaceAll('"engine_percent":5', '"engine_percent":0'), /No positive/],
    ['long-2-fyodor/gpu-pdh.jsonl', text => text.replaceAll('123', '124'), /unattributed GPU activity/],
    ['short-1-llama/gpu-pdh.jsonl', text => text.replaceAll('pid_123_', 'pid_124_'), /counter identity mismatch/],
  ];
  for (const [path, mutate, expected] of changes) {
    const target = join(folder, path), original = fs.readFileSync(target, 'utf8');
    write(target, mutate(original));
    seal(folder);
    const result = saved(folder);
    assert.equal(result.comparison, 'unavailable');
    assert.match(result.reasons.join('\n'), expected);
    write(target, original);
  }
});

test('observer records completed child and cleans up on competition', async t => {
  const parent = temporary(t);
  for (const compete of [false, true]) {
    const folder = join(parent, String(compete));
    let active, stopped = false, failure;
    const gate = {
      configure: () => {}, idle: () => [], setActivePid: pid => { active = pid; },
      snapshot: () => ({pid: active}), competitors: () => compete ? [456] : [],
    };
    const capture = () => ({
      checkAlive: () => assert.ok(active > 0),
      stop: error => { stopped = true; failure = error; },
    });
    const run = collectAttempt(folder, 'short',
      [process.execPath, '-e', compete ? 'setInterval(() => {}, 60000)' : 'console.log("complete")'],
      process.env, gate, capture, 5, new AbortController().signal);
    if (compete) await assert.rejects(run, /Competing GPU activity/);
    else await run;
    const row = JSON.parse(fs.readFileSync(join(folder, 'process.json'), 'utf8'));
    assert.equal(stopped, true);
    assert.equal(active, null);
    assert.equal(Boolean(failure), compete);
    assert.equal(Boolean(row.terminated_by_observer), compete);
    assert.equal(Boolean(row.idle_gate_passed), !compete);
    if (!compete) assert.equal(row.exit_code, 0);
  }
});
