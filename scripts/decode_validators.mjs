// Offline checks for normal-speed generation logs and sampled Windows GPU evidence.
// The report contract is joint-base only. These checks never confer scorecard acceptance.
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { check, equal, hash, json } from './bench_common.mjs';

export const CONTEXTS = {short: 25, long: 8205};
export const MODES = ['ordinary', 'mtp-serial2', 'mtp-batch2', 'mtp-joint3'];
export const OUTPUT_TOKENS = 32;
export const caseOrder = () => [0, 1, 2].flatMap(round =>
  (round === 1 ? MODES.toReversed() : MODES).map(mode => [round, mode]));

const decoder = new TextDecoder('utf-8', {fatal: true, ignoreBOM: true});
const readText = path => decoder.decode(readFileSync(path)).replace(/\r\n?/g, '\n');
const isToken = n => Number.isSafeInteger(n) && n >= 0;
const validDuration = (start, end, ms) =>
  [start, end, ms].every(Number.isFinite) && start > 0 && end > start && ms > 0 &&
  Math.abs((end - start) * 1000 - ms) <= .000003; // QPC endpoints and ms differ only by rounding.

function tokens(line) {
  const fields = line.trim().split(/\s+/);
  check(fields.every(t => /^\+?\d+$/.test(t) && isToken(Number(t))), 'Invalid token ID');
  return fields.map(Number);
}

export function promptIds(folder, context) {
  const [left, right] = ['fyodor', 'llama'].map(engine =>
    tokens(readText(join(folder, context + '-' + engine + '.ids'))));
  check(equal(left, right) && left.length === CONTEXTS[context], context + ' prompt token proof differs');
  return left;
}

function lifetime(run) {
  const {process_id: pid, spawn_before_seconds: before, spawn_after_seconds: after,
    exit_observed_seconds: end} = run;
  check(run.exit_code === 0 && !run.observer_error && !run.terminated_by_observer &&
    run.observer_clock === 'qpc' && Number.isSafeInteger(pid) && pid > 0 &&
    [before, after, end].every(Number.isFinite) && 0 <= before && before <= after && after < end,
    'Invalid or incomplete child lifetime evidence');
  return {pid, bounds: [before, end]};
}

// A PDH percentage measures the interval ending at each sample. Attribute activity
// only where that interval overlaps this attempt's actual child lifetime.
function coverage(rows, {luid, pid, bounds}, {start, end}) {
  const errors = new Set();
  const positive_engines = [];
  const header = rows[0], last = rows.at(-1);
  if (header?.kind !== 'header' || header.provider !== 'PDH wildcard array' || header.adapter_luid !== luid) {
    errors.add('missing or mismatched PDH adapter header');
  }
  if (last?.kind !== 'end' || last.failed !== false || last.requested_stop !== true) {
    errors.add('missing successful cooperative termination');
  }
  if (rows.some(row => row.kind === 'error')) errors.add('collector error');
  const samples = rows.filter(row => row.kind === 'sample');
  const times = samples.map(row => row.qpc_observed_seconds);
  if (!times.length || !times.every(Number.isFinite)) {
    errors.add('missing or invalid sample timestamps');
  } else if (times.some((t, i) => i && t <= times[i - 1])) {
    errors.add('nonmonotonic sample timestamps');
  } else {
    if (times[0] > start || times.at(-1) < end) errors.add('measured interval not bracketed');
    for (let i = 1; i < times.length; i++) {
      const previous = times[i - 1], now = times[i];
      if (now <= start || previous >= end) continue;
      if (now - previous > 1.5) errors.add('sampling gap');
      const counters = samples[i].target_counters;
      if (!Array.isArray(counters) || !counters.length) {
        errors.add('missing target counters');
        continue;
      }
      for (const counter of counters) {
        const {process_id, engine_percent, status, instance} = counter;
        const match = /^pid_(\d+)_(luid_0x[0-9a-f]{8}_0x[0-9a-f]{8})_/.exec(instance?.toLowerCase());
        if (!match || match[2] !== luid || Number(match[1]) !== process_id) errors.add('counter identity mismatch');
        if (![0, 1].includes(status) || !Number.isFinite(engine_percent) || engine_percent < 0 || engine_percent > 100) {
          errors.add('invalid target counter');
          continue;
        }
        if (!engine_percent) continue;
        const known_workload = process_id === pid && previous < bounds[1] && now > bounds[0];
        positive_engines.push({process_id, interval: [previous, now], engine_percent, known_workload});
        if (!known_workload) errors.add('unattributed GPU activity');
      }
    }
  }
  return {accepted_benchmark: false, sampled_coverage_clear: !errors.size, errors: [...errors].sort(),
    positive_engines, limitations: [
      'Sampling cannot exclude missing short-lived processes or PID reuse.',
      'CPU activity, thermal state, workload equivalence and performance variance are not checked.',
    ]};
}

function decodeInterval(lines) {
  check(lines.length === 2, 'A case must have exactly one decode interval');
  const profile = /^Generation profile: mode=(\S+) prompt=(\d+) generated=(\d+) decode_loop_ms=(\S+)$/.exec(lines[0]);
  const span = /^Generation interval: mode=(\S+) prompt=(\d+) generated=(\d+) clock=(\S+) start_seconds=(\S+) end_seconds=(\S+) valid=(\d+)$/.exec(lines[1]);
  check(profile, 'Malformed or unpaired duration');
  check(span, 'Malformed or unpaired interval');
  const mode = profile[1], prompt = Number(profile[2]), generated = Number(profile[3]);
  check(span[1] === mode && Number(span[2]) === prompt && Number(span[3]) === generated,
    'Duration and interval identify different calls');
  check(span[4] === 'qpc' && span[7] === '1', 'Wrong or failed clock');
  const [start, end, milliseconds] = [span[5], span[6], profile[4]].map(s =>
    /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(s) ? Number(s) : NaN);
  check(validDuration(start, end, milliseconds), 'Invalid measured interval or duration does not match endpoints');
  return {mode, prompt, generated, clock: span[4], start, end, milliseconds};
}

function checkDispatch(mode, lines) {
  if (mode === 'ordinary') return;
  const expected = {
    'mtp-serial2': 'serial; proposal window=2',
    'mtp-batch2': 'batched; proposal window=2',
    'mtp-joint3': 'batched; proposal window=3',
  };
  check(lines.includes('MTP target: resident borrowed KV; assistant: host/assisted') &&
    lines.includes('MTP verification: ' + expected[mode]), 'Native ' + mode + ' dispatch missing');
  if (mode === 'mtp-joint3') {
    check(lines.includes('MTP joint base: enabled; proposal window=3'), 'Native joint dispatch missing');
  }
}

const keys = rows => rows.map(({round, mode}) => [round, mode]);

function nativeRun(stdout, stderr, bounds) {
  const outputs = stdout.split('\n').filter(line => line.startsWith('{"round":')).map(line => JSON.parse(line));
  check(equal(keys(outputs), caseOrder()), 'Incomplete or reordered generation outputs');
  check(outputs.every(row => row.parity === true && row.generated === OUTPUT_TOKENS &&
    Number.isSafeInteger(row.prompt) && row.prompt > 0), 'Output correctness or workload contract failed');
  const sections = [], startup = [];
  for (const line of stderr.split('\n')) {
    if (line.startsWith('CASE ')) {
      const m = /^CASE round=(\d+) mode=(\S+)$/.exec(line);
      check(m, 'Malformed generation case');
      sections.push({round: Number(m[1]), mode: m[2], lines: [], timings: []});
    } else {
      const section = sections.at(-1);
      (section?.lines ?? startup).push(line);
      if (/^Generation (profile|interval):/.test(line)) {
        check(section, 'Timing without a generation case');
        section.timings.push(line);
      }
    }
  }
  check(equal(keys(sections), caseOrder()), 'Incomplete or reordered case labels');
  check(startup.some(line => line.includes('CUDA native metadata Q4: selected')), 'Native CUDA metadata dispatch missing');
  let previous = bounds[0];
  const rows = sections.map(({round, mode, lines, timings}, i) => {
    const interval = decodeInterval(timings);
    check(interval.mode === (mode === 'ordinary' ? 'ordinary' : 'mtp') && interval.prompt === outputs[i].prompt &&
      interval.generated === outputs[i].generated && previous <= interval.start && interval.end <= bounds[1],
      'Native decode interval does not match its completed case');
    checkDispatch(mode, lines);
    previous = interval.end;
    return {round, mode, interval};
  });
  const parts = stdout.split('\nTEXT ');
  check(parts.length === 2, 'Missing or ambiguous native text record');
  const end = parts[1].indexOf('\n{"round":');
  check(end > 0, 'Incomplete native text record');
  return {rows, output: Buffer.from(parts[1].slice(0, end))};
}

function referenceRun(stdout, ids, bounds) {
  const lines = stdout.split('\n');
  const prompts = lines.filter(line => line.startsWith('PROMPT_IDS'));
  check(prompts.length === 1 && /^PROMPT_IDS\s/.test(prompts[0]), 'Missing or duplicate prompt token record');
  check(equal(tokens(prompts[0].slice('PROMPT_IDS'.length)), ids), 'Reference prompt IDs differ from verified native IDs');
  const rows = lines.filter(line => line.startsWith('{')).map(line => JSON.parse(line));
  check(rows.length === 3, 'Incomplete reference rounds');
  let previous = bounds[0], output;
  for (const [index, row] of rows.entries()) {
    check(row.round === index && row.prompt === ids.length && row.generated === OUTPUT_TOKENS && row.eos === false,
      'Reference workload contract mismatch');
    check(previous > 0 && previous <= row.start && row.end <= bounds[1] && validDuration(row.start, row.end, row.decode_ms),
      'Invalid or unbounded reference interval');
    check(Array.isArray(row.ids) && row.ids.length === OUTPUT_TOKENS && row.ids.every(isToken), 'Invalid generated token IDs');
    // Buffer.from('hex') silently truncates invalid input, so validate byte pairs first.
    check(typeof row.text_hex === 'string' && /^\s*(?:[a-fA-F0-9]{2}\s*)+$/.test(row.text_hex), 'Invalid generated text');
    const bytes = Buffer.from(row.text_hex.replace(/\s+/g, ''), 'hex');
    check(bytes.length <= 8192, 'Invalid generated text size');
    decoder.decode(bytes);
    check(!index || (equal(rows[0].ids, row.ids) && output.equals(bytes)), 'Greedy output changed across reference rounds');
    output = bytes;
    previous = row.end;
  }
  return {rows, output};
}

export function inspectAttempt(attempt, context, engine, ids, run = json(join(attempt, 'process.json'))) {
  const {pid, bounds} = lifetime(run);
  const stdout = readText(join(attempt, 'stdout.log')), stderr = readText(join(attempt, 'stderr.log'));
  check(!/compute.sanitizer|compile_time_memcheck=1|SANITIZER_MODULE/i.test(stdout + stderr), 'Instrumented process output');
  const monitorPath = join(attempt, 'gpu-monitor.json'), samplesPath = join(attempt, 'gpu-pdh.jsonl');
  const monitor = existsSync(monitorPath) ? json(monitorPath) : {};
  const data = existsSync(samplesPath) ? readText(samplesPath) : '';
  const samples = data ? data.replace(/\n$/, '').split('\n').map(line => JSON.parse(line)) : [];
  const luid = monitor.adapter?.counter_luid ?? '';
  const reasons = new Set();
  if (monitor.ready !== true || monitor.successful_stop !== true ||
      (monitor.errors && !equal(monitor.errors, [])) || !luid) {
    reasons.add('Per-process GPU monitor lifecycle evidence is missing or invalid');
  }
  if (run.monitoring !== true || run.idle_gate_passed !== true) reasons.add('Monitor or desktop idle gate did not pass');
  if (!equal(run.competing_processes, [])) reasons.add('Process observer reported missing or competing GPU activity evidence');
  const {rows, output} = engine === 'fyodor' ? nativeRun(stdout, stderr, bounds) : referenceRun(stdout, ids, bounds);
  if (engine === 'fyodor') {
    check(rows.every(row => row.interval.prompt === CONTEXTS[context]), context + ' measured native prompt count differs');
  }
  for (const row of rows) {
    const audit = coverage(samples, {pid, bounds, luid: luid.toLowerCase()}, row.interval ?? row);
    row.coverage = audit;
    if (!audit.sampled_coverage_clear) {
      for (const error of audit.errors) reasons.add(error);
    } else if (!audit.positive_engines.some(event => event.process_id === pid && event.known_workload)) {
      reasons.add('No positive GPU engine activity attributed to the benchmark child');
    }
  }
  return {rows, output, reasons: [...reasons].sort(), luid, bounds};
}

// Each side has passed its own round inventory, greedy parity, token counts,
// timing and stop checks. Compare the remaining cross-engine invariants.
export function inspectPair(native, reference, context) {
  check(native.rows.every(row => row.interval.prompt === CONTEXTS[context]) &&
    reference.rows.every(row => row.prompt === CONTEXTS[context]), 'Cross-engine prompt count differs');
  check(native.output.equals(reference.output), 'Cross-engine greedy output bytes differ');
  check(native.luid === reference.luid, 'Benchmarks used different monitored adapters');
  return hash(native.output);
}
