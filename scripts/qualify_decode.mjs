import fs from 'node:fs';
import { join, resolve, dirname, basename, extname } from 'node:path';
import {
  ROOT,
  EXE,
  cli,
  options,
  exec,
  probe,
  clean_env,
  hash,
  digest,
  ids_hash,
  check,
  equal,
  median,
  sum,
  quantile,
  utc,
  timestamp,
  json,
  save,
} from './bench_common.mjs';
import os from 'node:os';
export { ROOT, EXE, probe, clean_env, digest, ids_hash, quantile, save };
export const REFERENCE = '38bd64c852c4b460434cc7162fa9bdcf242faf86502581a754cb72956bb17f84';
export const OWNER = '71667f9e601a4b914a98425c59150b731f6e15d260d661dbd1f1ee07469fc7db';
export const CASES = ['prose', 'code', 'retrieval'];
export const FIXTURES = {
  prose: 'Explain the phases of the moon in detail.\n\nAnswer: The Moon appears to change shape because',
  code: 'Write a Python function to reverse a sentence word by word.\n\ndef reverse_words(sentence):\n    ',
  retrieval:
    'The blue key is in the kitchen. The yellow key is in the garden. Where is the blue key?\nAnswer: The blue key is',
};
export const META =
  'name,driver_version,memory.total,memory.free,display_active,pcie.link.gen.current,pcie.link.width.current,clocks.sm,clocks.mem,power.limit,power.draw,utilization.gpu';

export function hardware() {
  const machine = { os: os.version(), cpu: os.cpus()[0]?.model, logical_processors: os.cpus().length };
  if (EXE) {
    const data = probe(
      'powershell.exe',
      '-NoProfile',
      '-Command',
      '@{cpu=(Get-CimInstance Win32_Processor).Name;dimms=@(Get-CimInstance Win32_PhysicalMemory | Select-Object Capacity,ConfiguredClockSpeed,Speed,SMBIOSMemoryType,BankLabel);os=(Get-CimInstance Win32_OperatingSystem).Caption} | ConvertTo-Json -Compress',
    );
    if (data) Object.assign(machine, JSON.parse(data));
  }
  return {
    ...machine,
    gpu_fields: META,
    gpu_snapshot: probe('nvidia-smi', '--query-gpu=' + META, '--format=csv,noheader,nounits'),
    memory_channels: 'unverified',
  };
}
export function encode(exe, model, input) {
  let out;
  try {
    out = exec(exe, [model, '--encode'], { env: clean_env(), input, timeout: 240000 }).trim();
  } catch {
    throw new Error('Tokenizer rejected the workload or exceeded 65,536 tokens');
  }
  const ids = out.split(/\s+/).map(Number);
  check(
    out && ids.length <= 65536 && ids.every((x) => Number.isInteger(x) && x >= 0 && x < 2 ** 31),
    'Invalid tokenizer output',
  );
  return ids;
}
export function workload(suite, name, size) {
  if (!suite) return FIXTURES[name];
  const p = join(suite, name + '-' + size + '.txt'),
    st = fs.statSync(p, { throwIfNoEntry: false });
  check(st?.isFile() && st.size <= 4 * 1024 * 1024, 'Missing or oversized ' + basename(p));
  const body = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(fs.readFileSync(p));
  check(body.trim() && !/\0|<\|turn>|<turn\|>/.test(body), 'Invalid message body in ' + basename(p));
  return '<|turn>user\n' + body + '<turn|>\n<|turn>model\n';
}
export function verify(r, c, n, count) {
  check(
    r.depth === n && r.final_depth === n + count && r.committed === count && r.ids?.length === count + 1,
    'Wrong logical depth or number of committed outputs',
  );
  const g = r.gaps_ms;
  check(
    g?.length === count &&
      Number.isFinite(r.seconds) &&
      r.seconds > 0 &&
      g.every((x) => Number.isFinite(x) && x >= 0) &&
      Math.abs(sum(g) - r.seconds * 1000) <= 0.01,
    'Inconsistent wall clock or gaps',
  );
  check(r.kv === c.kv && r.engine === c.engine, 'Different engine or KV precision executed');
  const split = c.ffn_layers ?? 0;
  check((r.decode_ffn_calls ?? 0) === count * split, 'Incorrect number of offloaded FFN calls');
  if (c.page)
    check(
      r.paged_heads >= count && r.execution === (split ? 'cpu-paged-cuda-ffn' : 'cpu-paged'),
      'Required paged dispatch did not execute',
    );
  else check(r.paged_heads === 0, 'Unexpected paged dispatch');
  if (c.compute === 'cuda')
    check(r.execution === 'resident' && r.device_weights_bytes, 'CUDA resident plan fell back');
  Object.assign(r, {
    rate: count / r.seconds,
    p50_ms: quantile(g, 0.5),
    p95_ms: quantile(g, 0.95),
    max_ms: Math.max(...g),
  });
}
export function launch(exe, model, c, tokens, count, timeout) {
  const env = {
    ...clean_env(),
    NYA_PAGE_SIZE: String(c.page),
    FYODOR_LLAMA_PAGE_SIZE: String(c.page),
    NYA_COMPUTE: c.compute ?? 'cpu',
    NYA_CPU_THREADS: String(c.threads),
  };
  if (c.ffn_layers)
    Object.assign(env, { NYA_DECODE_FFN_LAYERS: String(c.ffn_layers), NYA_CUDA_ASSISTED_FFN: '1' });
  let out;
  try {
    out = exec(exe, [model, tokens.length, count], {
      input: tokens.join(' ') + '\n',
      env,
      timeout: 1000 * timeout,
    });
  } catch (e) {
    throw new Error(
      (e.stderr?.includes('Insufficient RAM') ? 'insufficient RAM' : 'admission or execution failed') +
        ' (exit ' +
        (e.status ?? e.code) +
        ')',
    );
  }
  const row = JSON.parse(out);
  verify(row, c, tokens.length, count);
  row.output_hash = ids_hash(row.ids);
  delete row.ids;
  return row;
}
export function configurations(page, cuda, split = 0, threads = 6) {
  const native = { engine: 'nya', folder: 'c23', kv: 'f32', page: 0, compute: 'cpu', threads };
  const stock = {
    engine: 'llama-stock',
    folder: 'stock/bin',
    kv: 'f16',
    page: 0,
    compute: 'cpu',
    threads,
  };
  const fork = { ...stock, engine: 'llama-fyodor', folder: 'fork/bin' };
  const out = {
    stock,
    'fork-off': fork,
    'fork-paged': { ...fork, page },
    native,
    'native-paged': { ...native, page },
  };
  if (cuda) out['native-cuda'] = { ...native, folder: 'cuda23', compute: 'cuda' };
  if (split) out['native-split'] = { ...native, folder: 'cuda23', page, ffn_layers: split };
  return out;
}
export function assess(data) {
  const rows = [];
  for (const config in data.configs)
    for (const workload of CASES)
      for (const size of data.sizes) {
        const group = data.attempts.filter(
            (r) => r.config === config && r.name === workload && r.size === size,
          ),
          valid = group.filter((r) => r.valid && !r.warmup),
          fail = group.find((r) => !r.valid);
        const s = { config, workload, size, status: 'UNVERIFIED', trials: valid.length };
        if (valid.length) {
          const g = valid.flatMap((r) => r.gaps_ms),
            rate = median(valid.map((r) => r.rate));
          Object.assign(s, {
            median: rate,
            p50_ms: quantile(g, 0.5),
            p95_ms: quantile(g, 0.95),
            max_ms: Math.max(...g),
            peak_rss_bytes: Math.max(...valid.map((r) => r.peak_rss_bytes ?? 0)),
            remaining_ms: Math.max(0, 1000 / rate - 1000 / 30),
          });
        }
        if (fail) Object.assign(s, { status: 'FAIL', reason: fail.error });
        else if (data.mode === 'fixture') s.reason = 'Fixture only';
        else if (size !== 65536) s.reason = 'Context diagnostic';
        else if (valid.length < 5) s.reason = 'Insufficient trials';
        else if (data.configs[config].kv !== 'f16') s.reason = 'F32 oracle';
        else if (s.median < 30) Object.assign(s, { status: 'FAIL', reason: 'Median below 30 tok/s' });
        else s.reason = 'Independent model quality, traffic and stable-fit evidence still required';
        rows.push(s);
      }
  for (const r of rows)
    for (const ref of rows)
      if (
        r.workload === ref.workload &&
        r.size === ref.size &&
        ['stock', 'fork-off', 'native'].includes(ref.config) &&
        r.median &&
        ref.median &&
        r.status !== 'FAIL' &&
        ref.status !== 'FAIL' &&
        data.configs[r.config].kv === data.configs[ref.config].kv
      )
        (r.relative ??= {})[ref.config] = r.median / ref.median;
  data.summary = rows;
  if (
    data.mode === 'hardware' &&
    rows.some((r) => r.config === 'fork-paged' && r.size === 65536 && r.status === 'FAIL')
  ) {
    data.selected_gate = 'FAIL';
    if (data.model_sha256 === REFERENCE) data.reference_gate = 'FAIL';
  }
}
export function finish(out, d) {
  assess(d);
  save(join(out, 'results.json'), d);
  save(
    join(out, 'report.json'),
    Object.fromEntries(
      ['mode', 'model', 'configs', 'blockers', 'summary', 'selected_gate', 'reference_gate'].map((k) => [
        k,
        d[k],
      ]),
    ),
  );
  const lines = [
    '# Single-stream decode',
    '',
    'Selected model **' + d.selected_gate + '**',
    'Unsloth reference **' + d.reference_gate + '**',
    '',
    ...d.blockers,
    '',
    '| Build | Workload | Context | Trials | Median tok/s | p95 ms | Status | Reason |',
    '|---|---|---:|---:|---:|---:|---|---|',
  ];
  for (const s of d.summary)
    lines.push(
      '| ' +
        [
          s.config,
          s.workload,
          s.size || 'short',
          s.trials,
          s.median?.toFixed(2) ?? '—',
          s.p95_ms?.toFixed(2) ?? '—',
          s.status,
          s.reason,
        ].join(' | ') +
        ' |',
    );
  const p = join(out, 'RESULTS.md');
  fs.writeFileSync(p, lines.join('\n') + '\n');
  console.log(p);
}

function preflight(root, model, a, d, bins) {
  const pin = json(join(ROOT, 'integration/llama/manifest.json')),
    record = json(join(root, 'integration.json'));
  check(
    Object.keys(pin).every((k) => equal(pin[k], record[k])),
    'Integration revision mismatch. Rebuild both controls.',
  );
  d.integration = { ...pin };
  for (const k of ['compiler', 'shared_flags', 'shared_sha256']) {
    check(k in record, 'Incomplete integration manifest');
    d.integration[k] = record[k];
  }
  check(d.fork_base === pin.base, 'Unexpected fork base. Run bootstrap_decode.mjs first.');
  const hardware = d.mode === 'hardware';
  if (hardware)
    exec(
      process.execPath,
      [
        join(ROOT, 'scripts/bootstrap_decode.mjs'),
        '--root',
        root,
        '--control',
        record.control,
        '--check',
      ],
      { timeout: 120000 },
    );
  check(fs.statSync(model, { throwIfNoEntry: false })?.isFile(), 'Missing local model');
  d.model_sha256 = digest(model);
  check(
    !hardware || [REFERENCE, OWNER].includes(d.model_sha256),
    'Model identity differs from both pinned files',
  );
  for (const [key, exe] of Object.entries(bins)) {
    check(
      fs.statSync(exe, { throwIfNoEntry: false })?.isFile(),
      'Missing ' + key + ' trial driver. Run bootstrap_decode.mjs first.',
    );
    const c = d.configs[key];
    c.binary_sha256 = digest(exe);
    if (/^(stock|fork)/.test(key))
      c.libraries = Object.fromEntries(
        fs
          .readdirSync(dirname(exe))
          .filter((f) => ['.dll', '.so', '.dylib'].includes(extname(f)))
          .map((f) => [f, digest(join(dirname(exe), f))]),
      );
  }
  if (!hardware) return;
  const plans = (d.plans = {}),
    planner = ['cuda23', 'c23']
      .map((folder) => join(root, folder, 'fyodor-plan' + EXE))
      .find((p) => fs.existsSync(p));
  for (const [key, page, compute] of [
    ['dense', 0, 'cpu'],
    ['paged', a.page, 'cpu'],
    ['resident', 0, 'cuda'],
    ['companion', a.page, 'llama-fyodor'],
  ]) {
    plans[key] = JSON.parse(
      exec(planner, [model, 66080, compute], {
        env: { ...clean_env(), NYA_PAGE_SIZE: String(page), FYODOR_LLAMA_PAGE_SIZE: String(page) },
        timeout: 240000,
      }),
    );
  }
  const p = plans.paged;
  check(
    p.supported &&
      p.architecture === 'gemma4' &&
      p.local_layers === 50 &&
      p.global_layers === 10 &&
      p.window === 1024 &&
      p.q4_k_bytes &&
      p.q6_k_bytes,
    'Unexpected graph or unsupported tensor map',
  );
  d.template_probe_sha256 = Object.fromEntries(
    ['stock', 'native', 'fork-off'].map((k) => [
      k,
      ids_hash(
        encode(bins[k], model, '<|turn>user\nExplain the phases of the Moon.<turn|>\n<|turn>model\n'),
      ),
    ]),
  );
  check(
    new Set(Object.values(d.template_probe_sha256)).size === 1,
    'Tokenizer mismatch on template probe',
  );
  const min = (d.minimum_working_bytes =
    p.weights_bytes + Math.floor(p.active_kv_bytes / 2) + 512 * 1024 ** 2);
  if (min > (p.ram.free || 0))
    d.blockers.push('Free RAM is below the CPU FP16 working set. The CPU controls cannot run safely.');
  else if (!plans.companion.fit)
    d.blockers.push('The FP16 companion cannot fit its padded cache and scratch within available RAM.');
  if (p.vram.free != null && min > (p.ram.free || 0) + p.vram.free)
    d.blockers.push(
      'Even the combined free RAM and VRAM are below weights, active FP16 KV and reserve.',
    );
  check(a.suite, 'Supply independent held-out workloads with --suite.');
}
cli(import.meta, (argv) => {
  const a = options(
    argv,
    ['root', 'model'],
    { suite: null, out: null, page: 32, threads: 6, cuda: false, ffn_layers: 0 },
    'fixture|hardware',
  );
  const [mode] = a._;
  check(a._.length === 1 && ['fixture', 'hardware'].includes(mode), 'Expected fixture or hardware');
  check(
    [16, 32, 64].includes(a.page) &&
      a.threads >= 1 &&
      a.threads <= 64 &&
      a.ffn_layers >= 0 &&
      a.ffn_layers <= 256,
    'Invalid page, threads or FFN layers',
  );
  const fixture = mode === 'fixture',
    root = resolve(a.root),
    model = resolve(a.model),
    out = a.out || join(root, 'decode-' + timestamp() + '-' + process.pid);
  fs.mkdirSync(dirname(out), { recursive: true });
  fs.mkdirSync(out);
  const configs = configurations(a.page, a.cuda, a.ffn_layers, a.threads);
  const d = {
    mode,
    selected_gate: 'UNVERIFIED',
    reference_gate: 'UNVERIFIED',
    model: basename(model),
    configs,
    hardware: hardware(),
    sizes: fixture ? [0] : [512, 32768, 65536],
    sampler: 'greedy, lowest ID wins ties, fixed-length continuation including EOS',
    seed: 42,
    warmups: fixture ? 0 : 1,
    repetitions: fixture ? 1 : 5,
    outputs: fixture ? 6 : 512,
    lookahead: fixture ? 1 : 32,
    started: utc(),
    attempts: [],
    inputs: [],
    blockers: [],
    fyodor_revision: probe('git', '-C', ROOT, 'rev-parse', 'HEAD'),
    fork_base: probe('git', '-C', join(root, 'llama-fyodor'), 'rev-parse', 'HEAD'),
  };
  const bins = Object.fromEntries(
    Object.entries(configs).map(([k, c]) => [k, join(root, c.folder, 'fyodor-trial' + EXE)]),
  );
  try {
    preflight(root, model, a, d, bins);
    const inputs = [];
    for (const name of CASES)
      for (const size of d.sizes) {
        const body = workload(fixture ? null : a.suite, name, size),
          tokens = encode(bins.stock, model, body);
        if (size) {
          const chunks = new Set();
          for (let i = 0; i < size; i += 32) chunks.add(tokens.slice(i, i + 32).join(','));
          check(
            tokens.length === size && new Set(tokens).size >= 80 && chunks.size >= Math.floor(size / 40),
            name + '-' + size + ' has wrong length or repeated filler',
          );
        }
        for (const k of ['fork-off', 'native'])
          check(equal(encode(bins[k], model, body), tokens), name + '-' + size + ' tokenizer mismatch');
        const ids = ids_hash(tokens);
        check(!d.inputs.some((x) => x.ids === ids), 'Duplicate held-out workload');
        inputs.push({ name, size, tokens });
        d.inputs.push({ name, size, count: tokens.length, ids, text: hash(body) });
      }
    save(join(out, 'manifest.json'), d);
    if (d.blockers.length) {
      process.exitCode = 2;
      return;
    }
    const log = join(out, 'attempts.jsonl');
    fs.writeFileSync(log, '', { flag: 'wx' });
    for (const { name, size, tokens } of inputs) {
      const baseline = {};
      for (let round = 0 - d.warmups; round < d.repetitions; round++)
        for (const [key, c] of Object.entries(configs)) {
          const row = { config: key, name, size, round, warmup: round < 0, valid: false };
          try {
            if (!fixture && key.startsWith('native')) {
              const p =
                d.plans[
                  {
                    native: 'dense',
                    'native-paged': 'paged',
                    'native-cuda': 'resident',
                    'native-split': 'paged',
                  }[key]
                ];
              check(
                p.fit && p.compute === c.compute,
                'Unsupported placement or insufficient memory at primary depth',
              );
            }
            Object.assign(row, launch(bins[key], model, c, tokens, d.outputs, fixture ? 180 : 14400));
            const ref = key.startsWith('native') ? 'native' : 'stock';
            if (key === ref) baseline[ref] ??= row.output_hash;
            check(row.output_hash === baseline[ref], 'Greedy tokens diverged from matching control');
            row.valid = true;
          } catch (e) {
            row.error = e.message;
          }
          fs.appendFileSync(log, JSON.stringify(row) + '\n');
          d.attempts.push(row);
          console.log(key, name, size, round, row.error ?? row.rate);
        }
    }
    if (d.attempts.some((r) => !r.valid)) process.exitCode = 1;
  } catch (e) {
    d.blockers.push(e.message);
    process.exitCode = 2;
  } finally {
    finish(out, d);
  }
});
