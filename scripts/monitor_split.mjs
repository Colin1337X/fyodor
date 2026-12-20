import fs from 'node:fs';
import { join, dirname } from 'node:path';
import {
  ROOT,
  EXE,
  cli,
  options,
  exec,
  digest,
  check,
  sum,
  utc,
  read,
  stringify,
} from './bench_common.mjs';
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
const GPU = {
  index: 'index',
  pci_bus_id: 'pci.bus_id',
  total_mib: 'memory.total',
  free_mib: 'memory.free',
  used_mib: 'memory.used',
  gpu_pct: 'utilization.gpu',
  memory_pct: 'utilization.memory',
  sm_mhz: 'clocks.sm',
  memory_mhz: 'clocks.mem',
  power_w: 'power.draw',
  power_limit_w: 'power.limit',
  temperature_c: 'temperature.gpu',
  pcie_gen: 'pcie.link.gen.current',
  pcie_width: 'pcie.link.width.current',
};

export function gpu_sample() {
  let result;
  try {
    result = exec(
      'nvidia-smi',
      ['--query-gpu=' + Object.values(GPU).join(','), '--format=csv,noheader,nounits'],
      { timeout: 4000 },
    );
  } catch (e) {
    return { gpus: [], gpu_status: e.code === 'ENOENT' ? 'unavailable' : 'query_failed' };
  }
  const keys = Object.keys(GPU),
    gpus = [];
  for (const line of result.trim().split(/\r?\n/)) {
    const v = line.split(',').map((x) => x.trim());
    if (v.length === keys.length)
      gpus.push(
        Object.fromEntries(
          keys.map((k, i) => [
            k,
            k === 'pci_bus_id' ? v[i] : v[i] && Number.isFinite(+v[i]) ? +v[i] : null,
          ]),
        ),
      );
  }
  return { gpus, gpu_status: gpus.length ? 'ok' : 'no_data' };
}
export function sampler() {
  check(EXE, 'Capture requires Windows');
  const src = join(import.meta.dirname, 'monitor_split_win32.c'),
    dir = join(ROOT, '.tools', 'monitors'),
    bin = join(dir, 'win32-' + digest(src) + EXE);
  if (!fs.existsSync(bin)) {
    fs.mkdirSync(dir, { recursive: true });
    const tmp = bin + '.' + process.pid + EXE;
    exec(process.env.CC || 'gcc', ['-std=c17', '-O2', src, '-o', tmp, '-lpsapi']);
    fs.renameSync(tmp, bin);
  }
  return bin;
}
export async function watch(pid, out, interval = 15) {
  check(
    Number.isInteger(pid) &&
      pid > 0 &&
      pid < 2 ** 32 &&
      Number.isInteger(interval) &&
      interval >= 10 &&
      interval <= 20,
    'Expected a PID and interval of 10..20 seconds',
  );
  const exe = sampler();
  fs.mkdirSync(dirname(out), { recursive: true });
  fs.writeFileSync(out, '', { flag: 'wx' });
  const child = spawn(exe, [pid, interval], { windowsHide: true, stdio: ['ignore', 'pipe', 'inherit'] });
  const done = new Promise((r) => {
    child.on('error', () => r(-1));
    child.on('close', r);
  });
  try {
    for await (const line of createInterface({ input: child.stdout, crlfDelay: Infinity })) {
      const row = { pid, utc: utc(), ...JSON.parse(line) };
      if (row.event === 'sample') Object.assign(row, gpu_sample());
      fs.appendFileSync(out, JSON.stringify(row) + '\n');
    }
    check((await done) === 0, 'Process sampler failed');
  } finally {
    if (child.exitCode == null) child.kill();
  }
}
function stats(rows, key) {
  const v = rows.map((r) => r[key]).filter((x) => x != null);
  return v.length
    ? {
        samples: v.length,
        min: v.reduce((a, b) => Math.min(a, b)),
        max: v.reduce((a, b) => Math.max(a, b)),
        mean: +(sum(v) / v.length).toFixed(3),
      }
    : null;
}
export function summary(path) {
  const rows = [],
    lines = read(path).split('\n');
  for (const [i, line] of lines.entries()) {
    let row;
    try {
      row = JSON.parse(line);
    } catch (e) {
      if (i === lines.length - 1) break;
      throw e;
    }
    const prev = rows.at(-1);
    check(
      ['sample', 'exit'].includes(row.event) &&
        Number.isInteger(row.pid) &&
        Number.isFinite(row.elapsed_s) &&
        (!prev || (prev.pid === row.pid && prev.elapsed_s <= row.elapsed_s && prev.event !== 'exit')),
      'Expected one chronological process trace',
    );
    rows.push(row);
  }
  check(rows.length, 'No complete records');
  const first = rows[0],
    last = rows.at(-1),
    samples = rows.filter((r) => r.event === 'sample');
  const counters = {},
    memory = {},
    devices = new Map(),
    gpus = {};
  for (const key of [
    'cpu_s',
    'user_s',
    'kernel_s',
    'io_read_bytes',
    'io_write_bytes',
    'io_read_ops',
    'io_write_ops',
    'page_faults',
  ]) {
    const v = rows.map((r) => r[key]).filter((x) => x != null);
    let delta = v.length > 1 ? v.at(-1) - v[0] : null;
    if (key === 'page_faults' && delta != null) delta = delta >>> 0;
    counters[key] = { samples: v.length, last: v.at(-1) ?? null, delta };
  }
  for (const key of [
    'ram_total_bytes',
    'ram_available_bytes',
    'working_set_bytes',
    'peak_working_set_bytes',
    'private_commit_bytes',
    'peak_private_commit_bytes',
  ])
    memory[key] = stats(rows, key);
  for (const r of samples)
    for (const gpu of r.gpus ?? []) {
      const bus = gpu.pci_bus_id;
      if (!devices.has(bus)) devices.set(bus, []);
      devices.get(bus).push(gpu);
    }
  for (const [bus, records] of devices)
    gpus[bus] = Object.fromEntries(
      Object.keys(GPU)
        .slice(2)
        .map((k) => [k, stats(records, k)]),
    );
  return {
    pid: first.pid,
    samples: samples.length,
    start_utc: first.utc,
    end_utc: last.utc,
    elapsed_s: +(last.elapsed_s - first.elapsed_s).toFixed(6),
    exited: last.event === 'exit',
    exit_code: last.exit_code ?? null,
    gpu_missing_samples: samples.filter((r) => !r.gpus?.length).length,
    counters,
    memory,
    gpus,
  };
}
cli(import.meta, (argv) => {
  const a = options(argv, [], { pid: 0, summary: null, out: null, interval: 15 });
  if (a.summary) {
    check(!a.pid && !a.out, '--summary writes to stdout');
    console.log(stringify(summary(a.summary)));
    return;
  }
  check(a.out, 'Capture requires --pid and --out');
  return watch(a.pid, a.out, a.interval);
});
