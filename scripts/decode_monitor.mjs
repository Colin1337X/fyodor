// Desktop GPU preflight and continuous Windows PDH telemetry for decode_benchmark.
import fs from 'node:fs';
import { execFile, spawn } from 'node:child_process';
import { join, resolve } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { promisify } from 'node:util';
import { ROOT, EXE, check, digest, exec, read, save } from './bench_common.mjs';

const run = promisify(execFile);
const quiet = { windowsHide: true, timeout: 10000, maxBuffer: 8 << 20 };
const source = join(import.meta.dirname, 'decode_monitor_win32.c');
let executable;

function helper() {
  check(EXE, 'Decode telemetry requires Windows');
  if (executable) return executable;
  const dir = join(ROOT, '.tools', 'monitors');
  const bin = join(dir, 'decode-' + digest(source) + EXE);
  if (!fs.existsSync(bin)) {
    fs.mkdirSync(dir, { recursive: true });
    const temp = bin + '.' + process.pid + EXE;
    exec(process.env.CC || 'gcc', ['-std=c17', '-O2', '-municode', source, '-o', temp, '-lpdh']);
    fs.renameSync(temp, bin);
  }
  return (executable = bin);
}

// nvidia-smi emits a fixed element hierarchy. Scope the readings to the first
// GPU, but inspect process identities across all adapters as a conservative gate.
function element(xml, tag) {
  return new RegExp('<' + tag + '(?:\\s[^>]*)?>([\\s\\S]*?)</' + tag + '>').exec(xml)?.[1] ?? '';
}

function field(xml, tag) {
  const value = element(xml, tag).trim();
  const entities = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'" };
  return (
    value.replace(
      /&(amp|lt|gt|quot|apos|#x[\da-fA-F]+|#\d+);/g,
      (_, id) =>
        entities[id] ??
        String.fromCodePoint(id[1] === 'x' ? Number.parseInt(id.slice(2), 16) : Number(id.slice(1))),
    ) || null
  );
}

export function parseSnapshot(xml) {
  const gpu = element(xml, 'gpu');
  const utilization = field(element(gpu, 'utilization'), 'gpu_util');
  const watts = element(gpu, 'gpu_power_readings');
  const power =
    field(watts, 'instant_power_draw') ||
    field(watts, 'power_draw') ||
    field(element(gpu, 'power_readings'), 'power_draw');
  check(/^\d+\s*%$/.test(utilization), 'Missing NVIDIA utilization');
  check(/^\d+(\.\d+)?\s*W$/.test(power), 'Missing NVIDIA power draw');
  const processes = [];
  for (const [, process] of xml.matchAll(/<process_info>([\s\S]*?)<\/process_info>/g)) {
    const pid = field(process, 'pid'),
      type = field(process, 'type'),
      name = field(process, 'process_name');
    check(/^\d+$/.test(pid) && type && name, 'Invalid NVIDIA process identity');
    processes.push({ pid, type, name });
  }
  check(
    xml.includes('</nvidia_smi_log>') && (xml.match(/<process_info>/g)?.length ?? 0) === processes.length,
    'Incomplete NVIDIA XML',
  );
  const clocks = element(gpu, 'clocks');
  const reasons = [...element(gpu, 'clocks_event_reasons').matchAll(/<(\w+)>([^<]*)<\/\1>/g)];
  return {
    time: Date.now() / 1000,
    utilization: Number.parseInt(utilization, 10),
    memory: field(element(gpu, 'fb_memory_usage'), 'used'),
    temperature: field(element(gpu, 'temperature'), 'gpu_temp'),
    power,
    processes,
    pstate: field(gpu, 'performance_state'),
    sm_clock: field(clocks, 'sm_clock'),
    memory_clock: field(clocks, 'mem_clock'),
    clock_event_reasons: Object.fromEntries(reasons.map(([, tag, value]) => [tag, value])),
  };
}

const desktopNames = new Set([
  'dwm.exe',
  'explorer.exe',
  'shellexperiencehost.exe',
  'startmenuexperiencehost.exe',
  'searchhost.exe',
  'textinputhost.exe',
  'applicationframehost.exe',
  'lockapp.exe',
  'systemsettings.exe',
  'codex.exe',
  'code.exe',
  'chrome.exe',
  'msedge.exe',
  'msedgewebview2.exe',
  'windowsterminal.exe',
  'openconsole.exe',
]);
function desktopAllowed(p) {
  if (p.type !== 'C+G') return false;
  const path = p.name.toLowerCase().replaceAll('\\', '/');
  return (
    desktopNames.has(path.split('/').at(-1)) ||
    /^c:\/program files\/windowsapps\/openai\.codex_[0-9.]+_x64__2p2nqsd0c76g0\/app\/(?:chatgpt\.exe|resources\/cua_node\/bin\/node_modules\/@oai\/sky\/bin\/windows\/swift\/x64\/codex-computer-use-swift\.exe)$/.test(
      path,
    ) ||
    path === 'c:/windows/systemapps/microsoftwindows.client.cbs_cw5n1h2txyewy/crossdeviceresume.exe'
  );
}

async function sample() {
  const binary = helper();
  const [gpu, cpu] = await Promise.all([
    run('nvidia-smi', ['-q', '-x'], quiet),
    run(binary, ['--cpu'], quiet),
  ]);
  return { ...parseSnapshot(gpu.stdout), cpu: JSON.parse(cpu.stdout) };
}

async function hardware() {
  const { stdout } = await run(
    'nvidia-smi',
    ['--query-gpu=name,driver_version,memory.total', '--format=csv'],
    quiet,
  );
  return stdout.replaceAll('\r\n', '\n');
}

export function createGate(snapshotSource = sample, hardwareSource = hardware, delay = sleep) {
  let folder, record, windowed, previousCpu, activePid;
  let desktop = [];
  const persist = () => save(join(folder, 'environment.json'), record);
  async function snapshot() {
    const state = await snapshotSource();
    const cpu = state.cpu;
    if (cpu && !cpu.error) {
      cpu.busy_percent =
        previousCpu && cpu.total_ticks > previousCpu.total_ticks
          ? 100 *
            (1 - (cpu.idle_ticks - previousCpu.idle_ticks) / (cpu.total_ticks - previousCpu.total_ticks))
          : null;
      previousCpu = cpu;
    }
    return state;
  }
  function setActivePid(pid) {
    activePid = pid;
    save(join(folder, 'allowed.json'), { owner_pid: process.pid, active_pid: pid, desktop });
  }
  async function configure(path, window = false) {
    folder = path;
    windowed = window;
    previousCpu = null;
    const initial = await snapshot();
    desktop = initial.processes.filter(desktopAllowed).map((p) => [p.pid, p.name]);
    record = {
      initial,
      hardware: await hardwareSource(),
      method:
        (windowed
          ? 'Ten consecutive desktop samples: mean utilization <=30%, every sample <=45% and <=15W'
          : 'Three consecutive <=30% and <=15W desktop-idle samples') +
        '; reject unknown GPU identities, overlay and other compute; DWM/development UI remains',
      monitoring:
        'Desktop snapshots via nvidia-smi and GetSystemTimes. Paired runs also collect PDH in a separate process.',
      activities: [],
    };
    setActivePid(null);
    persist();
  }
  function competitors(state) {
    return state.processes.filter(
      (p) =>
        p.pid !== String(process.pid) &&
        p.pid !== String(activePid) &&
        (p.type === 'C' ||
          !desktop.some(([pid, name]) => p.pid === pid && p.name === name) ||
          p.name.includes('NVIDIA Overlay')),
    );
  }
  async function idle() {
    const readings = [];
    let consecutive = 0;
    function fail(reason, message) {
      record.failure = { reason, readings };
      persist();
      throw new Error(message);
    }
    for (let i = 0; i < 30; i++) {
      const state = await snapshot();
      readings.push(state);
      if (competitors(state).length) fail('competing process', 'Competing GPU process');
      consecutive = state.utilization <= 30 && Number.parseFloat(state.power) <= 15 ? consecutive + 1 : 0;
      if (windowed) {
        const recent = readings.slice(-10);
        if (
          recent.length === 10 &&
          recent.reduce((a, s) => a + s.utilization, 0) <= 300 &&
          recent.every((s) => s.utilization >= 0 && s.utilization <= 45 && Number.parseFloat(s.power) <= 15)
        )
          return readings;
      } else if (consecutive === 3) return readings;
      await delay(1000);
    }
    fail('idle gate', 'GPU did not settle');
  }
  return { configure, setActivePid, snapshot, competitors, idle };
}
export const gate = createGate();

const failure = 'Monitor failed cooperative shutdown; timing rejected';
const exists = fs.existsSync;
const touch = (path) => fs.writeFileSync(path, '', { flag: 'wx' });

// The writer flushes one line at a time. Ignore incomplete startup rows.
// During shutdown only read the footer, even for an hour-long capture.
function startupRows(path) {
  return read(path)
    .split('\n')
    .slice(0, -1)
    .filter(Boolean)
    .map((line) => JSON.parse(line));
}
function footer(path) {
  const file = fs.openSync(path, 'r');
  try {
    const start = Math.max(0, fs.fstatSync(file).size - 4096),
      tail = Buffer.alloc(4096);
    const length = fs.readSync(file, tail, 0, tail.length, start);
    const text = tail.toString('utf8', 0, length);
    if (!text.endsWith('\n')) return null;
    return JSON.parse(text.trimEnd().split('\n').at(-1));
  } finally {
    fs.closeSync(file);
  }
}
function collector(command, trace, log) {
  const out = fs.openSync(trace, 'wx');
  try {
    const err = fs.openSync(log, 'wx');
    try {
      return spawn(command[0], command.slice(1), { windowsHide: true, stdio: ['ignore', out, err] });
    } finally {
      fs.closeSync(err);
    }
  } finally {
    fs.closeSync(out);
  }
}

export async function capture(path) {
  check(EXE, 'PDH capture requires Windows');
  const dir = resolve(path);
  const trace = join(dir, 'gpu-pdh.jsonl'),
    request = join(dir, 'gpu-pdh.stop');
  const manifest = join(dir, 'gpu-monitor.json'),
    log = join(dir, 'gpu-monitor.log');
  check(![trace, request, manifest, log].some(exists), 'Refusing to overwrite monitor evidence');
  const bin = helper();
  const identity = JSON.parse((await run(bin, ['--identity'], quiet)).stdout);
  identity.note = 'Adapter identity only. Match the LUID within the same boot and retain node masks.';
  const adapter = identity.devices.find((d) => d.ordinal === 0);
  check(
    adapter && /^luid_0x[\da-f]{8}_0x[\da-f]{8}$/.test(adapter.counter_luid),
    'Missing CUDA adapter identity',
  );
  check(adapter.device_node_mask === 1, 'Multi-node adapter attribution is not implemented');
  const command = [bin, '--capture', adapter.counter_luid, request];
  const data = { accepted_benchmark: false, identity, adapter, command, errors: [], ready: false };
  touch(manifest);
  let worker, done, spawnError, stopping;
  function checkAlive() {
    if (spawnError) throw spawnError;
    check(
      worker && worker.exitCode === null && worker.signalCode === null,
      'Monitor exited during workload (exit ' + (worker?.exitCode ?? worker?.signalCode) + ')',
    );
  }
  async function shutdown(error) {
    if (error) data.errors.push(error.message || String(error));
    try {
      if (worker?.pid) {
        // Bracket even a workload whose final output immediately precedes exit.
        if (data.ready && worker.exitCode === null && !worker.signalCode) await sleep(2000);
        if (exists(request)) data.errors.push('Unexpected monitor stop request');
        else touch(request);
        const timeout = sleep(15000, true, { ref: false });
        if (await Promise.race([done.then(() => false), timeout])) {
          worker.kill();
          data.forced_termination = true;
        }
        data.exit_code = await done;
        const end = footer(trace);
        data.successful_stop =
          end?.kind === 'end' &&
          end.requested_stop === true &&
          end.failed === false &&
          data.exit_code === 0 &&
          !data.forced_termination;
      }
    } catch (e) {
      data.errors.push(e.message);
      if (worker?.pid && worker.exitCode === null && !worker.signalCode) {
        worker.kill();
        data.forced_termination = true;
        data.exit_code = await done;
      }
    }
    if (!data.successful_stop) data.errors.push(failure);
    save(manifest, data);
    if (!error && data.errors.length) throw new Error(data.errors.join('; '));
    return data;
  }
  function stop(error) {
    return (stopping ??= shutdown(error));
  }
  try {
    worker = collector(command, trace, log);
    worker.on('error', (e) => {
      spawnError = e;
    });
    done = new Promise((resolve) => worker.once('close', (code) => resolve(code)));
    data.process_id = worker.pid;
    const deadline = performance.now() + 20000;
    for (;;) {
      checkAlive();
      const rows = startupRows(trace);
      const error = rows.find((r) => r.kind === 'error');
      check(!error, 'Monitor initialization failed: ' + error?.message);
      if (rows.filter((r) => r.kind === 'sample').length >= 2) {
        check(
          rows[0].kind === 'header' &&
            rows[0].provider === 'PDH wildcard array' &&
            rows[0].adapter_luid === adapter.counter_luid,
          'Monitor adapter identity mismatch',
        );
        data.ready = true;
        save(manifest, data);
        return Object.assign(data, { checkAlive, stop });
      }
      check(performance.now() < deadline, 'Monitor readiness timeout');
      await sleep(100);
    }
  } catch (error) {
    await stop(error);
    throw error;
  }
}
