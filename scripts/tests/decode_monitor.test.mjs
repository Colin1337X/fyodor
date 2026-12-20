import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { capture, createGate, parseSnapshot } from '../decode_monitor.mjs';

function workspace(t) {
  const dir = mkdtempSync(join(tmpdir(), 'fyodor monitor ü-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return { dir, read: (name) => JSON.parse(readFileSync(join(dir, name), 'utf8')) };
}

test('NVIDIA snapshot uses GPU 0 readings and process identities from every GPU', () => {
  const xml = String.raw`<nvidia_smi_log>
    <gpu id="0">
      <utilization><gpu_util>8 %</gpu_util></utilization>
      <gpu_power_readings><power_draw>25.00 W</power_draw><instant_power_draw>14.85 W</instant_power_draw></gpu_power_readings>
      <fb_memory_usage><used>521 MiB</used></fb_memory_usage>
      <clocks_event_reasons><thermal>Not Active</thermal></clocks_event_reasons>
      <clocks><sm_clock>1211 MHz</sm_clock></clocks>
    </gpu>
    <gpu id="1">
      <utilization><gpu_util>74 %</gpu_util></utilization>
      <process_info><pid>724</pid><type>C+G</type><process_name>C:\A&amp;B\G&#x50;U.exe</process_name></process_info>
    </gpu>
  </nvidia_smi_log>`;
  const state = parseSnapshot(xml);
  assert.equal(state.utilization, 8);
  assert.equal(state.memory, '521 MiB');
  assert.equal(state.sm_clock, '1211 MHz');
  assert.equal(state.power, '14.85 W');
  assert.deepEqual(state.clock_event_reasons, { thermal: 'Not Active' });
  assert.deepEqual(state.processes, [{ pid: '724', type: 'C+G', name: 'C:\\A&B\\GPU.exe' }]);
  assert.throws(() => parseSnapshot(xml.replace('8 %', 'N/A')), /utilization/);
  assert.throws(() => parseSnapshot(xml.replace('14.85 W', 'N/A')), /power/);
  assert.throws(() => parseSnapshot(xml.replace('<pid>724</pid>', '')), /identity/);
  assert.throws(() => parseSnapshot(xml.slice(0, -5)), /Incomplete/);
});

function simulation(t, sample) {
  const { dir, read } = workspace(t);
  let i = 0;
  const gate = createGate(
    () => ({
      processes: [],
      utilization: 30,
      power: '15.00 W',
      cpu: { total_ticks: 100 * i, idle_ticks: 75 * i },
      ...sample(i++),
    }),
    () => 'fixture',
    () => {},
  );
  return { dir, read, gate };
}

test('GPU gate resets on power or utilization spikes, records CPU deltas and times out', async (t) => {
  const { dir, read, gate } = simulation(t, (i) =>
    i === 2 ? { power: '15.01 W' } : i === 5 || i > 8 ? { utilization: 31 } : {},
  );
  await gate.configure(dir);
  const samples = await gate.idle();
  assert.equal(samples.length, 8);
  assert.equal(read('environment.json').initial.cpu.busy_percent, null);
  assert.ok(samples.every((s) => s.cpu.busy_percent === 25));
  await assert.rejects(gate.idle(), /did not settle/);
  const failure = read('environment.json').failure;
  assert.equal(failure.reason, 'idle gate');
  assert.equal(failure.readings.length, 30);
});

test('windowed gate requires ten qualifying samples with the rolling mean at or below 30%', async (t) => {
  const { dir, gate } = simulation(t, (i) => ({
    utilization: i === 1 ? 46 : i === 2 || i === 3 ? 45 : i === 4 ? 15 : 30,
  }));
  await gate.configure(dir, true);
  assert.equal((await gate.idle()).length, 12);
});

test('GPU gate pins allowed desktop identities and rejects unrelated compute, overlays and PID reuse', async (t) => {
  const pid = String(process.pid + 1);
  const ui = { pid, type: 'C+G', name: 'C:\\Windows\\dwm.exe' };
  const other = { pid: String(process.pid + 2), type: 'C+G', name: 'C:\\Games\\game.exe' };
  const overlay = { pid: String(process.pid + 3), type: 'C+G', name: 'C:\\NVIDIA Overlay\\chrome.exe' };
  const { dir, read, gate } = simulation(t, () => ({ processes: [ui, other, overlay] }));
  await gate.configure(dir);
  const compute = { ...ui, type: 'C' },
    reused = { ...ui, name: 'C:\\chrome.exe' };
  const changed = { processes: [ui, other, overlay, compute, reused] };
  assert.deepEqual(gate.competitors(changed), [other, overlay, compute, reused]);
  gate.setActivePid(Number(other.pid));
  assert.equal(read('allowed.json').active_pid, Number(other.pid));
  assert.deepEqual(gate.competitors(changed), [overlay, compute, reused]);
  gate.setActivePid(null);
  await assert.rejects(gate.idle(), /Competing GPU process/);
  assert.equal(read('environment.json').failure.reason, 'competing process');
});

// Opt in to read Windows performance counters on a CUDA desktop. No model or workload is launched.
test(
  'live PDH samples bracket Node QPC and stop cleanly after workload errors',
  {
    skip: process.env.FYODOR_TEST_DECODE_CAPTURE !== '1' || process.platform !== 'win32',
  },
  async (t) => {
    const { dir, read } = workspace(t);
    const observer = await capture(dir);
    let now;
    try {
      observer.checkAlive();
      now = Number(process.hrtime.bigint()) / 1e9;
    } finally {
      await observer.stop(new Error('injected failure'));
    }
    const data = read('gpu-monitor.json');
    assert.equal(data.successful_stop, true);
    assert.deepEqual(data.errors, ['injected failure']);
    const rows = readFileSync(join(dir, 'gpu-pdh.jsonl'), 'utf8')
      .trim()
      .split('\n')
      .map((line) => JSON.parse(line));
    const samples = rows.filter((row) => row.kind === 'sample');
    assert.ok(samples[1].qpc_observed_seconds <= now && samples.at(-1).qpc_observed_seconds > now);
    assert.ok(
      samples.every(
        (row) =>
          row.target_counters.length > 0 &&
          row.target_counters.every((counter) => counter.instance.includes(data.adapter.counter_luid)),
      ),
    );
    await assert.rejects(capture(dir), /overwrite monitor evidence/);
  },
);
