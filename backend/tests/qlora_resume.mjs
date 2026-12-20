// Native packed Gemma training must resume exactly after one step on CUDA.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { integer, numeric, readSteps } from '../../scripts/training_metrics.mjs';

// MT19937's single-word init_by_array and little-endian output keep every
// Q4_0 code byte identical to the original Random(42).getrandbits fixture.
function seededWords(seed) {
  const state = new Uint32Array(624);
  const mix = (value, factor) => Math.imul(value ^ (value >>> 30), factor);
  state[0] = 19650218;
  for (let i = 1; i < state.length; i++) state[i] = mix(state[i - 1], 1812433253) + i;
  let i = 1;
  for (const [count, factor] of [[624, 1664525], [623, 1566083941]]) {
    for (let j = 0; j < count; j++) {
      state[i] = (state[i] ^ mix(state[i - 1], factor)) + (count === 624 ? seed : -i);
      if (++i === 624) {
        state[0] = state[623];
        i = 1;
      }
    }
  }
  state[0] = 0x80000000;
  i = 0;
  return () => {
    const next = (i + 1) % 624;
    const pair = (state[i] & 0x80000000) | (state[next] & 0x7fffffff);
    state[i] = state[(i + 397) % 624] ^ (pair >>> 1) ^ (pair & 1 ? 0x9908b0df : 0);
    let word = state[i];
    i = next;
    word ^= word >>> 11;
    word ^= (word << 7) & 0x9d2c5680;
    word ^= (word << 15) & 0xefc60000;
    return (word ^ (word >>> 18)) >>> 0;
  };
}

function u32(n) {
  const out = Buffer.alloc(4);
  out.writeUInt32LE(n);
  return out;
}

function u64(n) {
  const out = Buffer.alloc(8);
  out.writeBigUInt64LE(BigInt(n));
  return out;
}

const string = s => Buffer.concat([u64(s.length), Buffer.from(s, 'ascii')]);
const padding = size => Buffer.alloc((32 - size % 32) % 32);

// Expand the tiny GGUF from test_architectures.c to complete Q4_0 blocks.
// Keep the tokenizer, alternating attention, shared KV and softcap. Removing
// output.weight exercises training through the tied embedding matrix.
export function packedGemma(source) {
  const src = readFileSync(source);
  assert.equal(src.toString('ascii', 0, 4), 'GGUF');
  assert.equal(src.readUInt32LE(4), 3);
  const count = Number(src.readBigUInt64LE(8));
  let pos = src.indexOf(string('token_embd.weight'));
  assert(pos > 0, 'Missing Gemma tensor directory');
  const header = src.subarray(0, pos);
  function uintField(key) {
    const marker = Buffer.concat([string(key), u32(4)]);
    const offset = header.indexOf(marker);
    assert(offset >= 0, 'Missing ' + key);
    return offset + marker.length;
  }
  for (const field of ['embedding_length', 'feed_forward_length', 'attention.key_length',
    'attention.value_length', 'attention.key_length_swa', 'attention.value_length_swa',
    'rope.dimension_count', 'rope.dimension_count_swa']) {
    const offset = uintField('gemma4.' + field);
    header.writeUInt32LE(header.readUInt32LE(offset) * 32, offset);
  }
  header.writeUInt32LE(2, uintField('general.file_type'));

  const directory = [header], data = [], word = seededWords(42);
  let omitted = 0, packedBytes = 0, matrices = 0, offset = 0;
  for (let index = 0; index < count; index++) {
    const size = Number(src.readBigUInt64LE(pos));
    const name = src.toString('ascii', pos + 8, pos + 8 + size);
    pos += 8 + size;
    const dims = src.readUInt32LE(pos);
    assert(dims === 1 || dims === 2, name);
    let cols = Number(src.readBigUInt64LE(pos + 4));
    let rows = dims === 2 ? Number(src.readBigUInt64LE(pos + 12)) : 0;
    pos += 4 + 8 * dims + 12;
    if (name === 'output.weight') {
      omitted++;
      continue;
    }
    if (cols > 1) cols *= 32;
    directory.push(string(name), u32(dims), u64(cols));
    let bytes;
    if (rows) {
      if (name !== 'token_embd.weight') rows *= 32;
      assert.equal(cols % 32, 0, name);
      directory.push(u64(rows), u32(2), u64(offset));
      bytes = Buffer.alloc(rows * (cols / 32) * 18);
      for (let i = 0; i < bytes.length; i += 18) {
        bytes.writeUInt16LE(0x2400, i); // binary16 scale of 1/64
        for (let j = 2; j < 18; j += 4) bytes.writeUInt32LE(word(), i + j);
      }
      packedBytes += bytes.length;
      matrices++;
    } else {
      directory.push(u32(0), u64(offset));
      bytes = Buffer.alloc(cols * 4).fill(u32(0x3f800000)); // F32 ones
    }
    const pad = padding(bytes.length);
    data.push(bytes, pad);
    offset += bytes.length + pad.length;
  }
  assert.equal(omitted, 1);
  assert(packedBytes > 2 ** 20 && packedBytes < 2 ** 21, 'Fixture must spill to host RAM');
  header.writeBigUInt64LE(BigInt(count - omitted), 8);
  const prefix = Buffer.concat(directory);
  const base = Buffer.concat([prefix, padding(prefix.length), ...data]);
  return { base, packedBytes, factors: 2 * (matrices - 1) };
}

function run(trainer, cwd, args) {
  const child = spawnSync(trainer, args, { cwd, encoding: 'utf8', timeout: 90_000, windowsHide: true });
  if (child.error) throw child.error;
  assert.equal(child.status, 0, args.join(' ') + ' failed\n' + child.stdout + '\n' + child.stderr);
  return child.stdout;
}

function exercise(trainer, folder, mode, { packedBytes, factors }) {
  const recompute = mode === 'dpo';
  const data = join(folder, mode + '.tsv');
  writeFileSync(data, recompute ? 'abb\taaab\tbbba\nbaaa\tbaa\taabb\n' : 'abb\taaab\nbaaa\tbaa\n');

  function train(label, steps, resume) {
    const prefix = join(folder, mode + '-' + label);
    const adapter = prefix + '.gguf', checkpoint = prefix + '.ckpt', metrics = prefix + '.csv';
    const log = run(trainer, folder, [
      '--backend', 'native', '--compute', 'cuda', '--qlora', '--base', 'base.gguf',
      '--mode', mode, '--data', data, '--context', '16', '--threads', '1', '--seed', '43',
      '--lr', '0.002', '--rank', '2', '--memory-mib', '32', '--device-memory-mib', '64',
      '--qlora-gpu-mib', '1', '--qlora-cpu-mib', '1', '--qlora-recompute', recompute ? 'on' : 'off',
      '--steps', String(steps), '--output', adapter, '--checkpoint', checkpoint, '--metrics', metrics,
      ...(resume ? ['--resume', resume] : []),
    ]);
    const summary = log.split(/\r?\n/).find(line => line.startsWith('qlora_final='));
    assert(summary, 'Missing qlora_final in ' + log);
    const stats = JSON.parse(summary.slice('qlora_final='.length));
    const host = integer(stats.frozen_host_bytes, 'host bytes');
    const gpu = integer(stats.frozen_device_bytes, 'device bytes');
    assert(host <= 2 ** 20 && gpu <= 2 ** 20 && host + gpu === packedBytes, summary);
    assert(stats.frozen_streamed_bytes >= host && stats.frozen_gemms > 0, summary);
    assert.equal(stats.adapter_tensors, factors);
    assert.equal(stats.recompute, recompute);

    const rows = readSteps(metrics);
    assert.equal(rows.length, steps);
    rows.forEach((row, i) => {
      assert.equal(integer(row.step, 'step'), (resume ? 2 : 1) + i);
      assert.equal(row.compute, 'cuda');
      assert.equal(row.timing_source, 'cuda_events');
      assert(integer(row.device_peak_bytes, 'peak') <= integer(row.device_capacity_bytes, 'capacity'));
      assert(numeric(row.gradient_norm, 'gradient norm') > 0);
      const loss = numeric(row.loss, 'loss');
      if (mode === 'dpo' && !resume && i === 0) {
        assert(Math.abs(loss - Math.log(2)) < 1e-5, 'Incorrect initial DPO reference');
      }
    });
    const blob = readFileSync(adapter);
    assert.equal(blob.toString('ascii', 0, 4), 'GGUF');
    assert.equal(blob.readUInt32LE(4), 3);
    assert.equal(blob.readBigUInt64LE(8), BigInt(factors));
    assert(blob.includes('adapter.type') && blob.includes('gemma4'), 'Expected a Gemma LoRA adapter');
    return { blob, checkpoint };
  }

  const full = train('full', 2), first = train('first', 1), resumed = train('resumed', 1, first.checkpoint);
  assert(!first.blob.equals(resumed.blob), mode + ' second step did not update the adapter');
  assert(full.blob.equals(resumed.blob), mode + ' resumed GGUF differs from uninterrupted training');
  assert(readFileSync(full.checkpoint).equals(readFileSync(resumed.checkpoint)),
    mode + ' resumed weights or optimizer state differ from uninterrupted training');
  console.log(mode + ' resumed QLoRA adapter and checkpoint matched after two steps');
}

function main(trainer, source) {
  const folder = mkdtempSync(join(tmpdir(), 'fyodor-qlora-'));
  try {
    const caps = JSON.parse(run(trainer, folder, ['--capabilities']));
    assert.equal(typeof caps.qlora, 'boolean');
    if (!caps.qlora) {
      console.log('Native CUDA QLoRA unavailable');
      return 77;
    }
    const fixture = packedGemma(source);
    const path = join(folder, 'base.gguf');
    writeFileSync(path, fixture.base);
    for (const mode of ['sft', 'dpo']) exercise(trainer, folder, mode, fixture);
    assert(readFileSync(path).equals(fixture.base), 'Frozen GGUF changed');
    return 0;
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  assert.equal(process.argv.length, 4, 'Usage: node qlora_resume.mjs TRAINER TINY_GEMMA');
  process.exitCode = main(resolve(process.argv[2]), resolve(process.argv[3]));
}
