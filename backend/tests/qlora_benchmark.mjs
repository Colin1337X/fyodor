// Verify a native Gemma 4 31B adapter against its matching NYARUN checkpoint.
import { closeSync, fstatSync, openSync, readFileSync, readSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import {
  check, integer, main, measured, numeric, readJson, readSteps, sha256,
} from '../../scripts/training_metrics.mjs';

const MiB = 2 ** 20;
const CHUNK = 4 * MiB;
const align32 = size => Math.ceil(size / 32) * 32;
const utf8 = new TextDecoder('utf8', { fatal: true });

// Each file has one fixed buffer. A returned slice stays valid until the next
// read from that file. Chunking also bounds memory for high-rank projections.
class Reader {
  constructor(fd, path) {
    this.fd = fd;
    this.path = path;
    this.size = fstatSync(fd).size;
    this.position = 0;
    this.buffer = Buffer.allocUnsafe(2 * CHUNK);
    this.cursor = 0;
    this.end = 0;
  }

  read(size) {
    if (this.end - this.cursor < size) {
      const remaining = this.end - this.cursor;
      this.buffer.copyWithin(0, this.cursor, this.end);
      this.cursor = 0;
      this.end = remaining;
      while (this.end < size) {
        const count = readSync(this.fd, this.buffer, this.end, this.buffer.length - this.end, null);
        check(count > 0, 'Truncated file ' + this.path);
        this.end += count;
      }
    }
    this.position += size;
    this.cursor += size;
    return this.buffer.subarray(this.cursor - size, this.cursor);
  }

  u32() { return this.read(4).readUInt32LE(); }
  f32() { return this.read(4).readFloatLE(); }
  u64() {
    const n = this.read(8).readBigUInt64LE();
    check(n <= BigInt(Number.MAX_SAFE_INTEGER), 'Out-of-range length or index in ' + this.path);
    return Number(n);
  }
  string() {
    const size = this.u64();
    check(size < 1024, 'Unreasonable adapter string');
    return utf8.decode(this.read(size));
  }
}

function withReader(path, run) {
  const fd = openSync(path, 'r');
  try {
    return run(new Reader(fd, path));
  } finally {
    closeSync(fd);
  }
}

// Tied-output Gemma 4 31B has 60 blocks. Global attention reuses K as V.
function projections(rank) {
  const expected = new Map();
  for (let i = 0; i < 60; ++i) {
    const local = (i + 1) % 6 !== 0;
    const q = local ? 8192 : 16384, kv = local ? 4096 : 2048;
    const shapes = {
      attn_q: [q, 5376], attn_k: [kv, 5376], attn_output: [5376, q],
      ffn_up: [21504, 5376], ffn_gate: [21504, 5376], ffn_down: [5376, 21504],
    };
    if (local) shapes.attn_v = [kv, 5376];
    for (const [op, [rows, cols]] of Object.entries(shapes)) {
      const prefix = 'blk.' + i + '.' + op + '.weight.lora_';
      expected.set(prefix + 'a', [rank, cols]);
      expected.set(prefix + 'b', [rows, rank]);
    }
  }
  return expected;
}

function readDirectory(gguf, rank) {
  check(rank >= 1 && rank <= 256, 'Invalid rank');
  const shapes = projections(rank);
  const meta = new Map([
    ['general.type', 'adapter'], ['general.architecture', 'gemma4'],
    ['adapter.type', 'lora'], ['adapter.lora.alpha', rank * 2],
  ]);
  check(gguf.read(4).toString('latin1') === 'GGUF' && gguf.u32() === 3 &&
    gguf.u64() === shapes.size && gguf.u64() === meta.size, 'Unexpected Gemma adapter header');
  while (meta.size) {
    const key = gguf.string(), kind = gguf.u32();
    check(kind === 6 || kind === 8, 'Invalid metadata type at ' + key);
    const value = kind === 8 ? gguf.string() : gguf.f32();
    check(value === meta.get(key), 'Invalid adapter metadata at ' + key);
    meta.delete(key);
  }
  const tensors = [];
  let end = 0, parameters = 0;
  while (shapes.size) {
    const key = gguf.string(), dims = gguf.u32(), cols = gguf.u64(), rows = gguf.u64();
    const kind = gguf.u32(), offset = gguf.u64();
    const expected = shapes.get(key);
    check(dims === 2 && kind === 0 && offset === end, 'Invalid directory entry at ' + key);
    check(expected && expected[0] === rows && expected[1] === cols, 'Wrong Gemma projection ' + key);
    shapes.delete(key);
    tensors.push({ key, rows, cols, offset });
    parameters += rows * cols;
    end = align32(offset + 4 * rows * cols);
  }
  const start = align32(gguf.position);
  check(start + end === gguf.size, 'Wrong adapter length');
  return { start, tensors, parameters };
}

// NYARUN wraps NYATRN. Each parameter stores the shape, weights, gradients,
// moment and variance. Native resume separately checks the trailing FNV value.
function verifyCheckpoint(ckpt, gguf, directory) {
  check(ckpt.read(8).toString('latin1') === 'NYARUN\x01\0', 'Unexpected native run header');
  const identity = ckpt.read(8).readBigUInt64LE().toString(16).padStart(16, '0');
  check(ckpt.read(8).toString('latin1') === 'NYATRN\x01\0' &&
    ckpt.u64() === directory.tensors.length, 'Unexpected native checkpoint header');
  const step = ckpt.u64();
  const optimizer = Array.from({ length: 6 }, () => ckpt.f32());
  const [lr, beta1, beta2, eps, decay, clip] = optimizer;
  check(optimizer.every(Number.isFinite) && lr > 0 && beta1 >= 0 && beta1 < 1 &&
    beta2 >= 0 && beta2 < 1 && eps > 0 && decay >= 0 && clip >= 0, 'Invalid checkpoint optimizer settings');

  let trained = 0;
  for (const { key, rows, cols, offset } of directory.tensors) {
    check(ckpt.u64() === rows && ckpt.u64() === cols, 'Wrong checkpoint shape at ' + key);
    gguf.read(directory.start + offset - gguf.position); // alignment padding
    for (const field of ['weights', 'gradient', 'moment', 'variance']) {
      let nonzero = false;
      for (let left = 4 * rows * cols; left > 0; left -= CHUNK) {
        const data = ckpt.read(Math.min(left, CHUNK));
        if (field === 'weights') {
          check(data.equals(gguf.read(data.length)), 'Export mismatch at ' + key);
        }
        for (let pos = 0; pos < data.length; pos += 4) {
          const x = data.readFloatLE(pos);
          if (!Number.isFinite(x) || (field === 'variance' && x < 0)) {
            throw new Error('Invalid ' + field + ' at ' + key);
          }
          if (x !== 0) nonzero = true;
        }
      }
      if (field === 'weights' && key.endsWith('.lora_b')) {
        check(nonzero, 'Unchanged adapter ' + key);
        ++trained;
      }
    }
  }
  ckpt.read(8);
  check(ckpt.position === ckpt.size, 'Trailing checkpoint data');
  check(trained === 410, 'Missing Gemma projections');
  return {
    learning_rate: lr, step, checkpoint_identity: identity,
    verified_nonzero_b: trained, verified_gguf_tensors: directory.tensors.length,
    adapter_bytes: gguf.size, checkpoint_bytes: ckpt.size,
  };
}

function close(a, b, tolerance = 1e-9) {
  return Number.isFinite(a) && Number.isFinite(b) &&
    Math.abs(a - b) <= tolerance * Math.max(Math.abs(a), Math.abs(b));
}

function verifySteps(rows, result, deviceMiB) {
  check(rows.length === result.step_count && Number.isInteger(result.warmup) &&
    result.warmup >= 0 && result.warmup < rows.length, 'Invalid step count or warmup');
  for (const row of rows) {
    const peak = integer(row.device_peak_bytes, 'device peak');
    const capacity = integer(row.device_capacity_bytes, 'device capacity');
    check(row.compute === 'cuda' && row.timing_source === 'cuda_events' &&
      peak <= capacity && capacity <= deviceMiB * MiB &&
      numeric(row.gradient_norm, 'gradient norm') > 0 && numeric(row.step_ms, 'step time') > 0,
      'Invalid step ' + row.step);
    numeric(row.loss, 'loss');
  }
  const { ms, tokens, units } = measured(rows, result.warmup);
  const duration = ms / 1000;
  check(tokens === result.tokens && units === result.units && close(duration, result.measured_seconds) &&
    close(tokens / duration, result.training_tokens_per_second) &&
    close(units / duration, result.units_per_second), 'Wrong training throughput');
  check(Number.isFinite(result.eval_before) &&
    close(numeric(rows.at(-1).validation_loss, 'validation loss'), result.eval_after) &&
    close(Number(rows.at(-1).loss), result.last_loss) &&
    close(Number(rows[0].loss), result.initial_loss), 'Loss evidence mismatch');
}

function telemetry(path) {
  let first, peak = 0;
  for (const line of readFileSync(path, 'utf8').split(/\r?\n/).slice(1)) {
    const row = line.split(/,(?=(?:[^"]*"[^"]*")*[^"]*$)/)
      .map(s => s.trim().replace(/^"(.*)"$/, '$1').replaceAll('""', '"').trim());
    if (row.length !== 8 || !/^\d+$/.test(row[3])) continue;
    first ??= row;
    peak = Math.max(peak, integer(row[3], 'GPU memory used', 0));
  }
  check(first, 'Missing GPU telemetry');
  return {
    gpu: first[1], driver: first[2], gpu_total_mib: integer(first[4], 'GPU total memory'),
    peak_whole_gpu_mib: peak,
  };
}

function verify(folder) {
  const path = name => join(folder, name);
  const result = readJson(path('result.json'));
  const stats = result.offload;
  const command = readJson(path('command.json'));
  check(Array.isArray(command), 'Invalid command record');
  function arg(name) {
    const index = command.indexOf('--' + name);
    check(index >= 0 && index + 1 < command.length, 'Missing --' + name);
    return command[index + 1];
  }
  const rank = integer(arg('rank'), 'rank');
  const context = integer(arg('context'), 'context');
  const gpu = integer(arg('qlora-gpu-mib'), 'GPU budget');
  const cpu = integer(arg('qlora-cpu-mib'), 'CPU budget');
  check(result.backend === 'native' && command.includes('--qlora') &&
    (!command.includes('--backend') || arg('backend') === 'native') && arg('compute') === 'cuda',
    'Expected native CUDA QLoRA');
  check(arg('mode') === (result.job === 'resume' ? 'sft' : result.job), 'Wrong objective');
  check(['on', 'off'].includes(arg('qlora-recompute')) &&
    stats.recompute === (arg('qlora-recompute') === 'on') && stats.max_tokens > 0 &&
    stats.max_tokens <= context, 'Unexpected graph configuration');
  const rows = readSteps(path('steps.csv'));
  verifySteps(rows, result, integer(arg('device-memory-mib'), 'device budget'));
  check(stats.base_sha256 === result.base_sha256 && /^[a-fA-F0-9]{64}$/.test(result.base_sha256),
    'Missing or inconsistent base hash');
  const adapter = path('adapter.gguf');
  check(sha256(adapter) === result.adapter_sha256, 'Adapter hash mismatch');
  const { learning_rate, step, checkpoint_identity, ...evidence } = withReader(adapter, gguf => {
    const directory = readDirectory(gguf, rank);
    check(stats.frozen_device_bytes > 0 && stats.frozen_device_bytes <= gpu * MiB &&
      stats.frozen_host_bytes > 0 && stats.frozen_host_bytes <= cpu * MiB &&
      stats.frozen_streamed_bytes > 0 && stats.frozen_gemms > 0 &&
      stats.adapter_tensors === directory.tensors.length &&
      stats.adapter_parameters === directory.parameters, 'Unexpected native offload or adapter statistics');
    return withReader(path('checkpoint.ckpt'), ckpt => verifyCheckpoint(ckpt, gguf, directory));
  });
  check(close(learning_rate, numeric(arg('lr'), 'learning rate'), 1e-6) &&
    rows.every((row, i) => integer(row.step, 'step') === step - rows.length + i + 1),
    'Wrong training step or learning rate');
  return {
    ...result, context, rank, learning_rate, step,
    gpu_cache_mib: gpu, cpu_cache_mib: cpu, seed: integer(arg('seed'), 'seed', 0),
    accumulation: integer(arg('accumulate'), 'accumulation'),
    train_sha256: sha256(path('train.txt')), eval_sha256: sha256(path('eval.txt')),
    recompute: stats.recompute, checkpoint_identity,
    ...telemetry(path('gpu.csv')), ...evidence,
  };
}

function verifyRelated(jobs) {
  check(new Set(jobs.map(j => j.base_sha256)).size === 1, 'Different frozen bases');
  const sft = jobs.filter(j => j.job === 'sft');
  for (const job of jobs) {
    if (job.job === 'resume' && sft.length) {
      const original = sft.find(j => j.checkpoint_identity === job.checkpoint_identity);
      check(original, 'No matching SFT checkpoint');
      check(job.step === original.step + 1 && Math.abs(job.eval_before - original.eval_after) < 1e-5 &&
        job.adapter_sha256 !== original.adapter_sha256, 'Failed SFT resume');
    }
    if (job.job === 'cpt' && job.recompute) {
      for (const other of jobs) {
        if (other.job === 'cpt' && !other.recompute &&
            ['rank', 'context', 'step', 'learning_rate'].every(k => job[k] === other[k]) &&
            job.offload.frozen_device_bytes === other.offload.frozen_device_bytes) {
          job.matches_standard_adapter = job.adapter_sha256 === other.adapter_sha256;
        }
      }
    }
  }
}

// Compare matching windows, objectives, cache requests and work counts only.
function compare(jobs, archive) {
  const keys = ['job', 'rank', 'context', 'recompute', 'step_count', 'warmup', 'tokens', 'units', 'step', 'gpu'];
  for (const job of jobs) {
    const matches = archive.filter(r => keys.every(k => r[k] === job[k]) &&
      r.offload.base_sha256 === job.base_sha256 && r.offload.gpu_limit_bytes === job.gpu_cache_mib * MiB &&
      r.offload.cpu_limit_bytes === job.cpu_cache_mib * MiB && close(r.learning_rate, job.learning_rate, 1e-6));
    check(matches.length === 1, 'Expected one comparable archived run for ' + job.job + ' at ' + job.context);
    const old = matches[0];
    const rate = old.tokens / old.measured_seconds;
    check(close(rate, old.training_tokens_per_second), 'Invalid reference timing');
    check(Number.isFinite(old.eval_after), 'Invalid reference evaluation');
    job.archive = {
      tokens_per_second: rate, eval_after: old.eval_after,
      throughput_ratio: job.training_tokens_per_second / rate,
      eval_delta: job.eval_after - old.eval_after,
    };
  }
}

main(() => {
  const { values, positionals } = parseArgs({ allowPositionals: true, options: {
    out: { type: 'string' }, compare: { type: 'string' }, help: { type: 'boolean', short: 'h' },
  } });
  const usage = 'Usage: node backend/tests/qlora_benchmark.mjs FOLDER... [--compare ARCHIVE.json] [--out REPORT.json]';
  if (values.help) return console.log(usage);
  check(positionals.length, usage);
  const jobs = positionals.map(verify);
  verifyRelated(jobs);
  if (values.compare) compare(jobs, readJson(values.compare));
  const output = JSON.stringify(jobs, (name, value) => {
    check(typeof value !== 'number' || Number.isFinite(value), 'Nonfinite result ' + name);
    return value;
  }, 2) + '\n';
  if (values.out) writeFileSync(values.out, output);
  else process.stdout.write(output);
});
