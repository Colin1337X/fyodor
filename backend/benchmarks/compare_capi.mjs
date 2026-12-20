// Run the independent llama_capi_bench.c harness and native Fyodor serially
// in both orders, with identical token IDs and F32 KV. Requires Node.js 22+.
import { spawnSync } from 'node:child_process';
import { mkdirSync, statSync, writeFileSync } from 'node:fs';
import { arch, release, type } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { check, cli, digest, options, save, utc } from '../../scripts/bench_common.mjs';

function gpu(run) {
  const result = run('nvidia-smi', [
    '--query-gpu=name,driver_version,utilization.gpu,memory.used,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu',
    '--format=csv,noheader',
  ], { timeout: 5000, windowsHide: true });
  return result.status === 0 ? result.stdout.toString().trim() : null;
}

function validate(result, log, upstream, args) {
  check(result.kv_type === 'f32' && result.backend === 'cuda', 'Backend or KV precision mismatch');
  if (upstream) {
    const offload = /offloaded (\d+)\/(\d+) layers to GPU/.exec(log);
    check(offload && Number(offload[1]) > 0 && offload[1] === offload[2],
      'Upstream full GPU offload not confirmed');
    check(result.batch === args.batch && result.threads === args.threads &&
      result.requested_context === Math.max(args.prompt, args.context + args.generate) &&
      result.flash_attention === false, 'Upstream settings mismatch');
  } else {
    check(result.execution === 'resident', 'Fyodor left the resident path');
  }
  check(result.warmup === args.warmup && result.repetitions === args.repetitions,
    'Warmup or repetition count mismatch');
  const expected = [];
  if (args.prompt) expected.push(['pp' + args.prompt, args.prompt, 0]);
  if (args.generate) expected.push(['tg' + args.generate, args.generate, args.context]);
  check(Array.isArray(result.results) && result.results.length === expected.length,
    'Missing or unexpected workload');
  return expected.map(([test, tokens, prefix], i) => {
    const row = result.results[i];
    check(row.test === test && row.tokens === tokens && row.prefix_tokens === prefix,
      'Workload mismatch for ' + test);
    check(Number.isFinite(row.tokens_per_second) && row.tokens_per_second > 0 &&
      Number.isFinite(row.stddev) && row.stddev >= 0, 'Invalid measurements for ' + test);
    return [test, row.tokens_per_second, row.stddev];
  });
}

export function compare(argv, run = spawnSync) {
  const args = options(argv, ['fyodor', 'llama_capi', 'llama_commit', 'model', 'output'], {
    before: null, repetitions: 9, warmup: 3, threads: 6, batch: 512, prompt: 512, generate: 128, context: 0,
  });
  check(args.repetitions >= 1 && args.repetitions <= 1000 && args.warmup >= 0 && args.warmup <= 1000 &&
    args.threads > 0 && args.batch > 0 && Math.min(args.prompt, args.generate, args.context) >= 0 &&
    args.prompt + args.generate > 0 &&
    Math.max(args.prompt, args.generate, args.context, args.threads, args.batch) <= 1048576,
    'Invalid workload size');
  const out = resolve(args.output);
  mkdirSync(dirname(out), { recursive: true });
  mkdirSync(out); // Refuse to overwrite evidence from a previous run.
  const env = {
    ...process.env, NYA_CPU_THREADS: String(args.threads), NYA_KV_TYPE: 'f32',
    NYA_CUDA_BATCH: String(args.batch), NYA_CPU_BATCH: String(args.batch),
  };
  const common = ['-m', resolve(args.model), '-b', 'cuda', '-p', args.prompt,
    '-n', args.generate, '--context', args.context, '-r', args.repetitions,
    '--warmup', args.warmup, '--json'].map(String);
  const engines = [['fyodor', args.fyodor], ['llama-capi', args.llama_capi]];
  if (args.before) engines.unshift(['before', args.before]);
  const metadata = {
    machine: [type(), release(), arch()].join('-'),
    model_sha256: digest(args.model),
    llama_commit: args.llama_commit,
    harness_sha256: digest(join(import.meta.dirname, 'llama_capi_bench.c')),
    environment: Object.fromEntries(Object.entries(env).filter(([k]) => /^(NYA_|GGML_|CUDA_)/.test(k))),
    dependency_sha256: {},
    caveats: [
      'Both engines use F32 KV, identical deterministic token IDs and warmup workloads.',
      'Timing excludes tokenization, sampling, model loading and prefix preparation.',
      'Prefill returns final-position logits. Decode returns host logits at every token.',
      'llama.cpp may round cache capacity to its allocator alignment. See allocated_context.',
      'Numerical implementations and intermediate precision remain engine-specific.',
      'Whole-device telemetry includes other applications. Contention is not isolated.',
      'This comparison uses the upstream C API harness. The official llama-bench executable is separate.',
    ],
    runs: [],
  };
  const dependencies = [env.NYA_CUDA_CUTLASS_LIBRARY, env.NYA_CUDA_BLAS_LIBRARY,
    ...['llama.dll', 'ggml-base.dll', 'ggml-cuda.dll'].map(name => join(dirname(args.llama_capi), name))];
  for (const file of dependencies) {
    if (file && statSync(file, { throwIfNoEntry: false })?.isFile()) {
      metadata.dependency_sha256[resolve(file)] = digest(file);
    }
  }
  for (const [phase, order] of [['a', engines], ['b', engines.toReversed()]]) {
    for (const [engine, binary] of order) {
      const name = engine + '-' + phase;
      const upstream = engine === 'llama-capi';
      const command = [resolve(binary), ...common];
      if (upstream) command.push('--batch', String(args.batch), '--threads', String(args.threads));
      const record = {
        name, command, binary_sha256: digest(binary), timestamp_utc: utc(), gpu_before: gpu(run),
      };
      const p = run(command[0], command.slice(1), { env, windowsHide: true, maxBuffer: 128 << 20 });
      record.exit_code = p.status;
      record.gpu_after = gpu(run);
      // Preserve the exact bytes, including partial output from a failed run.
      writeFileSync(join(out, name + '.json'), p.stdout ?? '', { flag: 'wx' });
      writeFileSync(join(out, name + '.log'), p.stderr ?? p.error?.message ?? '', { flag: 'wx' });
      metadata.runs.push(record);
      save(join(out, 'metadata.json'), metadata);
      if (p.error) throw p.error;
      check(p.status === 0, name + ' failed. Inspect ' + name + '.log');
      const summary = validate(JSON.parse(p.stdout), p.stderr.toString(), upstream, args);
      console.log(name, summary);
    }
  }
}

cli(import.meta, compare);
