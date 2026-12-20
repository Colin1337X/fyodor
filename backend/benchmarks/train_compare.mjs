// Compare two native trainers serially, alternating which binary runs first.
import { execFileSync } from 'node:child_process';
import { closeSync, mkdirSync, openSync, statSync, unlinkSync, writeFileSync } from 'node:fs';
import { arch, cpus, platform, release } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { isDeepStrictEqual, parseArgs } from 'node:util';
import { save } from '../../scripts/bench_common.mjs';
import {
  check, integer, main, numeric, readSteps, rounded, sha256,
} from '../../scripts/training_metrics.mjs';

const help = [
  'Usage: node backend/benchmarks/train_compare.mjs --before TRAINER --after TRAINER --output NEW_DIR',
  '  [--repetitions 4] [--steps 14] [--warmup 2]',
  '  [--workload small medium long tail | --base MODEL.gguf]',
  'Compare CPU training from seed 42. A base GGUF selects rank-2 CPT at context 8.',
  'Warmup updates affect training and must match exactly, but do not count towards timing.',
].join('\n');
const dimensions = ['dimension', 'ff', 'layers', 'heads', 'kv-heads', 'context'];
const shapes = {
  small: [64, 176, 2, 4, 2, 32],
  medium: [256, 704, 2, 8, 2, 128],
  long: [128, 352, 2, 4, 2, 512],
  tail: [68, 183, 1, 2, 1, 31],
};
const phases = ['forward_ms', 'backward_ms', 'optimizer_ms', 'step_ms'];
const versions = ['before', 'after'];

function options(argv) {
  // Preserve the original --workload small tail syntax, including flags after the list.
  const args = [];
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] !== '--workload') args.push(argv[i]);
    else {
      const start = i;
      while (Object.hasOwn(shapes, argv[i + 1])) args.push('--workload', argv[++i]);
      check(i > start, 'Expected workload small, medium, long or tail');
    }
  }
  const { values } = parseArgs({
    args,
    options: {
      help: { type: 'boolean', short: 'h' },
      before: { type: 'string' },
      after: { type: 'string' },
      output: { type: 'string' },
      repetitions: { type: 'string', default: '4' },
      steps: { type: 'string', default: '14' },
      warmup: { type: 'string', default: '2' },
      workload: { type: 'string', multiple: true },
      base: { type: 'string' },
    },
  });
  if (values.help) return null;
  check(values.before && values.after && values.output, help);
  check(values.base !== '', 'Expected a base GGUF path');
  check(!values.base || !values.workload, '--workload cannot be used with --base');
  for (const key of ['steps', 'warmup', 'repetitions'])
    check(/^\d+$/.test(values[key]), 'Expected a decimal integer for ' + key);
  const repetitions = integer(values.repetitions, 'repetitions', 2);
  const steps = integer(values.steps, 'steps');
  const warmup = integer(values.warmup, 'warmup', 0);
  check(warmup < steps, 'Expected warmup < steps');
  const workloads = [...new Set(values.workload ?? Object.keys(shapes))];
  for (const name of workloads) check(Object.hasOwn(shapes, name), 'Unknown workload ' + name);
  return {
    ...values, repetitions, steps, warmup, output: resolve(values.output),
    workloads: values.base ? ['real-lora'] : workloads,
  };
}

function statistics(values) {
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  const variance = values.reduce((sum, x) => sum + (x - mean) ** 2, 0) / (values.length - 1);
  return { mean, sample_sd: Math.sqrt(variance) };
}

function metrics(path, steps, warmup) {
  const rows = readSteps(path);
  check(rows.length === steps, 'Missing per-update metrics in ' + path);
  let graphBytes = 0, tokens = 0;
  const totals = Object.fromEntries(phases.map(key => [key, 0]));
  for (const [i, row] of rows.entries()) {
    check(integer(row.step, 'step') === i + 1, 'Unexpected step in ' + path);
    check(row.compute === undefined || row.compute === 'cpu', 'Expected CPU metrics in ' + path);
    numeric(row.loss, 'loss');
    numeric(row.tokens_per_second, 'tokens_per_second');
    const count = integer(row.tokens, 'tokens');
    graphBytes = Math.max(graphBytes, integer(row.graph_bytes, 'graph_bytes', 0));
    if (i >= warmup) tokens += count;
    for (const phase of phases) {
      const ms = numeric(row[phase], phase);
      check(phase === 'step_ms' ? ms > 0 : ms >= 0, 'Invalid ' + phase + ' in ' + path);
      if (i >= warmup) totals[phase] += ms;
    }
  }
  const entry = {
    first_loss: Number(rows[0].loss), last_loss: Number(rows.at(-1).loss),
    graph_bytes: graphBytes, tokens_per_second: tokens * 1000 / totals.step_ms,
  };
  for (const phase of phases) entry[phase] = totals[phase] / (steps - warmup);
  return { entry, trajectory: rows.map(row => [row.loss, Number(row.tokens)]) };
}

function runTrainer(command, log, env) {
  const fd = openSync(log, 'wx');
  try {
    execFileSync(command[0], command.slice(1), { env, windowsHide: true, stdio: ['ignore', fd, fd] });
  } catch (error) {
    throw new Error(error.message + '\nSee ' + log);
  } finally {
    closeSync(fd);
  }
}

export function compare(argv, run = runTrainer) {
  const args = options(argv);
  if (!args) return console.log(help);
  const { output, steps, warmup, repetitions } = args;
  const env = { ...process.env, NYA_COMPUTE: 'cpu' };
  delete env.NYA_TRAIN_PROFILE;
  const executables = {};
  for (const name of versions) {
    const path = resolve(args[name]);
    executables[name] = { path, sha256: sha256(path) };
  }
  const base = args.base && resolve(args.base);
  const baseModel = base && { path: base, sha256: sha256(base, true) };
  mkdirSync(dirname(output), { recursive: true });
  mkdirSync(output);
  const corpus = join(output, 'corpus.txt');
  const text = 'The quick brown fox jumps over the lazy dog. Fyodor learns a repeated training corpus. ';
  writeFileSync(corpus, text.repeat(1000), { flag: 'wx' });
  const processors = cpus();
  const meta = {
    utc: new Date().toISOString(), platform: [platform(), release(), arch()].join('-'),
    processor: processors[0]?.model ?? arch(), logical_cpus: processors.length,
    corpus_sha256: sha256(corpus), executables, warmup_updates: warmup, steps,
    environment: Object.fromEntries(Object.entries(env).filter(([key]) => key.startsWith('NYA_'))),
    limitations: 'CPU only. No thermal isolation or peak RAM sampling. Graph bytes exclude parameters, optimizer staging and process overhead.',
    runs: [], summary: [],
  };
  if (base) meta.base_model = baseModel;
  const metadata = join(output, 'metadata.json');
  for (const workload of args.workloads) {
    let reference;
    for (let i = 0; i < repetitions; i++) {
      for (const version of i % 2 ? ['after', 'before'] : versions) {
        const name = [workload, i, version].join('-');
        const path = join(output, name);
        const model = path + '.gguf', checkpoint = path + '.ckpt', csv = path + '.csv';
        const command = [
          executables[version].path, '--data', corpus, '--output', model, '--checkpoint', checkpoint,
          '--metrics', csv, '--steps', String(steps), '--memory-mib', '512', '--seed', '42',
        ];
        if (base) command.push('--mode', 'cpt', '--base', base, '--rank', '2', '--context', '8');
        else dimensions.forEach((key, j) => command.push('--' + key, String(shapes[workload][j])));
        const start = performance.now();
        run(command, path + '.log', env);
        const elapsed = (performance.now() - start) / 1000;
        const { entry, trajectory } = metrics(csv, steps, warmup);
        check(statSync(checkpoint).size > 0, 'Empty checkpoint in ' + name);
        const modelHash = sha256(model, true), checkpointHash = sha256(checkpoint);
        const contract = [modelHash, checkpointHash, trajectory];
        check(!reference || isDeepStrictEqual(contract, reference),
          'Training trajectory or model differs in ' + name);
        reference = contract;
        meta.runs.push({
          name, workload, version, command, ...entry,
          wall_seconds_including_startup_checkpoint_export: elapsed,
          model_sha256: modelHash, checkpoint_sha256: checkpointHash,
        });
        save(metadata, meta);
        // Retain failed trials for inspection. Release only verified outputs of this fresh run.
        unlinkSync(model);
        unlinkSync(checkpoint);
        console.log(name, rounded(entry.tokens_per_second, 2));
      }
    }
    for (const version of versions) {
      const runs = meta.runs.filter(row => row.workload === workload && row.version === version);
      const summary = { workload, version, repetitions };
      for (const key of ['tokens_per_second', ...phases]) {
        summary[key] = statistics(runs.map(row => row[key]));
      }
      meta.summary.push(summary);
    }
    save(metadata, meta);
  }
  return meta;
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  main(() => compare(process.argv.slice(2)));
}
