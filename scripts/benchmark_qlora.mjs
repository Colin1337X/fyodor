// Time native CUDA QLoRA updates on one frozen GGUF. The data is synthetic.
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { closeSync, mkdirSync, openSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import {
  check,
  integer,
  main,
  measured,
  numeric,
  readJson,
  readSteps,
  recordJson,
  sha256,
} from './training_metrics.mjs';

const records = [
  [
    'Field log. Station Alder. Air temperature minus eight Celsius. Wind east at twelve knots. Summarize in one sentence. ',
    'At Alder the temperature is -8 C and the wind is easterly at 12 knots.',
    'At Alder the temperature is 8 C and the wind is westerly at 2 knots.',
  ],
  [
    'Field log. Station Birch. Air temperature minus three Celsius. Wind west at six knots. Summarize in one sentence. ',
    'At Birch the temperature is -3 C and the wind is westerly at 6 knots.',
    'At Birch the temperature is 3 C and the wind is easterly at 16 knots.',
  ],
  [
    'Field log. Station Cedar. Air temperature minus four Celsius. Wind north at ten knots. Summarize in one sentence. ',
    'At Cedar the temperature is -4 C and the wind is northerly at 10 knots.',
    'At Cedar the temperature is 4 C and the wind is southerly at 1 knot.',
  ],
];
const jobs = ['sft', 'cpt', 'dpo', 'resume'];
const usage =
  'Usage: node scripts/benchmark_qlora.mjs TRAINER BASE OUT [--jobs sft cpt dpo resume]\n' +
  '  [--sha256 HASH] [--steps 7] [--warmup 2] [--context 96] [--rank 4] [--lr 3e-05]\n' +
  '  [--gpu-mib 7168] [--cpu-mib 12288] [--device-mib 12288] [--recompute | --no-recompute]\n' +
  'Each job uses a new subdirectory. Resume reads the SFT checkpoint and inherits its GPU cache unless overridden.';

function options(args) {
  // Keep the existing --jobs sft resume syntax while allowing flags on either side.
  const selected = [];
  const rest = [];
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--jobs') {
      const start = i;
      while (jobs.includes(args[i + 1])) selected.push(args[++i]);
      check(i !== start, 'Supply at least one of ' + jobs.join(', ') + ' after --jobs');
    } else if (args[i].startsWith('--jobs=')) {
      const job = args[i].slice(7);
      check(jobs.includes(job), 'Unknown job ' + job);
      selected.push(job);
    } else rest.push(args[i]);
  }
  const { positionals, values } = parseArgs({
    args: rest,
    allowPositionals: true,
    options: {
      help: { type: 'boolean', short: 'h' },
      sha256: { type: 'string' },
      steps: { type: 'string', default: '7' },
      warmup: { type: 'string', default: '2' },
      context: { type: 'string', default: '96' },
      rank: { type: 'string', default: '4' },
      lr: { type: 'string', default: '3e-05' },
      'gpu-mib': { type: 'string' },
      'cpu-mib': { type: 'string', default: '12288' },
      'device-mib': { type: 'string', default: '12288' },
      recompute: { type: 'boolean' },
      'no-recompute': { type: 'boolean' },
    },
  });
  if (values.help) return null;
  check(positionals.length === 3 && !(values.recompute && values['no-recompute']), usage);
  check(new Set(selected).size === selected.length, 'Duplicate jobs would overwrite the same directory');
  const [trainer, base, out] = positionals.map((p) => resolve(p));
  const steps = integer(values.steps, 'steps'),
    warmup = integer(values.warmup, 'warmup', 0);
  check(warmup < steps, 'Set 0 <= warmup < steps');
  check(numeric(values.lr, 'learning rate') > 0, 'Expected a positive learning rate');
  return {
    trainer,
    base,
    out,
    steps,
    warmup,
    selected: selected.length ? selected : jobs,
    lr: values.lr,
    context: integer(values.context, 'context'),
    rank: integer(values.rank, 'rank'),
    expected: values.sha256,
    gpu: values['gpu-mib'] === undefined ? undefined : integer(values['gpu-mib'], 'GPU cache', 0),
    cpu: integer(values['cpu-mib'], 'CPU cache', 0),
    device: integer(values['device-mib'], 'device memory'),
    recompute: !values['no-recompute'],
  };
}

function fixture(mode, heldOut, examples) {
  const rows = heldOut ? examples.slice(2) : examples.slice(0, 2);
  if (mode === 'cpt')
    return rows
      .map(([prompt, answer]) => prompt + answer + '\n')
      .join('')
      .repeat(10);
  return rows.map((row) => row.slice(0, mode === 'dpo' ? 3 : 2).join('\t') + '\n').join('');
}

function launch(command, output, logErrors = true) {
  const fd = openSync(output, 'wx');
  try {
    return spawn(command[0], command.slice(1), {
      windowsHide: true,
      stdio: ['ignore', fd, logErrors ? fd : 'ignore'],
    });
  } finally {
    closeSync(fd);
  }
}

async function train(command, folder) {
  const fields =
    'timestamp,name,driver_version,memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu';
  const start = performance.now();
  const sampler = launch(
    ['nvidia-smi', '--query-gpu=' + fields, '--format=csv,nounits', '-lms', '500'],
    join(folder, 'gpu.csv'),
    false,
  );
  let child;
  const stop = () => {
    child?.kill();
    sampler.kill();
  };
  process.once('SIGINT', stop);
  process.once('SIGTERM', stop);
  try {
    await once(sampler, 'spawn');
    const log = join(folder, 'run.log');
    child = launch(command, log);
    const [code] = await once(child, 'exit');
    if (code !== 0)
      throw new Error(
        'Trainer failed. ' +
          log +
          '\n' +
          readFileSync(log, 'utf8').trimEnd().split(/\r?\n/).slice(-12).join('\n'),
      );
  } finally {
    process.off('SIGINT', stop);
    process.off('SIGTERM', stop);
    if (sampler.pid && sampler.exitCode === null && sampler.signalCode === null) {
      const ended = once(sampler, 'exit');
      sampler.kill();
      const timer = setTimeout(() => sampler.kill('SIGKILL'), 10000);
      try {
        await ended;
      } finally {
        clearTimeout(timer);
      }
    }
  }
  return (performance.now() - start) / 1000;
}

function validateBase(a) {
  const now = statSync(a.base, { bigint: true });
  check(
    now.mtimeNs === a.origin.mtimeNs && now.size === a.origin.size && now.ino === a.origin.ino,
    'Base GGUF changed during measurement',
  );
}

async function job(a, name, examples) {
  const resume = name === 'resume',
    mode = resume ? 'sft' : name,
    folder = join(a.out, name);
  const steps = resume ? 1 : a.steps,
    warmup = resume ? 0 : a.warmup;
  let gpu = a.gpu;
  const previous = resume ? readJson(join(a.out, 'sft', 'result.json')) : null;
  if (resume) {
    check(previous.base_sha256 === a.digest, 'Resume requires the original SFT base');
    if (gpu === undefined) {
      const cmd = readJson(join(a.out, 'sft', 'command.json'));
      const index = cmd.indexOf('--qlora-gpu-mib');
      check(index >= 0, 'Missing SFT GPU cache setting');
      gpu = integer(cmd[index + 1], 'SFT GPU cache', 0);
    }
  }
  validateBase(a);
  mkdirSync(folder);
  const data = join(folder, 'train.txt'),
    valid = join(folder, 'eval.txt'),
    adapter = join(folder, 'adapter.gguf');
  writeFileSync(data, fixture(mode, false, examples), { flag: 'wx' });
  writeFileSync(valid, fixture(mode, true, examples), { flag: 'wx' });
  const cmd = [
    a.trainer,
    '--compute',
    'cuda',
    '--qlora',
    '--base',
    a.base,
    '--mode',
    mode,
    '--rank',
    a.rank,
    '--data',
    data,
    '--output',
    adapter,
    '--checkpoint',
    join(folder, 'checkpoint.ckpt'),
    '--metrics',
    join(folder, 'steps.csv'),
    '--eval-data',
    valid,
    '--eval-records',
    1,
    '--eval-every',
    steps,
    '--steps',
    steps,
    '--context',
    a.context,
    '--lr',
    a.lr,
    '--beta',
    '0.1',
    '--seed',
    42,
    '--threads',
    2,
    '--accumulate',
    1,
    '--device-memory-mib',
    a.device,
    '--memory-mib',
    4096,
    '--qlora-gpu-mib',
    gpu ?? 7168,
    '--qlora-cpu-mib',
    a.cpu,
  ].map(String);
  if (resume) cmd.push('--resume', join(a.out, 'sft', 'checkpoint.ckpt'));
  cmd.push('--qlora-recompute', a.recompute ? 'on' : 'off');
  console.log('Starting', name);
  recordJson(join(folder, 'command.json'), cmd);
  const wall = await train(cmd, folder);
  const log = readFileSync(join(folder, 'run.log'), 'utf8');
  const final = log.match(/^qlora_final=(.+)$/m);
  check(final, 'Missing QLoRA summary');
  const stats = JSON.parse(final[1]);
  const rows = readSteps(join(folder, 'steps.csv'));
  check(
    rows.length === steps &&
      [
        'adapter_tensors',
        'frozen_gemms',
        'frozen_streamed_bytes',
        'frozen_device_bytes',
        'frozen_host_bytes',
      ].every((key) => integer(stats[key], key) > 0),
    'Missing CUDA or offload evidence',
  );
  for (const row of rows) {
    numeric(row.loss, 'loss');
    check(
      row.compute === 'cuda' &&
        integer(row.device_peak_bytes, 'device peak') > 0 &&
        numeric(row.gradient_norm, 'gradient norm') > 0 &&
        numeric(row.step_ms, 'step time') > 0,
      'Invalid CUDA update',
    );
  }
  const { ms, tokens, units } = measured(rows, warmup);
  const seconds = ms / 1000;
  stats.base_sha256 = a.digest;
  const summary = {
    job: name,
    backend: 'native',
    base_sha256: a.digest,
    wall_seconds: wall,
    measured_seconds: seconds,
    tokens,
    units,
    training_tokens_per_second: tokens / seconds,
    units_per_second: units / seconds,
    step_count: steps,
    warmup,
    initial_loss: Number(rows[0].loss),
    last_loss: Number(rows.at(-1).loss),
    eval_before: numeric(
      log.match(/^eval_step=[^\r\n]*?\bvalidation_loss=(\S+)/m)?.[1],
      'initial validation loss',
    ),
    eval_after: numeric(rows.at(-1).validation_loss, 'final validation loss'),
    peak_bytes: rows.reduce((n, row) => Math.max(n, Number(row.device_peak_bytes)), 0),
    offload: stats,
    adapter_sha256: sha256(adapter, true),
  };
  validateBase(a);
  if (resume)
    check(
      integer(rows[0].step, 'resume step') === previous.step_count + 1 &&
        Math.abs(summary.eval_before - previous.eval_after) <= 1e-4 &&
        previous.adapter_sha256 !== summary.adapter_sha256,
      'Resume failed to continue the saved adapter',
    );
  recordJson(join(folder, 'result.json'), summary);
  console.log(JSON.stringify(summary));
}

// The small regression fixture has an eight-token vocabulary. Keep the regular
// benchmark corpus fixed for every command-line run.
export async function benchmark(args, examples = records) {
  const a = options(args);
  if (!a) return console.log(usage);
  a.origin = statSync(a.base, { bigint: true });
  a.digest = sha256(a.base, true);
  if (a.expected !== undefined) check(a.expected.toLowerCase() === a.digest, 'Unexpected model SHA-256');
  mkdirSync(a.out, { recursive: true });
  for (const name of a.selected) await job(a, name, examples);
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  main(() => benchmark(process.argv.slice(2)));
}
