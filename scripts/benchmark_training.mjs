// Measure the seven native training workflows against one GGUF.
import { execFileSync } from 'node:child_process';
import {
  closeSync,
  copyFileSync,
  constants,
  existsSync,
  mkdirSync,
  openSync,
  readFileSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import { join, resolve } from 'node:path';
import { isDeepStrictEqual, parseArgs } from 'node:util';
import {
  check,
  integer,
  main,
  measured,
  numeric,
  readJson,
  readSteps,
  recordJson,
  rounded,
  sha256,
} from './training_metrics.mjs';

const shape = [
  '--dimension',
  '128',
  '--ff',
  '256',
  '--layers',
  '2',
  '--heads',
  '4',
  '--kv-heads',
  '2',
  '--context',
  '128',
  '--threads',
  '2',
  '--seed',
  '37',
  '--memory-mib',
  '512',
  '--device-memory-mib',
  '1024',
  '--lr',
  '0.0005',
  '--beta',
  '0.1',
  '--accumulate',
  '1',
];
const objectives = ['cpt', 'sft', 'dpo'];
const help =
  'Usage: node scripts/benchmark_training.mjs TRAINER OUT [--base FILE] [--compute cpu|cuda] [--warmup 5] [--measure 20]\n' +
  'Use a fresh directory per device. Repeating the same command verifies completed trials.\n' +
  'An optional fixed base applies to the six fine-tuning trials. Pretraining always starts from the configured seed.';

function prepareInputs(root) {
  for (const [split, suffix] of [
    ['train', 'at dawn'],
    ['eval', 'at dusk'],
  ]) {
    const prompts = [
      [
        'What happens ' + suffix + '? ',
        'The little boat reaches the shore.',
        'The entire ocean evaporates.',
      ],
      [
        'Write the next line ' + suffix + '. ',
        'A path of light shimmers across the lake.',
        'The lake flies away.',
      ],
      [
        'How do we return ' + suffix + '? ',
        'Follow the lanterns along the pier.',
        'Wait until yesterday.',
      ],
      [
        'Describe the air ' + suffix + '. ',
        'The air smells of salt and pine.',
        'The air is made of stones.',
      ],
    ];
    for (const mode of objectives) {
      const path = join(root, mode + '-' + split + '.txt');
      const text =
        mode === 'cpt'
          ? (prompts.map(([x, y]) => x + y).join(' ') + ' ')
              .repeat(8)
              .slice(0, 128 * (split === 'train' ? 6 : 2))
          : prompts.map((row) => row.slice(0, mode === 'sft' ? 2 : 3).join('\t') + '\n').join('');
      if (existsSync(path))
        check(readFileSync(path, 'utf8') === text, 'Changed benchmark input ' + path);
      else writeFileSync(path, text, { flag: 'wx' });
    }
  }
}

function runTrainer(command, log, meta) {
  const fd = openSync(log, 'wx');
  const started = performance.now();
  try {
    execFileSync(command[0], command.slice(1), { windowsHide: true, stdio: ['ignore', fd, fd] });
  } catch (error) {
    throw new Error(error.message + '\nSee ' + log);
  } finally {
    closeSync(fd);
  }
  recordJson(meta, { seconds: (performance.now() - started) / 1000, command });
}

function trial(options, mode, rank) {
  const { root, trainer, base, baseHash, compute, warmup, measure } = options;
  const name = mode + '-' + rank;
  const folder = join(root, 'native-' + name);
  mkdirSync(folder, { recursive: true });
  const model = join(folder, 'model.gguf'),
    log = join(folder, 'stdout.log'),
    metrics = join(folder, 'steps.csv');
  const checkpoint = join(folder, 'adam.ckpt'),
    meta = join(folder, 'run.json');
  const data = mode === 'pretrain' ? 'cpt' : mode;
  const steps = String(warmup + measure);
  const command = [
    trainer,
    '--compute',
    compute,
    '--mode',
    mode,
    '--rank',
    String(rank),
    '--steps',
    steps,
    '--eval-every',
    steps,
    '--eval-records',
    '2',
    '--data',
    join(root, data + '-train.txt'),
    '--eval-data',
    join(root, data + '-eval.txt'),
    '--output',
    model,
    '--metrics',
    metrics,
    '--checkpoint',
    checkpoint,
    ...shape,
  ];
  if (mode !== 'pretrain') command.push('--base', base);
  if (!existsSync(meta)) {
    check(
      ![log, metrics, model, checkpoint].some(existsSync),
      'Incomplete trial at ' + folder + '. Use a fresh directory.',
    );
    console.log('Training native', compute, name);
    runTrainer(command, log, meta);
  }
  const run = readJson(meta);
  check(isDeepStrictEqual(run.command, command), 'Settings changed. Use a fresh directory.');
  if (mode !== 'pretrain') check(sha256(base, true) === baseHash, 'Base GGUF changed during ' + name);
  const rows = readSteps(metrics);
  check(
    rows.length === warmup + measure && statSync(checkpoint).size > 0,
    'Missing updates or checkpoint in ' + folder,
  );
  const cuda = compute === 'cuda';
  for (const [i, row] of rows.entries()) {
    check(
      row.compute === compute &&
        integer(row.step, 'step') === i + 1 &&
        numeric(row.step_ms, 'step_ms') > 0 &&
        integer(row.tokens, 'tokens') &&
        integer(row.loss_units, 'loss units'),
      'Invalid ' + compute + ' training evidence for ' + name + ' step ' + (i + 1),
    );
    numeric(row.loss, 'loss');
    if (cuda) {
      integer(row.device_peak_bytes, 'device peak');
      numeric(row.gradient_norm, 'gradient norm');
    }
  }
  check(!cuda || rows.some((row) => Number(row.gradient_norm) > 0), 'No measured gradient in ' + folder);
  const { tokens, ms } = measured(rows, warmup);
  const times = rows
    .slice(warmup)
    .map((row) => Number(row.step_ms))
    .sort((a, b) => a - b);
  const median = (times[Math.floor((measure - 1) / 2)] + times[Math.floor(measure / 2)]) / 2;
  return {
    backend: 'native',
    compute,
    case: name,
    measured_tokens: tokens,
    tokens_per_second: rounded((1000 * tokens) / ms, 2),
    median_ms: rounded(median, 4),
    initial_loss: Number(rows[0].loss),
    final_loss: Number(rows.at(-1).loss),
    validation: numeric(rows.at(-1).validation_loss, 'validation loss'),
    first_gradient_norm: cuda ? Number(rows[0].gradient_norm) : null,
    peak_bytes: cuda
      ? rows.reduce((peak, row) => Math.max(peak, Number(row.device_peak_bytes)), 0)
      : null,
    wall_seconds: rounded(numeric(run.seconds, 'wall time'), 2),
    export_sha256: sha256(model, true),
    device_line:
      readFileSync(log, 'utf8')
        .split(/\r?\n/)
        .find((line) => line.startsWith('backend=')) ?? null,
  };
}

main(() => {
  const { positionals, values } = parseArgs({
    allowPositionals: true,
    options: {
      base: { type: 'string' },
      compute: { type: 'string', default: 'cuda' },
      warmup: { type: 'string', default: '5' },
      measure: { type: 'string', default: '20' },
      help: { type: 'boolean', short: 'h' },
    },
  });
  if (values.help) return console.log(help);
  const { compute } = values;
  check(positionals.length === 2 && ['cpu', 'cuda'].includes(compute), help);
  const trainer = resolve(positionals[0]),
    root = resolve(positionals[1]);
  const warmup = integer(values.warmup, 'warmup', 0),
    measure = integer(values.measure, 'measure');
  const gpu =
    compute === 'cuda'
      ? execFileSync(
          'nvidia-smi',
          ['--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
          { encoding: 'utf8', windowsHide: true },
        )
          .trim()
          .replaceAll('\r\n', '\n')
      : null;
  const settings = { compute, gpu, shape, warmup, measure };
  mkdirSync(root, { recursive: true });
  prepareInputs(root);
  const pinned = values.base !== undefined;
  const base = pinned ? join(root, 'fixed-base.gguf') : join(root, 'native-pretrain-0', 'model.gguf');
  if (pinned) {
    settings.base_sha256 = sha256(values.base, true);
    if (!existsSync(base)) copyFileSync(values.base, base, constants.COPYFILE_EXCL);
    check(sha256(base, true) === settings.base_sha256, 'Changed benchmark base. Use a fresh directory.');
  }
  recordJson(join(root, 'settings.json'), settings);
  const options = { trainer, root, base, compute, warmup, measure };
  const results = [];
  for (const mode of ['pretrain', ...objectives]) {
    for (const rank of mode === 'pretrain' ? [0] : [0, 4]) {
      const row = trial(options, mode, rank);
      if (mode === 'pretrain') options.baseHash = pinned ? settings.base_sha256 : row.export_sha256;
      else if (pinned) row.base_sha256 = options.baseHash;
      results.push(row);
      console.log(
        row.case,
        row.tokens_per_second,
        'tokens/s, loss',
        row.initial_loss,
        'to',
        row.final_loss,
      );
    }
  }
  recordJson(join(root, 'native.json'), results);
});
