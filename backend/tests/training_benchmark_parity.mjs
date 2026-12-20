// Verify native evidence, or compare archived JSON files without invoking a trainer.
import { execFileSync } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { isDeepStrictEqual, parseArgs } from 'node:util';
import {
  check, integer, main, measured, numeric, readJson, readSteps, rounded, sha256,
} from '../../scripts/training_metrics.mjs';

const cases = ['pretrain-0', 'cpt-0', 'cpt-4', 'sft-0', 'sft-4', 'dpo-0', 'dpo-4'];
const help = `Usage: node backend/tests/training_benchmark_parity.mjs TRAINER ROOT [--out FILE]
       node backend/tests/training_benchmark_parity.mjs --compare CURRENT_JSON ARCHIVE_JSON [--out FILE]

Check training evidence and reload each GGUF on CPU. With --compare, read only saved
JSON measurements. Use a new file for --out to keep prior reports intact.`;

function baseDigest(settings, rows) {
  const hashes = new Set(rows.filter(r => r.case !== 'pretrain-0' && 'base_sha256' in r)
    .map(r => r.base_sha256));
  if ('base_sha256' in settings) hashes.add(settings.base_sha256);
  // Earlier benchmarks always used the native pretraining export as the shared base.
  if (!hashes.size) {
    for (const row of rows) {
      if (row.backend === 'native' && row.case === 'pretrain-0') hashes.add(row.export_sha256);
    }
  }
  check(hashes.size === 1, 'Missing or inconsistent benchmark base hash');
  const [digest] = hashes;
  check(typeof digest === 'string' && /^[0-9a-f]{64}$/.test(digest), 'Invalid benchmark base SHA-256');
  return digest;
}

function reloadLoss(trainer, root, model, name) {
  // All exports use the held-out CPT corpus because a fresh DPO reference trivially scores log(2).
  const temp = mkdtempSync(join(tmpdir(), 'fyodor-reload-'));
  try {
    const stdout = execFileSync(trainer, [
      '--mode', 'cpt', '--base', model, '--data', join(root, 'cpt-train.txt'),
      '--eval-data', join(root, 'cpt-eval.txt'), '--eval-records', '2', '--steps', '1',
      '--rank', '0', '--compute', 'cpu', '--context', '128', '--threads', '1',
      '--output', join(temp, 'reloaded.gguf'),
    ], { encoding: 'utf8', timeout: 120000, windowsHide: true });
    const match = /eval_step=0 validation_loss=([0-9.eE+-]+)/.exec(stdout);
    check(match, 'Missing reload validation for ' + name);
    return numeric(match[1], 'reload validation for ' + name);
  } finally {
    rmSync(temp, { recursive: true, force: true });
  }
}

function verifySteps(folder, result, compute, warmup, measure) {
  const name = result.case;
  const rows = readSteps(join(folder, 'steps.csv'));
  check(rows.length === warmup + measure, 'Wrong step count for ' + name);
  for (const [i, row] of rows.entries()) {
    check(row.compute === compute && integer(row.step, 'step') === i + 1 &&
      numeric(row.step_ms, 'step_ms') > 0, `Invalid evidence for ${name}, step ${i + 1}`);
    integer(row.tokens, 'tokens');
    integer(row.loss_units, 'loss units');
    numeric(row.loss, 'loss');
    if (compute === 'cuda') {
      integer(row.device_peak_bytes, 'device peak');
      numeric(row.gradient_norm, 'gradient norm');
    }
  }
  const { ms, tokens } = measured(rows, warmup);
  check(tokens === result.measured_tokens && rounded(1000 * tokens / ms, 2) === result.tokens_per_second,
    'Throughput mismatch for ' + name);
  check(Number(rows[0].loss) === result.initial_loss && Number(rows.at(-1).loss) === result.final_loss &&
    numeric(rows.at(-1).validation_loss, 'validation loss') === result.validation,
    'Loss mismatch for ' + name);
}

function verify(trainer, root) {
  const settings = readJson(join(root, 'settings.json'));
  const { compute = 'cuda', warmup, measure } = settings;
  check(['cpu', 'cuda'].includes(compute), 'Unknown training device');
  check(Number.isSafeInteger(warmup) && warmup >= 0 && Number.isSafeInteger(measure) && measure > 0,
    'Invalid measurement interval');
  const reference = readJson(join(root, 'native.json'));
  check(isDeepStrictEqual(reference.map(r => r.case), cases), 'Missing or reordered native cases');
  const base = join(root, 'base_sha256' in settings ? 'fixed-base.gguf' : 'native-pretrain-0/model.gguf');
  check(sha256(base, true) === baseDigest(settings, reference), 'Changed common base GGUF');
  const results = [];
  for (const result of reference) {
    const name = result.case;
    check(result.backend === 'native' && (result.compute === undefined || result.compute === compute),
      'Wrong native run for ' + name);
    const folder = join(root, 'native-' + name);
    const { command } = readJson(join(folder, 'run.json'));
    check(Array.isArray(command), 'Missing command for ' + name);
    if (name === 'pretrain-0') {
      check(!command.includes('--base'), 'Pretraining must start from scratch');
    } else {
      check(command.indexOf('--base') === command.length - 2 && command.at(-2) === '--base' &&
        command.at(-1) === base, 'Wrong common GGUF for ' + name);
    }
    const model = join(folder, 'model.gguf');
    check(sha256(model, true) === result.export_sha256, 'Changed GGUF for ' + name);
    verifySteps(folder, result, compute, warmup, measure);
    const loss = reloadLoss(trainer, root, model, name);
    if (name.startsWith('pretrain-') || name.startsWith('cpt-')) {
      check(Math.abs(loss - result.validation) < 1e-4, 'Reload loss mismatch for ' + name);
    }
    console.log('native', name, 'reload loss', loss);
    results.push({ ...result, cpu_reload_loss: loss });
  }
  return { settings, results };
}

function measurements(file) {
  const data = readJson(file);
  return Array.isArray(data) ? { settings: {}, results: data } : data;
}

// Keep the six-significant-digit loss display used in prior comparison transcripts.
function displayDelta(delta) {
  const value = Number(delta.toPrecision(6));
  if (!value || (value >= 1e-4 && value < 1e6)) return String(value);
  return value.toExponential().replace(/e([+-])(\d)$/, (_, sign, digit) => 'e' + sign + '0' + digit);
}

function compare(current, archive) {
  const { settings, results } = measurements(current);
  const { settings: historical, results: previous } = measurements(archive);
  const digest = baseDigest(settings, results);
  check(digest === baseDigest(historical, previous),
    'Different benchmark base GGUFs. Rerun with --base pointing to the archived native pretraining export.');
  if (Object.keys(settings).length && Object.keys(historical).length) {
    for (const key of ['warmup', 'measure', 'shape']) {
      check(key in settings && isDeepStrictEqual(settings[key], historical[key]),
        'Incompatible benchmark ' + key);
    }
  }
  const native = results.filter(r => r.backend === 'native');
  const byCase = new Map(native.map(r => [r.case, r]));
  check(native.length === cases.length && cases.every(key => byCase.has(key)), 'Need all seven native cases');
  const seen = new Set(), comparisons = [];
  for (const old of previous) {
    const { backend: label, case: name } = old;
    const key = JSON.stringify([label, name]);
    check(typeof label === 'string' && byCase.has(name) && !seen.has(key),
      `Unknown or duplicate case ${label} ${name}`);
    seen.add(key);
    const row = byCase.get(name);
    check(Number.isSafeInteger(row.measured_tokens) && row.measured_tokens === old.measured_tokens &&
      old.measured_tokens > 0, 'Token count mismatch for ' + name);
    for (const trial of [row, old]) {
      check(Number.isFinite(trial.tokens_per_second) && trial.tokens_per_second > 0, 'Invalid rate for ' + name);
    }
    const item = {
      case: name, archive_backend: label, measured_tokens: row.measured_tokens,
      native_compute: row.compute ?? settings.compute ?? 'cuda',
      archive_compute: old.compute ?? historical.compute ?? 'cuda',
      native_tokens_per_second: row.tokens_per_second,
      archive_tokens_per_second: old.tokens_per_second,
      native_over_archive: row.tokens_per_second / old.tokens_per_second,
    };
    for (const field of ['initial_loss', 'final_loss', 'validation', 'first_gradient_norm', 'cpu_reload_loss']) {
      if (['first_gradient_norm', 'cpu_reload_loss'].includes(field) && (row[field] == null || old[field] == null)) continue;
      check(Number.isFinite(row[field]) && Number.isFinite(old[field]), `Invalid ${name} ${field}`);
      item[field + '_delta'] = Math.abs(row[field] - old[field]);
    }
    comparisons.push(item);
    console.log(label, name, 'native/archive', rounded(item.native_over_archive, 3).toFixed(3) + 'x',
      'absolute final loss difference', displayDelta(item.final_loss_delta));
  }
  check(comparisons.length, 'No archived results');
  return { settings, archive_settings: historical, base_sha256: digest, comparisons };
}

main(() => {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      compare: { type: 'string' },
      out: { type: 'string' },
      help: { type: 'boolean', short: 'h' },
    },
  });
  if (values.help) return console.log(help);
  const comparing = values.compare !== undefined;
  check(positionals.length === (comparing ? 1 : 2), help);
  const report = comparing ? compare(values.compare, positionals[0])
    : verify(resolve(positionals[0]), resolve(positionals[1]));
  if (values.out !== undefined) {
    writeFileSync(values.out, JSON.stringify(report, null, 2) + '\n', { flag: 'wx' });
  }
});
