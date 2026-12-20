// Shared readers for the native trainer's benchmark evidence. No npm packages required.
import { createHash } from 'node:crypto';
import { closeSync, openSync, readFileSync, readSync, writeFileSync } from 'node:fs';
import { isDeepStrictEqual } from 'node:util';

export function check(ok, message) {
  if (!ok) throw new Error(message);
}

export function readJson(path) {
  return JSON.parse(readFileSync(path, 'utf8'));
}

// Never replace a benchmark record. Accept semantically equivalent historical
// JSON (including floats written as 1.0 and different platform newlines).
export function recordJson(path, value) {
  const text = JSON.stringify(value, null, 2);
  try {
    writeFileSync(path, text, { flag: 'wx' });
  } catch (error) {
    if (error.code !== 'EEXIST') throw error;
    check(
      isDeepStrictEqual(readJson(path), value),
      'Changed benchmark record at ' + path + '. Use a fresh directory.',
    );
  }
}

export function sha256(path, gguf = false) {
  const hash = createHash('sha256');
  const chunk = Buffer.allocUnsafe(8 * 1024 * 1024);
  const fd = openSync(path, 'r');
  try {
    if (gguf) {
      check(
        readSync(fd, chunk, 0, 4, 0) === 4 && chunk.toString('latin1', 0, 4) === 'GGUF',
        'Expected a GGUF model at ' + path,
      );
    }
    for (;;) {
      const size = readSync(fd, chunk, 0, chunk.length, null);
      if (!size) break;
      hash.update(chunk.subarray(0, size));
    }
  } finally {
    closeSync(fd);
  }
  return hash.digest('hex');
}

// The native metrics writer emits only plain numeric fields and enum tokens.
// Keep blank validation columns distinct from a measured zero.
export function readSteps(path) {
  const [header, ...lines] = readFileSync(path, 'utf8').trimEnd().split(/\r?\n/);
  const keys = header.split(',');
  check(
    keys.includes('step') && new Set(keys).size === keys.length,
    'Invalid metrics header in ' + path,
  );
  return lines.map((line, i) => {
    const fields = line.split(',');
    check(fields.length === keys.length, 'Invalid metrics row ' + (i + 2) + ' in ' + path);
    return Object.fromEntries(keys.map((key, index) => [key, fields[index]]));
  });
}

export function numeric(value, field) {
  const number = Number(value);
  check(
    (typeof value === 'number' || (typeof value === 'string' && value.trim() !== '')) &&
      Number.isFinite(number),
    'Missing or invalid ' + field,
  );
  return number;
}

export function integer(value, field, minimum = 1) {
  const number = numeric(value, field);
  check(Number.isSafeInteger(number) && number >= minimum, 'Invalid ' + field);
  return number;
}

export function measured(rows, warmup) {
  let ms = 0,
    tokens = 0,
    units = 0;
  for (const row of rows.slice(warmup)) {
    const elapsed = numeric(row.step_ms, 'step_ms');
    check(elapsed > 0, 'Expected a positive step duration');
    ms += elapsed;
    tokens += integer(row.tokens, 'tokens');
    units += integer(row.loss_units, 'loss units');
  }
  check(ms > 0 && Number.isFinite(ms), 'No measured updates');
  return { ms, tokens, units };
}

// Match round-to-nearest-even in saved reports on exact binary halfway values.
// Scaling by a power of two detects ties without introducing decimal drift.
export function rounded(value, places) {
  const binary = value * 2 ** places;
  if (binary - Math.floor(binary) === 0.5) {
    const low = Math.floor(value * 10 ** places);
    return (low + (low & 1)) / 10 ** places;
  }
  return Number(value.toFixed(places));
}

export function main(run) {
  Promise.resolve()
    .then(run)
    .catch((error) => {
      console.error(error.message);
      process.exitCode = 1;
    });
}
