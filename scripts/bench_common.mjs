// Shared, offline helpers for the llama.cpp comparison and decode tools.
import fs from 'node:fs';
import { basename, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { isDeepStrictEqual } from 'node:util';
import { sha256 } from './training_metrics.mjs';
export { sha256 as digest, isDeepStrictEqual as equal };
export const ROOT = resolve(import.meta.dirname, '..'),
  EXE = process.platform === 'win32' ? '.exe' : '';
export const check = (ok, message = 'Invalid benchmark evidence') => {
  if (!ok) throw new Error(message);
};
export const sum = (a, f = (x) => x) => a.reduce((v, x) => v + f(x), 0);
export function median(a) {
  check(a.length, 'Empty median');
  const b = a.toSorted((x, y) => x - y);
  return (b[Math.floor((b.length - 1) / 2)] + b[Math.floor(b.length / 2)]) / 2;
}
export const quantile = (a, p) => a.toSorted((x, y) => x - y)[Math.max(0, Math.ceil(a.length * p) - 1)];
export const utc = () => new Date().toISOString().replace('Z', '+00:00');
export const timestamp = () => utc().replace(/[-:T]/g, '').slice(0, 14);
export const read = (p) => fs.readFileSync(p, 'utf8');
// Model mtimes are nanoseconds. Preserve the original integer even beyond 2^53.
export const json = (p) =>
  JSON.parse(read(p), (key, value, context) =>
    key === 'modified' && typeof value === 'number' && !Number.isSafeInteger(value)
      ? BigInt(context.source)
      : value,
  );
export function stringify(value) {
  return (
    JSON.stringify(
      value,
      (k, v) => {
        if (typeof v === 'bigint') return JSON.rawJSON(String(v));
        if (typeof v === 'number') check(Number.isFinite(v), 'Nonfinite ' + k);
        return v;
      },
      2,
    ) + '\n'
  );
}
export function save(path, value) {
  const temp = path + '.' + process.pid + '.tmp';
  fs.writeFileSync(temp, stringify(value), { flag: 'wx' });
  fs.renameSync(temp, path);
}
export const hash = (data) => createHash('sha256').update(data).digest('hex');
export function ids_hash(ids) {
  const data = Buffer.alloc(4 * ids.length);
  ids.forEach((n, i) => {
    check(Number.isInteger(n) && n >= 0 && n < 2 ** 31, 'Invalid token ID at position ' + i);
    data.writeUInt32LE(n, 4 * i);
  });
  return hash(data);
}
export function exec(cmd, args = [], options = {}) {
  return execFileSync(cmd, args.map(String), {
    encoding: 'utf8',
    maxBuffer: 128 << 20,
    windowsHide: true,
    stdio: ['pipe', 'pipe', 'pipe'],
    ...options,
  });
}
export function probe(...args) {
  try {
    return exec(args[0], args.slice(1), { timeout: 15000 }).trim();
  } catch {
    return null;
  }
}
export function clean_env() {
  return {
    ...Object.fromEntries(
      Object.entries(process.env).filter(([k]) => !/^(NYA_|FYODOR_|GGML_|LLAMA_)/i.test(k)),
    ),
    NYA_COMPUTE: 'cpu',
    NYA_CPU_THREADS: '6',
    NYA_KV_TYPE: 'f32',
  };
}
export function cli(meta, run) {
  if (!process.argv[1] || resolve(process.argv[1]) !== fileURLToPath(meta.url)) return;
  Promise.resolve()
    .then(() => run(process.argv.slice(2)))
    .catch((e) => {
      console.error(process.env.FYODOR_DEBUG ? e : e.message);
      process.exitCode = 1;
    });
}
// Strings listed in required are mandatory. Values in defaults keep their type.
// A list-valued option accepts a sequence of arguments until the next flag.
export function options(argv, required = [], defaults = {}, help = '') {
  const o = { ...defaults, _: [] };
  const keys = [...new Set([...required, ...Object.keys(defaults)])];
  if (argv.includes('--help') || argv.includes('-h')) {
    console.log('Usage: node ' + basename(process.argv[1]) + ' ' + help);
    for (const k of keys)
      console.log(
        '  --' +
          k.replaceAll('_', '-') +
          (typeof defaults[k] === 'boolean' ? '' : ' VALUE') +
          (required.includes(k)
            ? ' (required)'
            : defaults[k] != null
              ? ' (default ' + defaults[k] + ')'
              : ''),
      );
    process.exit(0);
  }
  for (let i = 0; i < argv.length; i++) {
    let word = argv[i];
    if (!word.startsWith('--')) {
      o._.push(word);
      continue;
    }
    const [opt, ...inline] = word.slice(2).split('=');
    const k = opt.replaceAll('-', '_');
    check(keys.includes(k), 'Unknown option --' + opt);
    if (typeof defaults[k] === 'boolean') {
      check(!inline.length, 'Unexpected value for ' + word);
      o[k] = true;
      continue;
    }
    let v = inline.length ? inline.join('=') : argv[++i];
    check(v !== undefined && !v.startsWith('--'), 'Missing value for --' + opt);
    if (Array.isArray(defaults[k])) {
      v = [v];
      while (i + 1 < argv.length && !argv[i + 1].startsWith('--')) v.push(argv[++i]);
    }
    if (typeof defaults[k] === 'number') {
      check(/^-?\d+$/.test(v) && Number.isSafeInteger(Number(v)), 'Invalid --' + opt);
      v = Number(v);
    }
    o[k] = v;
  }
  for (let k of required)
    check(o[k] != null && o[k] !== '', 'Missing required --' + k.replaceAll('_', '-'));
  if (!help) check(!o._.length, 'Unexpected positional arguments');
  return o;
}
