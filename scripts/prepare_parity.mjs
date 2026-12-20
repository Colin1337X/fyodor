import fs from 'node:fs';
import { join, dirname, basename } from 'node:path';
import { ROOT, EXE, cli, options, digest, ids_hash, check, equal, json, save } from './bench_common.mjs';

import { CASES, OWNER, workload, encode } from './qualify_decode.mjs';
const base = 'Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced';
export const FILES = {
  target: base + '-Q4_K_M.gguf',
  projector: 'mmproj-' + base + '-BF16.gguf',
  mtp: 'mtp-gemma-4-31B-it.gguf',
  embedding: 'nomic-embed-text-v2-moe-q8_0.gguf',
};
export function inspect(path) {
  const before = fs.statSync(path, { bigint: true }),
    sha256 = digest(path),
    after = fs.statSync(path, { bigint: true });
  check(before.size === after.size && before.mtimeNs === after.mtimeNs, 'Model changed while hashing');
  return { name: basename(path), sha256, size: Number(after.size), modified: after.mtimeNs };
}
export function prepare(root, models, suite, out) {
  fs.mkdirSync(dirname(out), { recursive: true });
  fs.mkdirSync(out);
  const manifest = json(join(suite, 'manifest.json')).cases,
    files = {},
    inputs = {};
  for (const [role, name] of Object.entries(FILES)) {
    const item = (files[role] = inspect(join(models, name)));
    console.log(role, item.size, item.sha256);
  }
  check(files.target.sha256 === OWNER, 'Unknown 31B target');
  const model = join(models, FILES.target),
    encoders = ['stock/bin', 'fork/bin', 'c23'].map((p) => join(root, p, 'fyodor-trial' + EXE));
  for (const n of [512, 65536])
    for (const name of CASES) {
      const key = name + '-' + n,
        body = workload(suite, name, n),
        ids = encode(encoders[0], model, body),
        sha256 = ids_hash(ids);
      check(
        ids.length === n &&
          ids.every((t) => t >= 0 && t < 262144) &&
          sha256 === manifest[key + '.txt'].ids_sha256 &&
          encoders.slice(1).every((exe) => equal(encode(exe, model, body), ids)),
        'Tokenizer disagreement at ' + key,
      );
      const buf = Buffer.alloc(4 * n);
      ids.forEach((v, i) => buf.writeUInt32LE(v, 4 * i));
      fs.writeFileSync(join(out, key + '.bin'), buf);
      inputs[key] = { sha256, count: n };
      console.log(key, sha256);
    }
  save(join(out, 'manifest.json'), {
    files,
    inputs,
    integration: json(join(ROOT, 'integration/llama/manifest.json')),
  });
}
cli(import.meta, (argv) => {
  const a = options(argv, ['root', 'models', 'suite', 'out']);
  prepare(a.root, a.models, a.suite, a.out);
});
