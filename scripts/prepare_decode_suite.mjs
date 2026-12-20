import fs from 'node:fs';
import { join, resolve, dirname, basename } from 'node:path';
import {
  ROOT,
  EXE,
  cli,
  options,
  exec,
  hash,
  digest,
  ids_hash,
  check,
  equal,
  json,
  save,
} from './bench_common.mjs';
import { delimiter } from 'node:path';
import { CASES, encode, workload } from './qualify_decode.mjs';

export class Vocab {
  constructor(root, model) {
    const record = json(join(root, 'integration.json')),
      pin = json(join(ROOT, 'integration/llama/manifest.json'));
    check(
      pin.base === '0c4e8c850d34eaa7e6db4760ed764a3ade667f28' &&
        record.base === pin.base &&
        exec('git', ['-C', record.control, 'rev-parse', 'HEAD']).trim() === pin.base,
      'Stock revision differs from the pinned tokenizer ABI',
    );
    const dir = join(root, 'stock/bin'),
      lib = join(dir, 'libllama' + (EXE ? '.dll' : process.platform === 'darwin' ? '.dylib' : '.so'));
    const src = join(import.meta.dirname, 'stock_vocab.c');
    const cache = join(ROOT, '.tools', 'vocab');
    fs.mkdirSync(cache, { recursive: true });
    this.exe = join(cache, hash(digest(src) + digest(lib) + lib + pin.base) + EXE);
    if (!fs.existsSync(this.exe)) {
      const tmp = this.exe + '.' + process.pid + EXE;
      exec(process.env.CC || 'gcc', [
        '-std=c17',
        '-O2',
        '-I' + join(record.control, 'include'),
        '-I' + join(record.control, 'ggml/include'),
        src,
        lib,
        ...(EXE ? [] : ['-Wl,-rpath,' + dir]),
        '-o',
        tmp,
      ]);
      fs.renameSync(tmp, this.exe);
    }
    this.env = { ...process.env, PATH: dir + delimiter + process.env.PATH };
    this.model = model;
  }
  invoke(op, input) {
    return exec(this.exe, [this.model, op], { env: this.env, input, encoding: null, timeout: 240000 });
  }
  tokenize(text, bos = false) {
    const buf = this.invoke(bos ? 'bos' : 'encode', text);
    check(buf.length % 4 === 0, 'Truncated stock token IDs');
    return Array.from({ length: buf.length / 4 }, (_, i) => buf.readUInt32LE(i * 4));
  }
  decode(ids) {
    return new TextDecoder('utf8', { fatal: true, ignoreBOM: true }).decode(
      this.invoke('decode', Buffer.from(Uint32Array.from(ids).buffer)),
    );
  }
}
export function sources(control, base, name) {
  const git = (args, input) =>
    exec('git', ['--no-replace-objects', '-C', control, ...args], { input, encoding: null });
  check(
    git(['rev-parse', 'HEAD']).toString().trim() === base && !git(['status', '--porcelain']).length,
    'Expected a clean pinned stock checkout',
  );
  const scope = { prose: ['docs'], code: ['src'], retrieval: ['examples', 'tools'] }[name];
  const names = git(['ls-tree', '-r', '--name-only', base, '--', ...scope])
    .toString()
    .split('\n')
    .filter((p) =>
      name === 'code' ? /^src\/llama-(context|graph|kv-cache|sampler)\.cpp$/.test(p) : p.endsWith('.md'),
    );
  const blobs = git(['cat-file', '--batch'], names.map((p) => base + ':' + p + '\n').join(''));
  const pieces = [];
  let pos = 0;
  for (const p of names) {
    const end = blobs.indexOf(10, pos),
      info = blobs.toString('ascii', pos, end).split(' ');
    check(info.length === 3 && info[1] === 'blob', 'Expected a public text blob for ' + p);
    pos = end + 1;
    let text = new TextDecoder('utf8', { fatal: true, ignoreBOM: true }).decode(
      blobs.subarray(pos, pos + Number(info[2])),
    );
    pos += Number(info[2]);
    check(blobs[pos++] === 10, 'Truncated Git blob for ' + p);
    if (name === 'prose') text = text.replace(/^ *\x60{3}.*?^ *\x60{3}[ \t]*$/gms, '');
    const lines = text.split(/\r\n|[\r\n\v\f\x1c-\x1e\x85\u2028\u2029]/);
    if (lines.at(-1) === '') lines.pop();
    for (const line of lines) if (!/<\||\|>|\0/.test(line)) pieces.push(line);
    pieces.push('');
  }
  return pieces.join('\n');
}
export function* build(v, suite, name, base, source) {
  let raw = v.tokenize(source);
  for (const [size, depth] of [
    [512, 10],
    [32768, 50],
    [65536, 90],
  ]) {
    const extra = {},
      key = 'Orchid-' + size,
      value = hash(base + key).slice(0, 12),
      offset = Math.round((depth * size) / 100);
    let header = 'Read the following excerpt.\n\n',
      question;
    if (name === 'prose') question = 'Summarize the technical guidance and explain its main tradeoffs.';
    else if (name === 'code')
      question = 'Explain how this implementation works and identify its main invariants.';
    else {
      question = 'What is the inventory code for ' + key + '? Return only the code.';
      const cut = offset - v.tokenize('<|turn>user\n' + header, true).length - 1;
      header += v.decode(raw.slice(0, cut)) + '\n\n' + key + ' inventory code: ' + value + '\n\n';
      raw = raw.slice(cut);
      Object.assign(extra, { target_percent: depth, key_token: offset });
    }
    const tail = '\n\n' + question,
      path = join(suite, name + '-' + size + '.txt');
    let n = size - v.tokenize('<|turn>user\n' + header + tail + '<turn|>\n<|turn>model\n', true).length,
      text,
      tokens;
    for (let i = 0; i < 8; i++) {
      check(n > 0 && n <= raw.length, path + ' insufficient distinct source');
      fs.writeFileSync(path, header + v.decode(raw.slice(0, n)) + tail);
      text = workload(suite, name, size);
      tokens = v.tokenize(text, true);
      if (tokens.length === size) break;
      n += size - tokens.length;
    }
    check(tokens.length === size, path + ' cannot match exact length');
    const chunks = new Set();
    for (let i = 0; i < size; i += 32) chunks.add(tokens.slice(i, i + 32).join(','));
    check(
      new Set(tokens).size >= 80 && chunks.size >= Math.floor(size / 40),
      path + ' insufficient diversity',
    );
    if (name === 'retrieval')
      check(
        text.split(key).length === 3 &&
          text.split(value).length === 2 &&
          equal(v.tokenize(text.split(key)[0], true), tokens.slice(0, offset)),
        path + ' ambiguous or misplaced lookup key',
      );
    raw = raw.slice(n);
    yield { path, text, tokens, extra };
  }
}
cli(import.meta, (argv) => {
  const a = options(argv, ['root', 'model'], { out: null }),
    root = resolve(a.root),
    model = resolve(a.model),
    out = resolve(a.out || join(root, 'heldout'));
  check(!fs.existsSync(out), 'Choose an unused output directory');
  const { base, upstream } = json(join(ROOT, 'integration/llama/manifest.json')),
    record = json(join(root, 'integration.json')),
    manifest = { base, upstream, cases: {} };
  const v = new Vocab(root, model);
  fs.mkdirSync(dirname(out), { recursive: true });
  const tmp = fs.mkdtempSync(join(dirname(out), '.fyodor-inputs-'));
  try {
    for (const name of CASES)
      for (const { path, text, tokens, extra } of build(
        v,
        tmp,
        name,
        base,
        sources(record.control, base, name),
      )) {
        console.log('Checking', basename(path));
        for (const folder of ['stock/bin', 'fork/bin', 'c23'])
          check(
            equal(encode(join(root, folder, 'fyodor-trial' + EXE), model, text), tokens),
            path + ' ' + folder + ' tokenizer mismatch',
          );
        manifest.cases[basename(path)] = {
          tokens: tokens.length,
          ids_sha256: ids_hash(tokens),
          body_sha256: digest(path),
          ...extra,
        };
      }
    save(join(tmp, 'manifest.json'), manifest);
    fs.renameSync(tmp, out);
  } finally {
    if (fs.existsSync(tmp)) fs.rmSync(tmp, { recursive: true });
  }
  console.log('Verified nine candidate inputs in', out);
});
