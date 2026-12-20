// Offline PE verification for the pinned Windows CUDA runtime and mtmd pairing.
import { readdirSync, writeFileSync } from 'node:fs';
import { basename, dirname, join, resolve } from 'node:path';
import { check, cli, digest, exec, json, options, save } from '../../../scripts/bench_common.mjs';
import { git, manifest } from '../../../scripts/bootstrap_decode.mjs';

function imports(text) {
  const modules = new Map();
  let symbols;
  for (const line of text.split(/\r?\n/)) {
    const lib = /^    (.+?\.dll)$/i.exec(line)?.[1].toLowerCase();
    if (lib) {
      if (!modules.has(lib)) modules.set(lib, new Set());
      symbols = modules.get(lib);
    } else if (symbols) {
      const symbol = /^\s{6,}[A-F0-9]+\s+(\S+)$/.exec(line)?.[1];
      if (symbol) symbols.add(symbol);
    }
  }
  return modules;
}

function includes(actual, expected, label) {
  for (const key of expected) check(actual.has(key), label + ' missing ' + key);
}

export function verify(root, output, dump) {
  const { control, fork } = json(join(root, 'integration.json'));
  const bin = join(output, 'build/bin'), forkBin = join(root, 'cuda-fork-build/build/bin');
  const source = git(control, 'rev-parse', 'HEAD'), ggml = git(control, 'rev-parse', 'HEAD:ggml');
  check(!git(control, 'status', '--porcelain'), 'Dirty control checkout');
  check(source === manifest.base && source === git(fork, 'rev-parse', 'HEAD'), 'Unexpected source revision');
  check(ggml === git(fork, 'rev-parse', 'HEAD:ggml'), 'Mismatched GGML revision');
  check(!git(fork, 'status', '--porcelain', '--', 'ggml'), 'Dirty GGML checkout');

  const names = file => new Set(Array.from(dump(file, 'exports').matchAll(
    /^\s+\d+\s+[0-9A-F]+\s+[0-9A-F]{8}\s+(\S+)/gm), m => m[1]));
  const files = new Map(readdirSync(bin).filter(n => /\.dll$/i.test(n)).map(n => [n.toLowerCase(), join(bin, n)]));
  includes(files, ['llama.dll', 'mtmd.dll', 'ggml.dll', 'ggml-base.dll', 'ggml-cpu.dll', 'ggml-cuda.dll',
    'cublas64_13.dll', 'cublaslt64_13.dll', 'cudart64_13.dll'], 'Stock build');
  const exports = new Map(Array.from(files, ([n, file]) => [n, names(file)]));
  const llama = exports.get('llama.dll'), mtmd = exports.get('mtmd.dll');
  includes(llama, ['llama_model_load_from_file', 'llama_decode', 'llama_get_embeddings_nextn_ith',
    'llama_memory_seq_rm'], 'llama.dll');
  includes(mtmd, ['mtmd_init_from_file', 'mtmd_support_vision', 'mtmd_free'], 'mtmd.dll');
  check(![...llama].some(k => /fyodor/i.test(k)), 'Stock llama.dll contains Fyodor exports');
  const forkExports = names(join(forkBin, 'llama.dll'));
  includes(forkExports, llama, 'Fork llama.dll');
  const extra = [...forkExports].filter(n => !llama.has(n)).sort();
  console.log('Unmodified stock C/C++ exports:', llama.size);
  console.log('Additional fork exports:', extra);

  let linked = 0;
  const hashes = {};
  for (const n of [...files.keys()].sort()) {
    const file = files.get(n), name = basename(file);
    hashes[name] = digest(file);
    if (/^(ggml|cublas|cudart)/.test(n)) check(hashes[name] === digest(join(forkBin, name)), 'DLL mismatch ' + name);
    for (const [lib, symbols] of imports(dump(file, 'imports'))) {
      if (!files.has(lib)) continue;
      check(symbols.size, 'No symbols found for ' + n + ' importing ' + lib);
      includes(exports.get(lib), symbols, n + ' imports from ' + lib);
      console.log(n, 'imports', symbols.size, 'symbols from', lib);
      if (lib === 'llama.dll') includes(forkExports, symbols, 'Fork llama.dll');
      linked += symbols.size;
    }
  }
  console.log('Validated', linked, 'local imports');
  console.log('All stock dependencies match cached GGML and NVIDIA DLLs byte for byte.');
  return { source, ggml, hashes, stock_exports: llama.size, mtmd_exports: mtmd.size,
    local_imports: linked, extra_fork_exports: extra };
}

cli(import.meta, argv => {
  const args = options(argv, ['root', 'output']);
  const output = resolve(args.output);
  const result = verify(resolve(args.root), output, (file, mode) => {
    const data = exec('dumpbin.exe', ['/nologo', '/' + mode, file]);
    if (dirname(file) === join(output, 'build/bin')) writeFileSync(join(output, basename(file) + '.' + mode), data);
    return data;
  });
  save(join(output, 'verified.json'), result);
});
