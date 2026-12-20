// Compile the same harness against pinned stock, fork and experimental CPU DLLs.
import { copyFileSync, existsSync, mkdirSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { ROOT, check, cli, digest, equal, exec, json, options, save } from '../../scripts/bench_common.mjs';
import { manifest, run, trees, useKit } from '../../scripts/bootstrap_decode.mjs';

const here = import.meta.dirname;
const sources = ['parity_driver.cpp', 'mtp_greedy.h', 'parity_aux.h'];
const libraries = ['llama.dll', 'mtmd.dll', 'ggml.dll', 'ggml-base.dll', 'ggml-cpu.dll', 'ggml-cuda.dll',
  'cudart64_13.dll', 'cublas64_13.dll', 'cublasLt64_13.dll'];

function build(root, variant, info) {
  const fork = variant !== 'stock';
  const src = info[fork ? 'fork' : 'control'];
  const stock = join(root, 'cuda-stock-build/build/bin');
  const lib = fork ? join(root, 'cuda-fork-build/build/bin') : stock;
  const out = join(root, 'parity', variant);
  mkdirSync(out, { recursive: true });
  const inputs = Object.fromEntries(sources.map(name => [name, digest(join(here, name))]));
  const dlls = {};
  for (const name of libraries) {
    const cpu = variant === 'zen' && name === 'ggml-cpu.dll';
    const source = cpu ? join(root, 'cuda-zen-build/build/bin', name) : join(name === 'llama.dll' ? lib : stock, name);
    const key = digest(source);
    if (fork && !cpu && name !== 'llama.dll' && name !== 'mtmd.dll') {
      check(key === digest(join(lib, name)), 'Unequal shared runtime ' + name);
    }
    const dest = join(out, name);
    if (!existsSync(dest) || digest(dest) !== key) copyFileSync(source, dest);
    check(digest(dest) === key, 'Runtime copy mismatch at ' + name);
    dlls[name] = key;
  }
  const flags = ['-std=c++17', '-Wall', '-Wextra', '-Werror', '-O3', '-static', '-municode',
    '-DLLAMA_SHARED', '-DGGML_SHARED', '-DMTMD_SHARED'];
  if (fork) flags.push('-DFY_FORK');
  const exe = join(out, 'parity.exe');
  const includes = [join(src, 'include'), join(src, 'ggml/include'), join(src, 'tools/mtmd'), join(ROOT, 'backend/decode')];
  run('g++', [...flags, ...includes.map(path => '-I' + path), join(here, sources[0]),
    ...['mtmd.dll', 'llama.dll', 'ggml.dll', 'ggml-base.dll'].map(name => join(out, name)), '-o', exe]);
  save(join(out, 'build.json'), {
    engine: variant, revision: manifest.base, patch: fork ? manifest.fork_patch_sha256 : null,
    executable: digest(exe), sources: inputs, dlls, flags, compiler: exec('g++', ['--version']).split(/\r?\n/)[0],
  });
  console.log(exe);
}

cli(import.meta, argv => {
  const args = options(argv, ['root'], {}, '--root PATH (stock|fork|zen) ...');
  check(args._.length && args._.every(v => ['stock', 'fork', 'zen'].includes(v)), 'Specify stock, fork or zen');
  const root = resolve(args.root), info = json(join(root, 'integration.json'));
  for (const [key, value] of Object.entries(manifest)) {
    check(equal(info[key], value), 'Incorrect checkout ' + key);
  }
  useKit();
  trees(root, resolve(info.control), true);
  for (const engine of args._) build(root, engine, info);
});
