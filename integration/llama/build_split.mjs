// Link the Windows split driver to a matching CUDA llama.cpp build.
import { mkdirSync, readdirSync, statSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { ROOT, check, cli, digest, json, options, save } from '../../scripts/bench_common.mjs';
import { git, manifest, run, trees, useKit } from '../../scripts/bootstrap_decode.mjs';

cli(import.meta, argv => {
  const args = options(argv, ['root'], { engine: 'fork', bin: null, source: null });
  const root = resolve(args.root), engine = args.engine;
  check(['fork', 'b10809', 'stock'].includes(engine), 'Choose fork, b10809 or stock');
  check(process.platform === 'win32', 'This build uses Windows DLLs and the MinGW compiler');
  const paths = json(join(root, 'integration.json'));
  const release = engine === 'b10809';
  const src = resolve(args.source ?? (release ? join(ROOT, '.tools/reference-llama-b10809')
    : paths[engine === 'fork' ? 'fork' : 'control']));
  const lib = resolve(args.bin ?? (release ? join(ROOT, '.tools/llama-b10809-cuda')
    : join(root, 'cuda-' + engine + '-build/build/bin')));
  if (!release) {
    check(git(src, 'rev-parse', 'HEAD') === manifest.base, 'Unexpected source revision');
    trees(root, resolve(paths.control), true);
  }
  for (const name of ['llama.dll', 'ggml.dll', 'ggml-base.dll', 'ggml-cuda.dll']) {
    check(statSync(join(lib, name), { throwIfNoEntry: false })?.isFile(), 'Missing ' + join(lib, name));
  }
  const out = join(root, 'split', engine);
  mkdirSync(out, { recursive: true });
  useKit();
  const source = join(ROOT, 'backend/core/decode_trial.c'), driver = join(out, 'fyodor-split.exe');
  const flags = ['-std=c23', '-Wall', '-Wextra', '-Werror', '-O3', '-municode', '-DFY_LLAMA',
    '-DFY_SPLIT', '-DLLAMA_SHARED', '-DGGML_SHARED'];
  if (release) flags.push('-DFY_LLAMA_10809');
  if (engine === 'fork') flags.push('-DFY_FORK');
  run('gcc', [...flags, '-I' + join(src, 'include'), '-I' + join(src, 'ggml/include'), '-I' + join(ROOT, 'backend/decode'),
    source, join(lib, 'llama.dll'), join(lib, 'ggml.dll'), join(lib, 'ggml-base.dll'), '-o', driver]);
  const names = readdirSync(lib).filter(name => /^(llama\.|ggml|cublas|cudart|libomp).*dll$/i.test(name)).sort();
  save(join(out, 'driver.json'), {
    engine, library_dir: lib, flags, driver_sha256: digest(driver), source_sha256: digest(source),
    integration: release ? null : manifest, libraries: Object.fromEntries(names.map(name => [name, digest(join(lib, name))])),
  });
  console.log(driver);
});
