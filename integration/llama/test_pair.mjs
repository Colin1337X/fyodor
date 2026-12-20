// Run upstream quantization, RoPE and GGUF tests on both pinned CPU builds.
import { mkdtempSync, rmSync } from 'node:fs';
import { delimiter, join, resolve } from 'node:path';
import { EXE, cli, json, options } from '../../scripts/bench_common.mjs';
import { run, useKit } from '../../scripts/bootstrap_decode.mjs';

cli(import.meta, argv => {
  const root = resolve(options(argv, ['root']).root);
  const data = json(join(root, 'integration.json'));
  useKit();
  for (const [build, src] of [['stock', data.control], ['fork', data.fork]]) {
    const out = join(root, build), lib = join(out, EXE ? 'ggml/src' : 'bin');
    const env = { ...process.env, PATH: join(out, 'bin') + delimiter + process.env.PATH };
    const tmp = mkdtempSync(join(root, 'fyodor-ggml-'));
    try {
      for (const name of ['test-quantize-fns', 'test-rope', 'test-gguf']) {
        const exe = join(tmp, name + EXE);
        console.log('Building', build, name);
        run('g++', ['-O3', '-std=c++17', '-DGGML_SHARED', '-I' + join(src, 'ggml/include'),
          join(src, 'tests', name + '.cpp'), '-L' + lib, '-lggml', '-lggml-cpu', '-lggml-base',
          ...(EXE ? [] : ['-Wl,-rpath,' + lib]), '-o', exe]);
        run(exe, [], { cwd: tmp, env, timeout: 120000 });
        console.log('Passed', build, name);
      }
    } finally { rmSync(tmp, { recursive: true, force: true }); }
  }
});
