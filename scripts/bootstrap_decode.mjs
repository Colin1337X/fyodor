// Create or verify a local pinned fork and a clean control. Never reset an existing checkout.
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { delimiter, dirname, join, resolve } from 'node:path';
import { ROOT, EXE, check, cli, digest, exec, hash, json, options, read, save } from './bench_common.mjs';

const here = join(ROOT, 'integration/llama');
const patch = join(here, 'fyodor.patch');
export const manifest = json(join(here, 'manifest.json'));
const { base } = manifest;
export const git = (src, ...args) => exec('git', ['-C', src, ...args]).trim();
export const run = (exe, args, settings = {}) => exec(exe, args, { stdio: 'inherit', ...settings });

export function useKit() {
  const kit = join(ROOT, '.tools/w64devkit/bin');
  if (EXE && existsSync(kit)) process.env.PATH = kit + delimiter + process.env.PATH;
}

export function trees(root, stock, verify = false) {
  const fork = join(root, 'llama-fyodor');
  check(hash(read(patch).replaceAll('\r\n', '\n')) === manifest.fork_patch_sha256, 'Patch checksum mismatch');
  if (verify) {
    check(existsSync(fork) && existsSync(stock) && git(fork, 'status', '--porcelain'),
      'Missing patched fork or control. Run bootstrap_decode.mjs without --check first.');
  }
  if (!existsSync(fork)) {
    run('git', ['clone', '--filter=blob:none', '--no-checkout', manifest.upstream, fork]);
    git(fork, 'switch', '-c', manifest.fork_branch, base);
  }
  check(git(fork, 'rev-parse', 'HEAD') === base && git(fork, 'rev-parse', '--is-shallow-repository') === 'false',
    'Expected a full history checkout at the pinned base. Use a fresh --root.');
  if (!existsSync(stock)) {
    mkdirSync(dirname(stock), { recursive: true });
    git(fork, 'worktree', 'add', '--detach', stock, base);
  }
  check(git(stock, 'rev-parse', 'HEAD') === base && !git(stock, 'status', '--porcelain'),
    'Control must be a clean checkout of the pinned SHA');
  if (!verify && !git(fork, 'status', '--porcelain')) {
    git(fork, 'apply', '--check', patch);
    git(fork, 'apply', patch);
  }
  git(fork, 'apply', '--reverse', '--check', patch);
  check(!git(fork, 'diff', '--cached', '--name-only'), 'Refusing staged changes in fork. Use a fresh --root.');

  // Seed a temporary index from the real one to preserve unchanged file stat data.
  const tmp = mkdtempSync(join(tmpdir(), 'fyodor-index-'));
  try {
    const env = { ...process.env, GIT_INDEX_FILE: join(tmp, 'index') };
    copyFileSync(git(fork, 'rev-parse', '--path-format=absolute', '--git-path', 'index'), env.GIT_INDEX_FILE);
    exec('git', ['-C', fork, 'apply', '--cached', patch], { env });
    exec('git', ['-C', fork, 'diff', '--exit-code', '--quiet'], { env });
    check(!exec('git', ['-C', fork, 'ls-files', '-o', '--exclude-standard'], { env }),
      'Unexpected untracked files in the fork. Use a fresh --root.');
  } finally { rmSync(tmp, { recursive: true, force: true }); }
  return fork;
}

function build(source, out, jobs, flags, targets) {
  const generator = EXE ? 'MinGW Makefiles' : 'Unix Makefiles';
  run('cmake', ['-S', source, '-B', out, '-G', generator, '-DCMAKE_BUILD_TYPE=Release', ...flags]);
  run('cmake', ['--build', out, '--parallel', jobs, '--target', ...targets]);
}

cli(import.meta, argv => {
  const args = options(argv, ['root'], {
    control: join(homedir(), '.codex/worktrees/fyodor-control/llama.cpp'), jobs: 4, check: false, cuda: false,
  });
  check(args.jobs >= 1 && args.jobs <= 32, 'Use 1 to 32 build jobs');
  const root = resolve(args.root), control = resolve(args.control);
  if (!args.check) mkdirSync(root, { recursive: true });
  useKit();
  const fork = trees(root, control, args.check);
  if (args.check) {
    console.log('Source pair verified', base);
    return;
  }
  const compiler = exec('gcc', ['--version']).split(/\r?\n/)[0];
  exec('g++', ['--version']);
  process.env.CC = 'gcc';
  process.env.CXX = 'g++';
  const flags = ['-DNYA_C_STANDARD=23', '-DNYA_WARNINGS_AS_ERRORS=ON'];
  const native = ['fyodor', 'fyodor-tui', 'fyodor-backend', 'fyodor-train', 'fyodor-plan', 'fyodor-trial', 'fyodor-bench'];
  build(ROOT, join(root, 'c23'), args.jobs, [...flags, '-DNYA_ENABLE_CUDA=OFF'], native);
  if (args.cuda) {
    const cuda = [...flags, '-DNYA_ENABLE_CUDA=ON'];
    for (const name of ['NYA_CUDA_INCLUDE_DIR', 'NYA_NVRTC_INCLUDE_DIR', 'NYA_CUDA_NVRTC_LIBRARY']) {
      if (process.env[name]) cuda.push('-D' + name + '=' + process.env[name]);
    }
    build(ROOT, join(root, 'cuda23'), args.jobs, cuda, native);
    check(read(join(root, 'cuda23/backend/CMakeFiles/nya-engine.dir/flags.make')).includes('NYA_ENABLE_CUDA'),
      'CUDA SDK headers missing. Native CPU build remains usable.');
  }

  const shared = ['-DLLAMA_BUILD_COMMON=OFF', '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_TOOLS=OFF',
    '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_BUILD_SERVER=OFF', '-DGGML_OPENMP=OFF',
    '-DGGML_NATIVE=OFF', '-DGGML_AVX2=ON', '-DBUILD_SHARED_LIBS=ON'];
  const decode = join(ROOT, 'backend/decode');
  for (const [kind, src] of [['stock', control], ['fork', fork]]) {
    const out = join(root, kind), bin = join(out, 'bin');
    const opts = [...shared];
    if (kind === 'fork') opts.push('-DLLAMA_FYODOR_DECODE=' + decode);
    build(src, out, args.jobs, opts, ['llama']);
    const link = EXE ? ['-L' + join(out, 'src'), '-lllama'] : ['-L' + bin, '-lllama', '-Wl,-rpath,' + bin];
    run('gcc', ['-std=c23', '-Wall', '-Wextra', '-Werror', '-O3', '-DFY_LLAMA', '-DLLAMA_SHARED',
      EXE ? '-municode' : '-D_POSIX_C_SOURCE=200809L', ...(kind === 'fork' ? ['-DFY_FORK'] : []),
      '-I' + join(src, 'include'), '-I' + join(src, 'ggml/include'), join(ROOT, 'backend/core/decode_trial.c'),
      ...link, '-o', join(bin, 'fyodor-trial' + EXE)]);
  }
  const files = readdirSync(decode, { withFileTypes: true }).filter(p => p.isFile()).map(p => p.name).sort();
  save(join(root, 'integration.json'), {
    ...manifest, control, fork, fyodor_checkout: git(ROOT, 'rev-parse', 'HEAD'), compiler,
    shared_flags: shared, shared_sha256: Object.fromEntries(files.map(f => [f, digest(join(decode, f))])),
  });
});
