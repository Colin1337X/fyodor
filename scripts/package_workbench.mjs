// Assemble an unsigned Windows workbench from the completed native and CUDA builds.
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import {
  copyFileSync, createReadStream, existsSync, mkdirSync, readdirSync, readFileSync,
} from 'node:fs';
import { basename, delimiter, extname, join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { checkResource, checkResourceTree } from './package_resources.mjs';

const repo = resolve(import.meta.dirname, '..');
const kit = join(repo, '.tools/w64devkit/bin');
const usage = `Usage: node scripts/package_workbench.mjs --root DIR --out DIR [--desktop EXE] [--server DIR]

Assemble an unsigned Windows workbench.
  --root DIR      Run directory containing cuda23, split, parity and integration.json
  --out DIR       Destination for the workbench
  --desktop EXE   Include the Tauri executable and desktop split libraries
  --no-companions     Omit the agent, Neutrino, and their companion launcher
  --server DIR    Server distribution (default .tools/llama-b10809-cuda)
  -h, --help      Show this help`;

function stage(source, folder, name = basename(source)) {
  checkResource(source);
  mkdirSync(folder, { recursive: true });
  copyFileSync(source, join(folder, name));
}

function readJson(file) {
  return JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, ''));
}

async function buildChat(root, destination) {
  const stock = join(root, 'parity/stock');
  const record = readJson(join(stock, 'build.json'));
  const { control } = readJson(join(root, 'integration.json'));
  const revision = execFileSync('git', ['-C', control, 'rev-parse', 'HEAD'], {
    encoding: 'utf8', windowsHide: true,
  }).trim();
  if (revision !== record.revision) throw new Error('Use the matching upstream checkout');

  // Hash the same pinned DLLs as the baseline without buffering large CUDA libraries.
  for (const [name, sha] of Object.entries(record.dlls)) {
    if (name === 'mtmd.dll') continue;
    if (/[\\/:]/.test(name) || !name.endsWith('.dll')) {
      throw new Error(`Invalid stock DLL name ${name}`);
    }
    const source = join(stock, name);
    const hash = createHash('sha256');
    for await (const chunk of createReadStream(source)) hash.update(chunk);
    if (hash.digest('hex') !== sha) throw new Error(`Stock DLL mismatch at ${name}`);
    stage(source, destination);
  }
  stage(join(control, 'LICENSE'), destination, 'llama-license.txt');
  execFileSync(join(kit, 'g++.exe'), [
    '-std=c++17', '-Wall', '-Wextra', '-Werror', '-O3', '-static', '-municode',
    '-DLLAMA_SHARED', '-DGGML_SHARED', '-I' + join(control, 'include'),
    '-I' + join(control, 'ggml/include'), join(repo, 'integration/llama/chat.cpp'),
    join(destination, 'llama.dll'), join(destination, 'ggml.dll'),
    join(destination, 'ggml-base.dll'), '-o', join(destination, 'fyodor-llama.exe'),
  ], {
    env: { ...process.env, PATH: kit + delimiter + process.env.PATH },
    stdio: 'inherit', windowsHide: true,
  });
}

function stageSplit(source, destination) {
  for (const name of readdirSync(source)) {
    if (['.dll', '.txt'].includes(extname(name))) stage(join(source, name), destination);
  }
}

async function packageWorkbench({ root, out, desktop, server, 'no-companions': noCompanions }) {
  const target = join(out, 'backend');
  if (noCompanions && (existsSync(join(target, 'companions')) || existsSync(join(out,'Start-Fyodor-Companion.cmd')))) {
    throw new Error('Use a fresh output folder without previously staged companions.');
  }
  if (existsSync(join(target, 'fyodor-train-bridge.exe')) || existsSync(join(target, 'training'))) {
    throw new Error(`Select a clean output folder. A previous training runtime is still present in ${target}`);
  }
  const companions = join(target, 'companions');
  if (existsSync(companions) && readdirSync(companions).some(name =>
    /^(?:venv|\.venv|__pycache__|node(?:\.exe)?)$|\.py[co]?$/i.test(name))) {
    throw new Error('Use a clean output folder. A previous companion runtime is still present.');
  }
  if (existsSync(out)) checkResourceTree(out);
  const binaries = readdirSync(server);
  if (!binaries.includes('llama-server.exe')) throw new Error('Missing llama-server.exe');

  // A pre-migration CLI still launches the old scripts, even if the new files
  // are present. Check the literal paths compiled into both launchers.
  for (const name of ['fyodor.exe', 'fyodor-tui.exe']) {
    const binary = readFileSync(join(root, 'cuda23', name));
    if (['fyodor_agent.py', 'neutrino_fyodor.py'].some(file => binary.includes(file))) {
      throw new Error('Rebuild cuda23/' + name + ' to remove the previous companion runtime.');
    }
    if (!noCompanions && !['fyodor_agent.mjs', 'neutrino_fyodor.mjs'].every(file => binary.includes(file))) {
      throw new Error('Rebuild cuda23/' + name + ' with NYA_ENABLE_COMPANIONS=ON before packaging.');
    }
  }

  for (const tool of noCompanions ? ['TUI', 'CLI'] : ['TUI', 'CLI', 'Companion']) {
    stage(join(repo, 'scripts', `Start-Fyodor-${tool}.cmd`), out);
  }
  if (!noCompanions) {
    for (const name of ['fyodor_agent.mjs', 'fyodor_desktop_tools.mjs', 'neutrino_fyodor.mjs', 'fyodor_desktop_win32.cs', 'Fyodor-Companion.ps1']) {
      stage(join(repo, 'scripts', name), join(target, 'companions'));
    }
  }
  for (const name of ['fyodor', 'fyodor-tui', 'fyodor-train', 'fyodor-backend', 'fyodor-plan', 'fyodor-bench']) {
    stage(join(root, 'cuda23', name + '.exe'), target);
  }
  for (const name of binaries) {
    if (/^cublas.*64_.*\.dll$/i.test(name)) stage(join(server, name), target);
  }
  const split = join(root, 'split/desktop-snow');
  stageSplit(join(split, 'backend'), target);
  // Split bundles can carry notices for older builds. Use this revision's copies.
  for (const notice of ['theme-licenses.txt', 'font-licenses.txt']) {
    stage(join(repo, 'frontend/public', notice), target);
  }
  await buildChat(root, join(target, 'llama.cpp'));

  const serverOut = join(target, 'llama-server');
  for (const name of binaries) {
    if (name.startsWith('LICENSE') || name === 'llama-server.exe' ||
        name === 'llama-server-impl.dll' || (extname(name) === '.dll' && !name.endsWith('-impl.dll'))) {
      stage(join(server, name), serverOut);
    }
  }
  stage(join(target, 'llama.cpp/llama-license.txt'), serverOut);
  if (desktop) {
    stage(desktop, out, 'fyodor-desktop.exe');
    stageSplit(join(split, 'llama'), join(out, 'llama'));
    stage(join(repo, 'scripts/Start-Fyodor-Split.cmd'), out);
  }
  for (const [source, name] of [
    ['backend/TUI.md', 'Terminal.md'],
    ['backend/training/README.md', 'Training.md'],
    ['backend/training/native-31b.json'],
    ['backend/training/native-5060-ti.json'],
    ['backend/training/QLORA.md'],
    ['backend/training/qlora-31b.json'],
    ['backend/RESOURCE_CLIENT.md', 'Command-line.md'],
    ['docs/agent.md', 'Agent.md'],
    ['docs/neutrino.md', 'Neutrino.md'],
    ['docs/sillytavern.md', 'SillyTavern.md'],
    ['backend/training/BENCHMARK.md'],
    ['backend/training/rtx-5060-ti.json'],
  ]) stage(join(repo, source), out, name);
  console.log('Staged', target);
}

function options() {
  const { values } = parseArgs({
    options: {
      root: { type: 'string' },
      out: { type: 'string' },
      desktop: { type: 'string' },
      'no-python': { type: 'boolean' }, // legacy spelling
      'no-companions': { type: 'boolean' },
      server: { type: 'string', default: join(repo, '.tools/llama-b10809-cuda') },
      help: { type: 'boolean', short: 'h' },
    },
  });
  if (values['no-python']) values['no-companions'] = true;
  if (values.help) return;
  if (!values.root || !values.out) throw new Error('Both --root and --out are required');
  return { ...values, root: resolve(values.root), out: resolve(values.out) };
}

let args;
try {
  args = options();
  if (args) await packageWorkbench(args);
  else console.log(usage);
} catch (error) {
  console.error(error.message);
  if (!args) console.error(usage);
  process.exitCode = args ? 1 : 2;
}
