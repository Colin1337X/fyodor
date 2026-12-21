// Package only the source needed by each installer from an immutable Git tree.
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { chmodSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const [platform, output, revision = 'HEAD'] = process.argv.slice(2);
if (!['linux', 'macos', 'windows'].includes(platform) || !output || !/^(HEAD|[a-f0-9]{40})$/.test(revision)) {
  throw new Error('Usage: node scripts/source-install/package.mjs linux|macos|windows OUTPUT_DIRECTORY [git tree ID]');
}
const git = (...args) => execFileSync('git', ['-c', 'core.autocrlf=false', ...args],
  { cwd: resolve(import.meta.dirname, '../..'), maxBuffer: 128 * 1024 * 1024 });
const tree = git('rev-parse', '--verify', revision + '^{tree}').toString().trim();
const { version } = JSON.parse(git('show', tree + ':frontend/package.json'));
if (!/^\d+\.\d+\.\d+$/.test(version)) throw new Error('Unexpected release version');
const nativeHeader = git('show', tree + ':backend/include/nya.h').toString();
const engineVersion = ['MAJOR', 'MINOR', 'PATCH'].map(part =>
  nativeHeader.match(new RegExp('^#define NYA_VERSION_' + part + ' ([0-9]+)$', 'm'))?.[1]).join('.');
if (engineVersion !== version) throw new Error('Native engine version differs from desktop release');
const files = [
  'CMakeLists.txt', 'LICENSE', 'backend/CMakeLists.txt', 'backend/cmake', 'backend/core',
  'backend/decode', 'backend/include', 'backend/training', 'backend/tui', 'backend/vendor',
  'backend/tests/native_http.mjs', 'frontend/app-icon.svg', 'frontend/index.html',
  'frontend/package.json', 'frontend/package-lock.json', 'frontend/public', 'frontend/scripts',
  'frontend/src', 'frontend/vite.config.js', 'frontend/src-tauri/build.rs', 'frontend/src-tauri/src',
  'frontend/src-tauri/icons', 'frontend/src-tauri/capabilities', 'frontend/src-tauri/Cargo.lock',
  'frontend/src-tauri/Cargo.toml', 'frontend/src-tauri/tauri.conf.json', 'frontend/src-tauri/tauri.macos.conf.json',
  'scripts/neutrino_fyodor.mjs', 'scripts/fyodor_agent.mjs', 'scripts/fyodor_desktop_tools.mjs',
  'scripts/fyodor_desktop_win32.cs', 'scripts/Fyodor-Companion.ps1', 'scripts/package_resources.mjs',
  'scripts/function_atlas/template.html', 'scripts/function_atlas/atlas.js', 'scripts/function_atlas/snapshot.json.gz',
  'scripts/release/smoke-backend.mjs', 'scripts/release/taffy-runtime.mjs',
  'integration/llama/build_taffy.mjs', 'integration/llama/taffy_cuda.mjs',
  'integration/llama/manifest.json', 'integration/llama/fyodor.patch',
];
if (platform === 'windows') {
  files.push('scripts/installer/compile.ps1', 'frontend/src-tauri/tauri.windows.conf.json', 'CUDA', 'optcpp');
} else {
  if (platform === 'linux') files.push('CUDA');
  files.push('scripts/source-install/install.sh', 'scripts/source-install/cpu.sh',
    'scripts/source-install/' + platform + '.sh');
}
const entries = git('ls-tree', '-rz', tree, '--', ...files).toString().split('\0').filter(Boolean);
for (const entry of entries) {
  if (!entry.startsWith('100') || /\.(exe|dll|so|dylib|gguf|jks|pem|key|py|node|apk)$/i.test(entry)) {
    throw new Error('Unexpected source input ' + entry);
  }
}
const destination = resolve(output);
mkdirSync(destination, { recursive: true });
if (platform === 'windows') {
  // The WPF bootstrapper already implements extraction and integrity checks.
  const zip = git('archive', '--format=zip', tree, '--', ...files);
  const name = 'Fyodor-' + version + '-windows-x64-source.zip';
  writeFileSync(join(destination, name), zip);
  console.log(name, entries.length, 'source files. SHA-256', createHash('sha256').update(zip).digest('hex'));
  process.exit(0);
}
const payload = git('archive', '--format=tar.gz', '--prefix=source/', tree, '--', ...files);
const digest = createHash('sha256').update(payload).digest('hex');
const linux = platform === 'linux';
const name = 'Fyodor-' + version + '-' + platform + '-source-installer';
const header = `#!/usr/bin/env bash
# Fyodor ${version} from Git tree ${tree}. Run with --help for setup options.
set -eo pipefail
[[ $(uname -s) == ${linux ? 'Linux' : 'Darwin'} ]] || { echo 'Use the installer for your operating system.' >&2; exit 1; }
scratch=$(mktemp -d "\${TMPDIR:-/tmp}/fyodor-src.XXXXXXXX")
cleanup() {
  if [[ -n "$scratch" && "$scratch" == */fyodor-src.???????? ]]; then rm -rf -- "$scratch"; fi
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM
archive="$scratch/source.tar.gz"
awk '/^__FYODOR_SOURCE__$/ {found=1; next} found {print}' "$0" | base64 ${linux ? '--decode' : '-D'} > "$archive"
digest=$(${linux ? 'sha256sum' : 'shasum -a 256'} < "$archive")
[[ \${digest%% *} == '${digest}' ]] || { echo 'Damaged Fyodor source archive.' >&2; exit 1; }
tar -xzf "$archive" -C "$scratch"
export FY_SOURCE_ROOT="$scratch/source" FY_SOURCE_VERSION='${version}' FY_SOURCE_PLATFORM='${platform}'
bash "$FY_SOURCE_ROOT/scripts/source-install/install.sh" "$@"
exit 0
__FYODOR_SOURCE__
`;
const temporary = mkdtempSync(join(tmpdir(), 'fyodor-pack-'));
try {
  const file = linux ? join(destination, name + '.sh') : join(temporary, 'Install Fyodor.command');
  writeFileSync(file, header + payload.toString('base64').match(/.{1,76}/g).join('\n') + '\n');
  chmodSync(file, 0o755);
  if (!linux) {
    const zip = join(destination, name + '.zip');
    rmSync(zip, { force: true });
    execFileSync('zip', ['-q', '-j', zip, file]);
  }
  console.log(name, entries.length, 'source files. Payload SHA-256', digest);
} finally {
  rmSync(temporary, { recursive: true, force: true });
}
