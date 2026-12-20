// Local file watcher. No HTTP server or login task is installed.
import { execFile, execFileSync, spawn } from 'node:child_process';
import { createHash, randomUUID } from 'node:crypto';
import {
  closeSync,
  existsSync,
  lstatSync,
  mkdirSync,
  mkdtempSync,
  openSync,
  readFileSync,
  renameSync,
  rmSync,
  statSync,
  unlinkSync,
  watch,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, extname, join, resolve } from 'node:path';
import { setTimeout as wait } from 'node:timers/promises';
import { promisify } from 'node:util';
import { gzipSync } from 'node:zlib';
import { mirrorStatus, mirrorTarget, publishMirror } from './mirror.mjs';

const src = import.meta.dirname,
  root =
    process.argv[2] === '--scan' && process.argv[4] ? resolve(process.argv[4]) : resolve(src, '../..'),
  script = join(src, 'atlas.mjs');
process.chdir(root);
const cache = join(root, '.tools/function-atlas'),
  output = join(root, 'fyodor-function-atlas.html');
mkdirSync(cache, { recursive: true });
const file = (name) => join(cache, name);
const scanners = {
  c: 'c_scan.mjs',
  cs: 'cs_scan.mjs',
  web: 'web_scan.mjs',
  extra: 'extra.mjs',
  pwsh: 'pwsh_scan.ps1',
  foreign: 'foreign.mjs',
};
const formats = {
  c: ['.c', '.h', '.cpp', '.cu', '.inc'],
  cs: ['.cs'],
  web: ['.js', '.mjs', '.rs'],
  extra: ['.ptx', '.sass', '.comp', '.cmd', '.cmake'],
  pwsh: ['.ps1'],
};
const extensions = new Map(
  Object.entries(formats).flatMap(([k, formats]) => formats.map((ext) => [ext, k])),
);
const group = (p) => (basename(p) === 'CMakeLists.txt' ? 'extra' : extensions.get(extname(p)));
const log = (...args) => console.log(new Date().toISOString(), ...args);
const read = (name) => JSON.parse(readFileSync(file(name + '.json'), 'utf8'));
const git = (...args) =>
  execFileSync('git', args, { encoding: 'utf8', maxBuffer: 64 * 1024 * 1024, windowsHide: true });
const child = promisify(execFile);
async function run(bin, args) {
  try {
    return await child(bin, args, {
      cwd: root,
      windowsHide: true,
      timeout: 300000,
      maxBuffer: 4 * 1024 * 1024,
    });
  } catch (err) {
    throw new Error(err.stderr || err.message, { cause: err });
  }
}
function write(dest, data) {
  const temp = dest + '.' + process.pid + '.tmp';
  writeFileSync(temp, data);
  renameSync(temp, dest);
}
const save = (name, value) => write(file(name + '.json'), JSON.stringify(value));
function state() {
  try {
    return read('state');
  } catch {
    return {};
  }
}
const hash = () => createHash('sha256');
const digest = (p) => hash().update(readFileSync(p)).digest();
const digestCache = new Map();
async function inventory(refresh) {
  const { inputs } = await import('./foreign.mjs');
  const repo = git('ls-files', '-co', '--exclude-standard', '-z').split('\0');
  const files = [],
    stamps = {},
    fingerprint = hash();
  const common = digest(join(src, 'syntax.mjs'));
  const groups = Object.fromEntries(
    Object.entries(scanners).map(([k, s]) => [
      k,
      hash()
        .update(common)
        .update(digest(join(src, s))),
    ]),
  );
  for (const p of [...new Set(repo)].sort()) {
    const key = group(p);
    if (!key || p.includes('node_modules/') || p.startsWith('.tools/')) continue;
    const stat = lstatSync(p, { throwIfNoEntry: false, bigint: true });
    if (!stat?.isFile()) continue;
    files.push(p);
    const tag = [stat.ino, stat.size, stat.mtimeNs].join('/');
    const bytes = !refresh && digestCache.get(p)?.tag === tag ? digestCache.get(p).bytes : digest(p);
    digestCache.set(p, { tag, bytes });
    groups[key].update(p + '\0').update(bytes);
    fingerprint.update(p + '\0').update(bytes);
  }
  if (!files.length) throw new Error('Missing source tree');
  const foreign = inputs();
  for (const [, p, rel] of foreign) {
    const meta = statSync(p, { bigint: true });
    groups.foreign.update([p, rel, meta.size, meta.mtimeNs].join('\0'));
  }
  for (const [k, h] of Object.entries(groups)) stamps[k] = h.digest('hex');
  const branch = git('branch', '--show-current').trim(),
    rev = git('rev-parse', '--short', 'HEAD').trim();
  const ui = hash().update(branch + '\0' + rev);
  for (const p of [join(src, 'template.html'), join(src, 'package-lock.json'), 'frontend/app-icon.svg'])
    if (existsSync(p)) ui.update(digest(p));
  stamps.ui = ui.digest('hex');
  return { files, stamps, branch, rev, foreign, snapshot: fingerprint.digest('hex').slice(0, 12) };
}
async function scan(key) {
  if (!Object.hasOwn(scanners, key)) throw new Error('Unknown scan group');
  if (key === 'pwsh') {
    const args = ['-NoProfile', '-NonInteractive', '-File', join(src, scanners.pwsh)];
    try {
      await run('pwsh', args);
    } catch (err) {
      if (err.cause?.code !== 'ENOENT' || process.platform !== 'win32') throw err;
      await run('powershell.exe', args);
    }
    return;
  }
  const { scan } = await import('./' + scanners[key]);
  const files =
    key === 'foreign' ? read('library-inputs') : read('files').filter((p) => group(p) === key);
  save(key, await scan(files));
}

// The distributable graph describes Git's index. Keep the checkout, scanner
// files and cache separate from any live working-tree watcher.
async function snapshot(destination = join(src, 'snapshot.json.gz')) {
  const files = [];
  for (const entry of git('ls-files', '--stage', '-z').split('\0')) {
    if (!entry) continue;
    const tab = entry.indexOf('\t'),
      path = entry.slice(tab + 1);
    if (!group(path) || path.includes('node_modules/') || path.startsWith('.tools/')) continue;
    if (!entry.startsWith('100')) continue; // Skip symlinks and submodules.
    if (entry[tab - 1] !== '0') throw new Error('Resolve index conflict at ' + path);
    files.push(path);
  }
  if (!files.length) throw new Error('Missing staged source tree');
  files.sort();
  const { inputs } = await import('./foreign.mjs');
  const foreign = inputs().map(([pkg, path, id]) => [pkg, resolve(path), id]);
  const dir = mkdtempSync(join(tmpdir(), 'fyodor-atlas-'));
  try {
    execFileSync(
      'git',
      [
        '-c',
        'core.autocrlf=false',
        'checkout-index',
        '--prefix=' + dir.replaceAll('\\', '/') + '/',
        '--stdin',
        '-z',
      ],
      {
        input: files.join('\0') + '\0',
        windowsHide: true,
      },
    );
    const isolated = join(dir, '.tools/function-atlas');
    mkdirSync(isolated, { recursive: true });
    write(join(isolated, 'files.json'), JSON.stringify(files));
    write(join(isolated, 'library-inputs.json'), JSON.stringify(foreign));
    const scans = await Promise.allSettled(
      Object.keys(scanners).map((key) => run(process.execPath, [script, '--scan', key, dir])),
    );
    for (const result of scans) if (result.status === 'rejected') throw result.reason;
    const fingerprint = hash();
    for (const path of files) fingerprint.update(path + '\0').update(digest(join(dir, path)));
    const rev = fingerprint.digest('hex').slice(0, 12);
    const { assemble } = await import('./build.mjs');
    // The assembler follows source-relative paths when resolving bridge calls.
    process.chdir(dir);
    const page = assemble({ files, branch: 'Fyodor', rev, snapshot: rev }, (key) =>
      JSON.parse(readFileSync(join(isolated, key + '.json'), 'utf8')),
    );
    write(resolve(root, destination), gzipSync(page.raw, { level: 9 }));
    log(
      'Snapshot',
      rev,
      files.length,
      'files',
      page.count,
      'definitions',
      page.references,
      'references',
    );
  } finally {
    process.chdir(root);
    rmSync(dir, { recursive: true, force: true, maxRetries: 3 });
  }
}

let version = state().version || '',
  phase = 'stopped',
  mirrored;
function heartbeat(path, status, published = version) {
  write(
    path,
    ':root{--atlas-build:v' +
      published +
      ';--atlas-phase:' +
      status +
      ';--atlas-time:' +
      Math.floor(Date.now() / 1000) +
      '}\n',
  );
}
function publish(status) {
  phase = status;
  heartbeat(file('live.css'), phase);
  // A removable drive may go away. Keep the main graph and desktop available,
  // and retry the export on the next heartbeat without reindexing anything.
  let dest;
  try {
    dest = existsSync(file('mirror.json')) && read('mirror').target;
    if (mirrored && dest !== mirrored.target) {
      heartbeat(file(mirrorStatus(mirrored.target)), 'stopped', mirrored.version);
      mirrored = undefined;
    }
    if (!dest) return;
    if (version && (phase === 'ready' || phase === 'stopped') &&
        (mirrored?.version !== version || !existsSync(dest))) {
      const html = readFileSync(output, 'utf8');
      if (!html.includes('data-version="' + version + '"')) throw Error('Incomplete atlas publication');
      publishMirror(root, dest, html);
      mirrored = { target: dest, version };
      log('Mirrored', version, dest);
    }
    heartbeat(file(mirrorStatus(dest)), phase);
  } catch (error) {
    console.error('Atlas mirror:', error.message);
    if (typeof dest === 'string') heartbeat(file(mirrorStatus(dest)), 'error');
    mirrored = undefined;
  }
}
async function build(force, refresh) {
  const previous = state();
  const inv = await inventory(refresh);
  const changed = Object.keys(scanners).filter(
    (k) => force || previous.inputs?.[k] !== inv.stamps[k] || !existsSync(file(k + '.json')),
  );
  if (
    !changed.length &&
    previous.inputs?.ui === inv.stamps.ui &&
    existsSync(output) &&
    statSync(output).size === previous.length
  )
    return true;
  log('Updating', changed.join(', ') || 'view');
  publish('building');
  // Never reuse incomplete scanner output after an interrupted build.
  save('state', { version });
  save('files', inv.files);
  save('library-inputs', inv.foreign);
  const results = await Promise.allSettled(
    changed.map((key) => run(process.execPath, [script, '--scan', key])),
  );
  for (const r of results) if (r.status === 'rejected') throw r.reason;
  // Reuse the assembler across edits. Node retains imported modules until exit.
  const versionKey = digest(join(src, 'build.mjs')).toString('hex');
  const { assemble } = await import('./build.mjs?version=' + versionKey);
  const page = assemble(inv, read);
  // A save during parsing may invalidate another language's call graph as well.
  if (JSON.stringify((await inventory(true)).stamps) !== JSON.stringify(inv.stamps)) {
    log('Source changed while scanning. Rechecking before publication.');
    return false;
  }
  write(file('flat.json'), page.raw);
  write(output, page.html);
  version = page.version;
  save('state', { inputs: inv.stamps, version, length: statSync(output).size });
  log(
    'Ready',
    version,
    inv.files.length,
    'files',
    page.count,
    'definitions',
    page.references,
    'references',
  );
  return true;
}
function running() {
  const lock = file('watch.pid');
  if (!existsSync(lock)) return null;
  let pid;
  try {
    pid = Number(readFileSync(lock, 'utf8'));
    if (!Number.isSafeInteger(pid) || pid <= 0) return null;
    process.kill(pid, 0);
    return pid;
  } catch (e) {
    if (e.code === 'ESRCH' || e.code === 'ENOENT') return null;
    throw e;
  }
}
async function exclusive(fn) {
  const lock = file('watch.pid');
  if (running()) throw new Error('Another build or watcher is active.');
  if (existsSync(lock)) unlinkSync(lock);
  writeFileSync(lock, String(process.pid), { flag: 'wx' });
  try {
    await fn();
  } finally {
    if (running() === process.pid) unlinkSync(lock);
  }
}
function relevant(name, event) {
  const p = name?.replaceAll('\\', '/');
  if (!p) return true;
  if (p.startsWith('.git/')) return p === '.git/HEAD' || p.startsWith('.git/refs/heads/');
  if (/(^|\/)(\.tools|node_modules|build[^/]*|target|dist)\//.test(p)) return false;
  return (
    !!group(p) ||
    p.endsWith('.gitignore') ||
    p.endsWith('Cargo.lock') ||
    p.endsWith('template.html') ||
    p.endsWith('app-icon.svg') ||
    p.endsWith('package-lock.json') ||
    (event === 'rename' && !extname(p))
  );
}
async function observe() {
  const stop = file('stop'),
    request = file('refresh'),
    reply = file('reply');
  if (existsSync(stop)) unlinkSync(stop);
  let dirty = 0,
    heartbeat = 0,
    checkAt = 0,
    closing = false,
    nextScan = 0;
  const onChange = (event, name) => {
    if (!relevant(name, event)) return;
    if (!dirty) dirty = Date.now();
    nextScan = Math.min(dirty + 4000, Date.now() + 600);
  };
  const observer = watch(root, { recursive: true }, onChange);
  observer.on('error', (e) => {
    log(e.message);
    observer.close();
    checkAt = 0;
  });
  process.once('SIGINT', () => {
    closing = true;
  });
  process.once('SIGTERM', () => {
    closing = true;
  });
  log('Watching', root, 'PID', process.pid);
  try {
    while (!closing && !existsSync(stop)) {
      const force = existsSync(request) ? readFileSync(request, 'utf8') : '';
      if (force || Date.now() >= checkAt || (dirty && Date.now() >= nextScan)) {
        const refresh = !!dirty || !!force;
        dirty = 0;
        try {
          const ready = await build(!!force, refresh);
          if (!ready) {
            checkAt = 0;
            continue;
          }
          phase = 'ready';
        } catch (e) {
          console.error(e.stack);
          phase = 'error';
        }
        checkAt = Date.now() + (phase === 'error' ? 12000 : 90000);
        heartbeat = 0;
        if (force) {
          write(reply, force + ' ' + phase);
          if (readFileSync(request, 'utf8') === force) unlinkSync(request);
        }
      }
      if (Date.now() >= heartbeat) {
        publish(phase);
        heartbeat = Date.now() + 10000;
      }
      await wait(300);
    }
  } finally {
    observer.close();
    publish('stopped');
    if (existsSync(stop)) unlinkSync(stop);
    log('Watcher stopped');
  }
}
async function until(fn, message) {
  for (let i = 0; i < 1200; i++) {
    if (fn()) return;
    await wait(100);
  }
  throw new Error(message + ' Check ' + file('watch.log'));
}
async function start() {
  if (running()) {
    log('Already running', running());
    return;
  }
  const logPath = file('watch.log');
  if (existsSync(logPath) && statSync(logPath).size > 1000000)
    renameSync(logPath, file('watch.previous.log'));
  const fd = openSync(logPath, 'a');
  try {
    const child = spawn(process.execPath, [script, 'watch'], {
      cwd: root,
      windowsHide: true,
      detached: true,
      stdio: ['ignore', fd, fd],
    });
    child.unref();
    await until(() => {
      if (child.exitCode != null) throw new Error('Watcher failed to start. Check ' + logPath);
      return running();
    }, 'Watcher did not start.');
  } finally {
    closeSync(fd);
  }
  log('Watcher PID', running(), 'Log', logPath);
}
async function main([command = 'build', ...args]) {
  if (command === '--scan') return scan(args[0]);
  if (command === 'status') {
    const pid = running();
    log(
      pid ? 'Active PID ' + pid : 'Stopped',
      version,
      existsSync(file('live.css'))
        ? readFileSync(file('live.css'), 'utf8').match(/--atlas-phase:(\w+)/)?.[1]
        : '',
    );
    if (existsSync(file('mirror.json'))) log('Mirror', read('mirror').target);
    return;
  }
  if (command === 'stop') {
    if (running()) {
      write(file('stop'), '1');
      await until(() => !running(), 'Stop requested.');
    }
    log('Watcher stopped');
    return;
  }
  if (!existsSync(join(src, 'node_modules/web-tree-sitter')))
    throw new Error('Run npm ci --prefix scripts/function_atlas --ignore-scripts');
  if (command === 'mirror') {
    if (args[0] === 'off') {
      if (existsSync(file('mirror.json'))) unlinkSync(file('mirror.json'));
      log('Mirror disabled. The last HTML stays available offline.');
      return;
    }
    const { target } = mirrorTarget(root, args[0]);
    save('mirror', { target });
    await start();
    await main(['build']);
    const expected = state().version;
    if (!existsSync(target) || !readFileSync(target, 'utf8').includes('data-version="' + expected + '"'))
      throw Error('Mirror was not published. See ' + file('watch.log'));
    log('Mirroring', expected, target);
    return;
  }
  if (command === 'snapshot') return snapshot(args[0]);
  if (command === 'watch') return exclusive(observe);
  if (command === 'start') await start();
  else if (command === 'build') {
    if (running()) {
      const id = randomUUID();
      write(file('refresh'), id);
      await until(() => {
        if (!running()) throw new Error('Watcher stopped before rebuilding.');
        const reply = existsSync(file('reply')) ? readFileSync(file('reply'), 'utf8') : '';
        if (reply === id + ' error') throw new Error('Rebuild failed. See ' + file('watch.log'));
        return reply === id + ' ready';
      }, 'Rebuild still pending.');
      log('Updated', state().version, output);
    } else
      await exclusive(async () => {
        try {
          while (!(await build(true, true))) await wait(650);
          publish('stopped');
        } catch (e) {
          publish('error');
          throw e;
        }
      });
  } else
    throw new Error(
      'Usage: node scripts/function_atlas/atlas.mjs [build|start|watch|stop|status] [--open], mirror <absolute-path|off> or snapshot [destination.json.gz]',
    );
  if (args.includes('--open')) {
    await until(() => existsSync(output), 'Waiting for graph.');
    if (process.platform === 'win32')
      await run('powershell.exe', [
        '-NoProfile',
        '-NonInteractive',
        '-Command',
        "Start-Process -FilePath (Resolve-Path -LiteralPath './fyodor-function-atlas.html').Path",
      ]);
    else await run(process.platform === 'darwin' ? 'open' : 'xdg-open', [output]);
  }
}
main(process.argv.slice(2)).catch((err) => {
  console.error(err.stack);
  process.exitCode = 1;
});
