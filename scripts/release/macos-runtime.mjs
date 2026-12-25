// Bundle the GTK runtime used by this build. Only macOS system libraries may
// remain external. All edits are made on new copies before the app is signed.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { chmodSync, copyFileSync, cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync,
  readdirSync, realpathSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, dirname, isAbsolute, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const run = (cmd, ...args) => execFileSync(cmd, args, { encoding: 'utf8', maxBuffer: 8 << 20 }).trim();
const system = path => /^\/(usr\/lib|System\/Library)\//.test(path);
const mkdir = dir => mkdirSync(dir, { recursive: true });
const copy = (src, dest) => { mkdir(dirname(dest)); copyFileSync(src, dest); };
const material = /^(authors?|copying|copyright|licen[cs]e|notice|lgpl|gpl|ftl)([._-]|$)/i;

export function loadCommands(text) {
  const result = { deps: [], paths: [], min: '0' };
  for (const block of text.split(/^Load command \d+$/m)) {
    const cmd = block.match(/^\s*cmd (LC_\w+)/m)?.[1];
    if (cmd === 'LC_BUILD_VERSION' || cmd === 'LC_VERSION_MIN_MACOSX')
      result.min = block.match(/^\s*(?:minos|version) ([\d.]+)/m)?.[1] || '0';
    if (!/^LC_(?:(?:LOAD|LOAD_WEAK|REEXPORT|LAZY_LOAD|LOAD_UPWARD|ID)_DYLIB|RPATH)$/.test(cmd)) continue;
    const name = block.match(/^\s*(?:name|path) (.+) \(offset \d+\)$/m)?.[1];
    assert.ok(name, 'Unrecognized ' + cmd + ' in otool output');
    if (cmd === 'LC_ID_DYLIB') result.id = name;
    else if (cmd === 'LC_RPATH') result.paths.push(name);
    else result.deps.push(name);
  }
  return result;
}

export function dependency(name, file, executable, paths) {
  const expand = path => path.replace(/^@loader_path(?=\/)/, () => dirname(file))
    .replace(/^@executable_path(?=\/)/, () => executable);
  const candidates = name.startsWith('@rpath/') ?
    paths.map(path => join(expand(path), name.slice(7))) : [expand(name)];
  const found = candidates.find(path => isAbsolute(path) && existsSync(path));
  assert.ok(found, 'Cannot resolve ' + name + ' from ' + file);
  return realpathSync(found);
}

export function loaderCache(cache, names) {
  const seen = new Set();
  const output = cache.replace(/^#.*\n/gm, '').replace(/^"\/.*\/([^/"]+\.(?:so|dylib))"$/gm, (_, name) => {
    seen.add(name);
    return '"@executable_path/../Frameworks/' + name + '"';
  });
  assert.deepEqual(seen, new Set(names), 'Unexpected pixbuf loader records');
  return output.trim() + '\n';
}

// Preserve Adwaita's directory layout so GTK can use its original index.theme.
// GTK supplies its own fallback images for standard controls.
export function copyIcons(gui, from, to) {
  const wanted = new Set();
  for (const file of readdirSync(gui).filter(file => /\.[ch]$/.test(file))) {
    const source = readFileSync(join(gui, file), 'utf8');
    for (const [, name] of source.matchAll(/"([a-z0-9-]+-symbolic)"/g)) wanted.add(name + '.svg');
  }
  assert.ok(wanted.size, 'No desktop icons found in ' + gui);
  for (const path of readdirSync(from, { recursive: true })) {
    if (!wanted.delete(basename(path))) continue;
    copy(join(from, path), join(to, path));
  }
  assert.equal(wanted.size, 0, 'Missing Adwaita icons: ' + [...wanted].join(', '));
}

// GIO on macOS uses the OS's type descriptions and the binary XDG MIME
// database. Keep its complete lookup data without the XML inputs, localized
// description files and duplicate plain-text lookup tables.
export function copyMimeCache(xml, root, compile = dir => run('update-mime-database', dir)) {
  const scratch = mkdtempSync(join(tmpdir(), 'fyodor-mime-'));
  try {
    copy(xml, join(scratch, 'packages/freedesktop.org.xml'));
    compile(scratch);
    const cache = join(scratch, 'mime.cache');
    assert.ok(statSync(cache).size, 'Empty shared MIME database');
    copy(cache, join(root, 'share/mime/mime.cache'));
  } finally {
    rmSync(scratch, { recursive: true, force: true });
  }
}

function notices(resources, sources) {
  const dir = join(resources, 'licenses');
  const records = new Map();
  for (const file of sources) {
    const keg = realpathSync(file).match(/^(.+\/Cellar\/([^/]+)\/([^/]+))\//);
    if (!keg || records.has(keg[1])) continue;
    const [, root, name, version] = keg;
    const out = join(dir, name, version);
    const recipe = join(root, '.brew', name + '.rb');
    const url = existsSync(recipe) && readFileSync(recipe, 'utf8').match(/^  url "([^"]+)"/m)?.[1];
    const files = readdirSync(root).filter(path => material.test(path));
    for (const path of files) cpSync(join(root, path), join(out, path), { recursive: true, dereference: true });
    for (const path of ['share/licenses/' + name, 'share/doc/' + name]) {
      const doc = join(root, path);
      if (existsSync(doc)) for (const entry of readdirSync(doc)) {
        if (material.test(entry)) copy(join(doc, entry), join(out, entry));
      }
    }
    if (existsSync(recipe)) copy(recipe, join(out, name + '.rb'));
    if (existsSync(join(root, 'sbom.spdx.json'))) copy(join(root, 'sbom.spdx.json'), join(out, 'sbom.spdx.json'));
    assert.ok(existsSync(out) && readdirSync(out).some(file => material.test(file) && !/^authors?/i.test(file)),
      'Missing license in ' + root);
    records.set(root, [name + ' ' + version, url, 'https://formulae.brew.sh/formula/' + name].filter(Boolean).join('\n'));
  }
  mkdir(dir);
  writeFileSync(join(dir, 'README.txt'), 'GTK runtime distributed with Fyodor\n\n' +
    'The adjacent directories contain Homebrew license notices and available build recipes.\n' +
    'The shared libraries in Contents/Frameworks have been relinked for app-relative loading.\n\n' +
    [...records.values()].sort().join('\n\n') + '\n');
}

function resourcesForGTK(root, sources, add) {
  const variable = (pkg, key) => run('pkg-config', '--variable=' + key, pkg);
  const gtk = dirname(dirname(realpathSync(join(variable('gtk4', 'libdir'), 'libgtk-4.dylib'))));
  const prefix = gtk.split('/Cellar/')[0];
  const schema = 'share/glib-2.0/schemas';
  for (const file of readdirSync(join(gtk, schema))) {
    if (/^org\.gtk\.gtk4\..+\.gschema\.xml$/.test(file)) copy(join(gtk, schema, file), join(root, schema, file));
  }
  run('glib-compile-schemas', '--strict', join(root, schema));
  for (const name of ['hicolor', 'Adwaita']) {
    const path = 'share/icons/' + name;
    const index = join(prefix, path, 'index.theme');
    if (!existsSync(index)) continue;
    sources.add(index);
    const from = dirname(realpathSync(index));
    copy(index, join(root, path, 'index.theme'));
    if (name === 'Adwaita' && existsSync(join(from, 'symbolic')))
      copyIcons(fileURLToPath(new URL('../../gui/', import.meta.url)),
        join(from, 'symbolic'), join(root, path, 'symbolic'));
  }
  const types = 'share/mime/packages/freedesktop.org.xml';
  if (existsSync(join(prefix, types))) {
    sources.add(join(prefix, types));
    copyMimeCache(join(prefix, types), root);
  }
  const dictionary = 'share/libthai/thbrk.tri';
  if (existsSync(join(prefix, dictionary))) {
    sources.add(join(prefix, dictionary));
    copy(join(prefix, dictionary), join(root, dictionary));
  }
  mkdir(join(root, 'etc/fonts'));
  writeFileSync(join(root, 'etc/fonts/fonts.conf'), '<?xml version="1.0"?>\n<fontconfig>\n' +
    '  <dir>/System/Library/Fonts</dir><dir>/Library/Fonts</dir><dir>~/Library/Fonts</dir>\n' +
    '  <cachedir prefix="xdg">fontconfig</cachedir>\n</fontconfig>\n');
  const modules = variable('gdk-pixbuf-2.0', 'gdk_pixbuf_moduledir');
  const names = readdirSync(modules).filter(name => /^libpixbufloader[-_]\w+\.so$/.test(name));
  assert.ok(names.length, 'No GDK Pixbuf loaders in ' + modules);
  const files = names.map(name => join(modules, name));
  for (const file of files) add(file);
  const cache = loaderCache(run('gdk-pixbuf-query-loaders', ...files), names);
  mkdir(join(root, 'lib/gdk-pixbuf-2.0'));
  writeFileSync(join(root, 'lib/gdk-pixbuf-2.0/loaders.cache'), cache);
}

function bundle(app, arch) {
  const contents = join(app, 'Contents');
  const bin = join(contents, 'MacOS');
  const resources = join(contents, 'Resources');
  const frameworks = join(contents, 'Frameworks');
  const files = new Map();
  const sources = new Set();
  mkdir(frameworks);
  const add = (path, dest = join(frameworks, basename(path))) => {
    const source = realpathSync(path);
    if (files.has(dest)) assert.equal(files.get(dest), source, 'Conflicting libraries for ' + dest);
    else {
      files.set(dest, source);
      if (dest !== source) {
        sources.add(source);
        copy(source, dest);
        chmodSync(dest, 0o755);
      }
    }
    return dest;
  };
  for (const file of readdirSync(bin).filter(f => f.startsWith('fyodor'))) add(join(bin, file), join(bin, file));
  const taffy = join(resources, 'taffy/libtaffy.dylib');
  add(taffy, taffy);
  resourcesForGTK(resources, sources, add);
  let floor = '14.0';
  const inspect = path => loadCommands(run('otool', '-arch', arch, '-l', path));
  const executablePaths = inspect(join(bin, 'fyodor-gui')).paths;
  // Map iteration includes newly discovered transitive dependencies and stops at cycles.
  for (const [dest, source] of files) {
    const info = inspect(dest);
    if (info.min.localeCompare(floor, 'en', { numeric: true }) > 0) floor = info.min;
    const args = [];
    if (info.id && isAbsolute(info.id)) args.push('-id', '@loader_path/' + basename(dest));
    for (const path of new Set(info.paths)) args.push('-delete_rpath', path);
    for (const name of new Set(info.deps)) {
      if (system(name)) continue;
      const child = dependency(name, source, bin, [...info.paths, ...executablePaths]);
      const next = add(child, join(frameworks, basename(name)));
      args.push('-change', name, '@loader_path/' + relative(dirname(dest), next));
    }
    // Stripping the existing signature first can leave padding in __LINKEDIT
    // that install_name_tool rejects. Sign all relocated images after editing.
    if (args.length) run('install_name_tool', ...args, dest);
    // Drop only private symbols on bundled copies. Preserve all exports,
    // including entry points found dynamically by the image loaders.
    if (dest !== source) run('strip', '-x', dest);
    const linked = inspect(dest);
    assert.ok(!linked.paths.length && linked.deps.every(name => system(name) ||
      (name.startsWith('@loader_path/') && files.has(resolve(dirname(dest), name.slice(13))))),
    'External runtime reference in ' + dest);
  }
  notices(resources, sources);
  run('plutil', '-replace', 'LSMinimumSystemVersion', '-string', floor, join(contents, 'Info.plist'));
  console.log('Bundled GTK runtime for ' + arch + ' requires macOS ' + floor + ' or later.');
}

// The source installer normally runs via the /var -> /private/var symlink.
if (process.argv[1] && realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) {
  assert.equal(process.platform, 'darwin');
  bundle(realpathSync(process.argv[2]), process.argv[3]);
}
