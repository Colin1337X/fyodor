import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { copyIcons, copyMimeCache, dependency, loadCommands, loaderCache } from '../macos-runtime.mjs';

test('Mach-O load commands distinguish IDs, rpaths, dependencies and deployment versions', () => {
  const info = loadCommands(`/path/to/libGTK.dylib:
Load command 0
          cmd LC_ID_DYLIB
      cmdsize 96
         name /opt/homebrew/lib/libGTK.dylib (offset 24)
Load command 1
          cmd LC_RPATH
      cmdsize 56
         path /Users/Test Folder/lib (offset 12)
Load command 2
          cmd LC_LOAD_WEAK_DYLIB
         name /usr/lib/libSystem.B.dylib (offset 24)
Load command 3
          cmd LC_REEXPORT_DYLIB
         name @rpath/libgdk.dylib (offset 24)
Load command 4
          cmd LC_LOAD_DYLIB
         name /opt/homebrew/lib/libcairo.dylib (offset 24)
Load command 5
          cmd LC_BUILD_VERSION
      platform macos
         minos 14.2
Load command 6
          cmd LC_CODE_SIGNATURE`);
  assert.deepEqual(info, {
    id: '/opt/homebrew/lib/libGTK.dylib', min: '14.2', paths: ['/Users/Test Folder/lib'],
    deps: ['/usr/lib/libSystem.B.dylib', '@rpath/libgdk.dylib', '/opt/homebrew/lib/libcairo.dylib'],
  });
  assert.throws(() => loadCommands('Load command 0\n cmd LC_LOAD_DYLIB\n name ???'), /Unrecognized/);
});

test('loader-relative dependencies support spaces and reject missing libraries', t => {
  const dir = mkdtempSync(join(tmpdir(), 'Fyodor Local '));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const file = join(dir, 'gui');
  const lib = join(dir, 'gtk.dylib');
  writeFileSync(lib, 'fixture');
  for (const token of ['@loader_path', '@executable_path', '@rpath'])
    assert.equal(dependency(token + '/gtk.dylib', file, dir, ['@loader_path/.']), realpathSync(lib));
  assert.throws(() => dependency('@rpath/absent.dylib', file, dir, []), /Cannot resolve/);
});

test('pixbuf cache contains only bundled modules and preserves the format signatures', () => {
  const cache = '# LoaderDir = /usr/local/lib\n\n"/usr/local/lib/svg.so"\n"svg" 6 "pixbuf"\n';
  assert.equal(loaderCache(cache, ['svg.so']), '"@executable_path/../Frameworks/svg.so"\n"svg" 6 "pixbuf"\n');
  assert.throws(() => loaderCache(cache, ['gif.so']), /Unexpected pixbuf/);
});

test('Adwaita subset follows the C sources with original theme paths and no silent omissions', t => {
  const dir = mkdtempSync(join(tmpdir(), 'Fyodor icons '));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const from = join(dir, 'theme');
  const to = join(dir, 'app');
  mkdirSync(join(from, 'actions'), { recursive: true });
  for (const name of ['open', 'close', 'unused'])
    writeFileSync(join(from, 'actions', name + '-symbolic.svg'), name);
  writeFileSync(join(dir, 'gui.h'), '"open-symbolic"');
  writeFileSync(join(dir, 'main.c'), '"open-symbolic", "close-symbolic"');
  copyIcons(dir, from, to);
  assert.deepEqual(readdirSync(join(to, 'actions')).sort(), ['close-symbolic.svg', 'open-symbolic.svg']);
  writeFileSync(join(dir, 'main.c'), '"missing-symbolic"');
  assert.throws(() => copyIcons(dir, from, to), /missing-symbolic\.svg/);
});

test('only the compiled MIME lookup table ships and no scratch database survives a failure', t => {
  const dir = mkdtempSync(join(tmpdir(), 'Fyodor MIME '));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const xml = join(dir, 'input.xml');
  writeFileSync(xml, '<types/>');
  let work;
  copyMimeCache(xml, dir, path => {
    work = path;
    assert.equal(readFileSync(join(path, 'packages/freedesktop.org.xml'), 'utf8'), '<types/>');
    writeFileSync(join(path, 'globs2'), 'duplicate');
    writeFileSync(join(path, 'mime.cache'), Buffer.from([1, 0, 2]));
  });
  assert.equal(existsSync(work), false);
  const mime = join(dir, 'share/mime');
  assert.deepEqual(readdirSync(mime), ['mime.cache']);
  assert.deepEqual(readFileSync(join(mime, 'mime.cache')), Buffer.from([1, 0, 2]));
  assert.throws(() => copyMimeCache(xml, dir, path => {
    work = path;
    writeFileSync(join(path, 'mime.cache'), '');
  }), /Empty shared MIME database/);
  assert.equal(existsSync(work), false);
});
