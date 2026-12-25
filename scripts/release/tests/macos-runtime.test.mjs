import assert from 'node:assert/strict';
import { mkdtempSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { dependency, loadCommands, loaderCache } from '../macos-runtime.mjs';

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
    id: '/opt/homebrew/lib/libGTK.dylib', min: '14.2', signed: true, paths: ['/Users/Test Folder/lib'],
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
