import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { gunzipSync } from 'node:zlib';
import { atlasAssets, liveUpdate } from '../scripts/atlas-assets.mjs';
import { filterSwitcherItems, switcherItems } from '../src/switcher-data.js';

test('offline atlas uses the shared viewer and a complete compressed graph', () => {
  const assets = atlasAssets();
  const html = assets['fyodor-function-atlas.html'];
  const viewer = assets['fyodor-function-atlas.js'];
  assert.match(html, /<script src="\.\/fyodor-function-atlas\.js"><\/script>/);
  assert.doesNotMatch(html + viewer, /%%(APP|VERSION|ICON|PAYLOAD)%%/);
  const [, version, payload] = html.match(/data-version="([a-f0-9]{16})">\s*(\S+)\s*<\/script>/);
  assert.ok(viewer.includes(version));
  const graph = JSON.parse(gunzipSync(Buffer.from(payload, 'base64')));
  assert.ok(graph.nodes.some(([name]) => name === 'openFunctionAtlas'));
  assert.ok(graph.nodes.some(([name]) => name === 'build_atlas'));
  assert.ok(graph.nodes.some(([name]) => name === 'build_updates'));
  assert.ok(graph.files.some(([path]) => path === 'gui/main.c'));
  assert.ok(graph.nodes.some(([name]) => name === 'publishMirror'));
  assert.ok(graph.files.every(([path]) => !/\.py$/i.test(path)));
  for (const name of ['compare', 'compare_capi', 'train_compare']) {
    assert.ok(graph.files.some(([path, language, scope]) =>
      path === 'backend/benchmarks/' + name + '.mjs' && language === 'JavaScript' && scope === 'Project'));
  }
  assert.ok(graph.edges.some(([, , , k]) => graph.kinds[k] === 'dependency'));
  assert.ok(graph.files.every(([path]) => !/^(?:[A-Z]:|[\/\\])/.test(path)));
  for (const [from, to, , kind] of graph.edges) {
    assert.ok(graph.nodes[from] && graph.nodes[to] && graph.kinds[kind]);
  }
});

test('the quick switcher opens the same advanced option by name or subject', () => {
  for (const query of ['function atlas', 'external dependencies', 'advanced options']) {
    const { items } = filterSwitcherItems(switcherItems([], []), query);
    assert.ok(items.some((item) => item.kind === 'action' && item.id === 'atlas'));
  }
});

test('development only delivers graph data from a fresh matching watcher publication', (t) => {
  const root = mkdtempSync(join(tmpdir(), 'fyodor-atlas-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const folder = join(root, '.tools/function-atlas');
  mkdirSync(folder, { recursive: true });
  const marker = join(folder, 'live.css'),
    html = join(root, 'fyodor-function-atlas.html');
  const version = '1234567890abcdef';
  const heartbeat = (phase) =>
    writeFileSync(
      marker,
      ':root{--atlas-build:v' + version + ';--atlas-phase:' + phase + ';--atlas-time:1}',
    );
  assert.equal(liveUpdate('', root), null);
  heartbeat('building');
  assert.deepEqual(liveUpdate('', root), { version, phase: 'building' });
  heartbeat('ready');
  assert.deepEqual(liveUpdate(version, root), { version, phase: 'ready' });
  const publish = (id) =>
    writeFileSync(
      html,
      '<script id="data" type="application/octet-stream" data-version="' +
        id +
        '">H4sIAAAA</script><script>doNotSend()</script>',
    );
  publish('ffffffffffffffff');
  assert.equal(liveUpdate('', root).phase, 'building');
  publish(version);
  assert.deepEqual(liveUpdate('', root), { version, phase: 'ready', payload: 'H4sIAAAA' });
  writeFileSync(html, '<script>doNotSend()</script>');
  assert.throws(() => liveUpdate('', root), /Incomplete atlas/);
  utimesSync(marker, new Date(0), new Date(0));
  assert.equal(liveUpdate('', root), null);
});
