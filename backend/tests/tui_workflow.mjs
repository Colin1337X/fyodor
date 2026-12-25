// Real shared CLI store, safe redirected fallback, paging and snapshot rendering.
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { join } from 'node:path';
import { contains, lines, run, workspace } from './tui_test.mjs';

const [tui, cli] = process.argv.slice(2);
workspace('fyodor-tui-', root => {
  const base = ['--store', join(root, 'workspace-文.db'), '--namespace', 'test'];
  const uris = Array.from({ length: 22 }, () => 'fyodor://writing/notes/' + randomUUID()).sort();
  let entry;
  for (const [index, uri] of uris.entries()) {
    entry = { schema: 1, uri, title: 'Note ' + String(index).padStart(2, '0') + ' 文',
      content: 'body\n\x1b]52;injected\x07', metadata: {}, provenance: {} };
    run(cli, [...base, 'resource', 'import'], { input: JSON.stringify(entry) });
  }
  const commands = "list\nopen 1\nback\nnext\nopen 2\n:resource list\n:resource import\n:resource export 'unterminated\n" +
    'x'.repeat(9000) + '\nhelp\nquit\n';
  const escaped = '\\x1b]52;injected\\x07';
  for (const options of [[], ['--plain']]) {
    const out = run(tui, [...base, ...options], { input: commands, timeout: 20000 });
    contains(out, 'Note 00', 'Note 21', escaped, 'Command exit 0', 'Command syntax error',
      'Import packages through the CLI', 'Command too long; discarded', '\\xe6\\x96\\x87');
    assert(!out.includes('\x1b'));
  }
  run(tui, base);
  // Bare invocation uses the desktop store and workspace namespace. Always
  // redirect the default store into this test's temporary directory.
  const env = { ...process.env, FYODOR_STORE_PATH: join(root, 'default store 文.db') };
  contains(run(tui, [], { env, input: ':resource create note Welcome "My draft"\nquit\n' }), 'Command exit 0');
  contains(run(tui, ['--snapshot'], { env }), 'workspace', 'Welcome', 'My draft');
  contains(run(tui, ['--snapshot', '--store', env.FYODOR_STORE_PATH], { env }), 'Welcome');
  contains(run(tui, ['--namespace', 'other', '--snapshot', '--size', '45x14'], { env }),
    'GET STARTED', 'Your workspace is empty', ':resource create note Ideas "My draft"');
  contains(run(tui, [...base, '--snapshot'], { env }), 'Note 00');
  for (const args of [['--store'], ['--namespace'], ['--store', '--snapshot'], ['--namespace', 'test', '--namespace', 'other']]) {
    run(tui, args, { env, expected: 2 });
  }
  for (const options of [['--theme', 'not-a-theme'], ['--color', 'invalid']]) {
    run(tui, [...base, ...options], { expected: 2 });
  }
  assert.equal(lines(run(tui, ['--themes'])).length, 10);
  contains(run(tui, ['--licenses']), 'Copyright (c) 2021 Catppuccin');
  contains(run(tui, ['--help']), '--filter', '--kind', '--preview', '--snapshot');

  function browse(args, input = '', expected = 0) {
    const out = run(tui, [...base, ...args], { input, expected });
    assert(!/[\x1b\x80-\uffff]/.test(out));
    return out;
  }
  // Historical reads must preserve the actual head.
  Object.assign(entry, { title: 'Recent note 21', metadata: { status: 'review' },
    content: 'LONG_' + 'a'.repeat(600) + '_CONTENT_END' });
  run(cli, [...base, 'resource', 'import', '1'], { input: JSON.stringify(entry) });
  let out = browse(['--plain'], 'filter rEcEnT\nhistory 1\nopen 1 1\nmeta 1\nopen 1\nquit\n');
  contains(out, 'Recent note 21', 'Latest 2 revisions', 'Revision 1', 'Revision 2', 'review',
    'Provenance', escaped, '_CONTENT_END');
  assert(!out.includes('Note 00'));
  out = browse(['--filter', uris.at(-1)], 'list\nclear\n/NOTE\nnext\nprev\nnext\nopen 2\n');
  contains(out, 'Page 1   1 item', 'Page 2   2 items', '_CONTENT_END');
  assert.equal(out.match(/Note 00/g)?.length, 3);
  out = browse([], 'filter missing\nopen 1\nclear\nopen 2 0\nhistory 1 2\n');
  contains(out, 'Page 1   0 items');
  assert.equal(out.match(/Invalid resource number/g)?.length, 3);
  out = browse([], ':resource list\x00ignored\nhelp\n');
  contains(out, 'Invalid command line', ':COMMAND');
  assert(!out.includes('Command exit'));

  for (const [columns, rows] of [[1, 1], [44, 7], [45, 8], [80, 24], [108, 24], [300, 100]]) {
    const frame = browse(['--snapshot', '--size', columns + 'x' + rows]);
    assert.equal(lines(frame).length, rows);
    assert(lines(frame).every(line => line.length < columns));
    if (columns === 44) contains(frame, 'Resize');
    if (columns >= 45) contains(frame, 'Fyodor | Resources', 'Note 00', 'TITLE');
    if (columns >= 108) contains(frame, 'PREVIEW', escaped);
    else assert(!frame.includes('PREVIEW'));
  }
  const frame = browse(['--snapshot', '--filter', 'recent']);
  contains(frame, 'Recent note 21', 'r2 ');
  assert(!frame.includes('Note 00'));
  contains(browse(['--snapshot', '--filter', 'zzzzzz']), 'No matching resources');
  // At the split threshold a preview belongs to the right pane. On a
  // narrower display opt-in previews stack below the rows, leaving room for
  // the selected row, metadata and content. Footer keys are always complete.
  for (const [width, height] of [[45, 8], [45, 13], [45, 14], [58, 14], [64, 15], [80, 24],
    [94, 20], [95, 14], [128, 29], [160, 32], [300, 100]]) {
    for (const mode of ['auto', 'on', 'off']) {
      const frame = lines(browse(['--snapshot', '--preview', mode, '--size', width + 'x' + height]));
      assert.equal(frame.length, height);
      assert(frame.every(row => row.length < width));
      assert(frame.slice(-2).every(row => !row.includes('...')));
      contains(frame.at(-1), 'q Quit');
      const preview = frame.findIndex(row => row.includes('PREVIEW'));
      if (height < 14 || mode === 'off' || (mode === 'auto' && width < 95)) {
        assert.equal(preview, -1);
        assert(!frame.join('').includes('injected'));
        if (width >= 80) contains(frame[2], 'UPDATED');
      } else {
        assert(width < 95 ? preview > 3 : preview === 2);
        contains(frame.join('\n'), 'Note 00', 'body', escaped);
      }
    }
  }
  run(cli, [...base, 'resource', 'create', 'document', 'Recent note document', 'document text']);
  const docs = browse(['--snapshot', '--kind', 'document', '--filter', 'rEcEnt']);
  contains(docs, '[document]', '/rEcEnt', 'Recent note document', 'document text');
  assert(!docs.includes('Recent note 21'));
  out = browse(['--kind', 'note'], 'list\nnext\nfilter recent\nkind document\nkind all\nkind unknown\nclear\n');
  contains(out, 'Kind: note', 'Page 2   2 items', 'Recent note 21', 'Kind: document', 'Recent note document',
    'Page 1   2 items\n', 'Unknown resource kind', 'Page 1   20 items');
  for (const options of [['--preview', 'maybe'], ['--kind', 'unknown'], ['--preview'], ['--kind']]) {
    browse(options, '', 2);
  }
  for (const size of ['-1x20', '300x0', '301x25', '100x101', '80x24oops']) {
    browse(['--snapshot', '--size', size], '', 2);
  }
  browse(['--plain', '--snapshot'], '', 2);
  browse(['--size', '80x24'], '', 2);
});
console.log('Native TUI fallback, paging, shared commands and safe text passed');
