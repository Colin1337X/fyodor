// Exercise the interactive resource browser through a private POSIX terminal.
import { join } from 'node:path';
import { pty, run, workspace } from './tui_test.mjs';
if (process.platform === 'win32') process.exit(77);
const [tui, cli, helper] = process.argv.slice(2);
workspace('fyodor-resource-pty-', root => {
  const base = ['--store', join(root, 'workspace.db'), '--namespace', 'test'];
  for (let i = 0; i < 2; i++) {
    const entry = {
      schema: 1, uri: 'fyodor://writing/notes/00000000-0000-4000-8000-00000000000' + (i + 1),
      title: 'Note ' + i, content: 'UNIQUE_DETAIL_' + i, metadata: {}, provenance: {},
    };
    if (!i) for (let j = 0; j < 50; j++) entry.content += '\nLONG_LINE_' + String(j).padStart(3, '0');
    run(cli, [...base, 'resource', 'import'], { input: JSON.stringify(entry) });
  }
  const steps = [
    ['', 'local administrator'],
    ['f', '[note]'],
    ['f', '/ Search title'],
    ['v', 'UPDATED'],
    ['v', 'PREVIEW'],
    ['\x1b[B\r', 'UNIQUE_DETAIL_1'],
    ['b\x1bOA\r', 'UNIQUE_DETAIL_0'],
    ['\x1b[F', 'LONG_LINE_049'],
    ['j', 'LONG_LINE_027'], // End keeps the final 23 rows visible.
    ['\x1b[H', 'UNIQUE_DETAIL_0'],
    ['\x1b[6~', 'LONG_LINE_025'],
    ['\x1b[5~', 'UNIQUE_DETAIL_0'],
    ['b\x1b[6~\r', 'UNIQUE_DETAIL_1'],
    ['b\x1b[5~\r', 'UNIQUE_DETAIL_0'],
    [':resource lis\x1b[3~t\r', 'Command exit 0'],
    [':wrong\x1b:resource list\r', 'Command exit 0'],
    ["?jjj:resource 'unterminated\r", 'Command syntax error:'],
    ['?jjj:resource import\r', 'Import packages through the CLI.'],
    [':DRAFT_MARKER\x1b[A', ':resource import'],
    ['\x1b[A', ":resource 'unterminated"],
    ['\x1b[B\x1b[B', ':DRAFT_MARKER'],
    ['\x1b:resource list\r', 'Command exit 0'],
    [':\x1b[A\r', 'Command exit 0'],
    [':\x1b[A\x1b[A', ':resource import'],
  ];
  for (let i = 0; i < 18; i++) {
    steps.push([(i ? '' : '\x1b') + ':HISTORY_' + String(i).padStart(2, '0') + '\r', 'Command exit']);
  }
  steps.push(
    [':' + '\x1b[A'.repeat(20), ':HISTORY_02'],
    ['\x1b:' + 'x'.repeat(160) + 'TAIL_MARKER', 'TAIL_MARKER'],
    ['\x7fZ', 'TAIL_MARKEZ'],
    ['\x1b:' + 'x'.repeat(8192) + '\x1b[A\x1b[B\r', 'Command too long; discarded.'],
    [':\x1b[A', ':HISTORY_17'],
    ['\x1b:resource 한글🙂   \x17list\r', 'Command exit 0'],
    ['?', 'Browse: j/k'],
    [':wrong\x15resource list\r', 'Command exit 0'],
    ['?', 'Browse: j/k'],
    [':' + 'x'.repeat(8192) + '\x15resource list\r', 'Command exit 0'],
    ['q', '\x1b[?1049l'],
  );
  pty(helper, tui, [...base, '--color', 'none'], steps);
});
console.log('Resource PTY navigation, command errors, Escape lookahead and restoration passed');
