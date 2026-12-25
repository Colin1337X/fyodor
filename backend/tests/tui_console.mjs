// Only a hidden private console receives synthetic input. No desktop actions.
import { spawnSync } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { launcherSession, workspace } from './tui_test.mjs';
if (process.platform !== 'win32') process.exit(77);

const key = code => 0x10000 + code;
const up = key(0x26), down = key(0x28), left = key(0x25);
const help = 'Browse: j/k', success = 'Command exit 0';
function step(input, visible = [], absent = []) {
  const keys = [];
  for (const item of [input].flat()) {
    if (typeof item === 'number') keys.push(item);
    else for (let i = 0; i < item.length; i++) keys.push(item.charCodeAt(i));
  }
  return { keys, visible: [visible].flat(), absent: [absent].flat() };
}

const editing = [
  step(':' + 'x'.repeat(160) + 'TAIL_MARKER', 'TAIL_MARKER'),
  step('\bZ', 'TAIL_MARKEZ'),
  step('\x1b?', help),
  step(key(0x23), 'Generation is synchronous', help),
  step(key(0x24), help),
  step(key(0x22), [], help),
  step(key(0x21), help),
  step("?jjj:resource 'unterminated\r", 'Command syntax error:'),
  step('?jjj:resource import\r', 'Import packages through the CLI.'),
  step(':DRAFT_MARKER', ':DRAFT_MARKER'),
  step(up, ':resource import'),
  step(up, ":resource 'unterminated"),
  step(down, ':resource import'),
  step(down, ':DRAFT_MARKER'),
  step('\x1b:resource 한글😀   \x17list\r', success),
  step('?', help),
  step(':wrong\x15resource list\r', success),
  step(':😀', '\\xf0\\x9f\\x98\\x80'),
  // Cancelled or interrupted UTF-16 pairs cannot leak into a new command.
  step('\x1b:\ud83d\x1b:\ude00resource list\r', success),
  step('?', help),
  step([':\ud83d', left, '\ude00resource list\r'], success),
  step('a', ':resource create note '),
  step(['Launch "TUI_DETAIL_01"', left, 'X'], 'TUI_DETAIL_01X"'),
  step('\r', [success, 'fyodor://writing/notes/']),
  step('b/launch\r', ['Launch', '/launch']),
  step('f', ['[note]', '/launch']),
  step('f', '/launch', '[note]'),
  step('v', ['Launch'], ['PREVIEW', 'TUI_DETAIL_01X']),
  step('v', ['PREVIEW', 'TUI_DETAIL_01X']),
  step('\r', ['READING', 'TUI_DETAIL_01X']),
  step('m', ['METADATA', 'Provenance']),
  step('h', ['REVISION HISTORY', 'Revision 1']),
  step(':resource history \t', 'fyodor://writing/notes/'),
  step('\x1bb/\x15no_matches\r', 'No matching resources'),
  step('\x1b', 'Launch', '/no_matches'),
];
const cases = [];
for (const quit of ['q', '\x03']) {
  for (const color of ['truecolor', '256', '16', 'none']) {
    cases.push({ color, actions: [
      step('', 'Fyodor | Resources'),
      step('?', help),
      step(':resource list\r', success),
      step('t', 'Theme: Fyodor Dark'),
      ...(color === 'none' && quit === 'q' ? editing : []),
      step(quit),
    ] });
  }
}

if (process.argv[3]) cases.push({
  launcher: resolve(process.argv[3]),
  actions: [...launcherSession.map(([input, output]) => step(input, output)), step('q\r')],
});

workspace('fyodor-console-', cwd => {
  const env = {
    ...process.env, TERM: 'xterm', FYODOR_TUI_TEST: resolve(process.argv[2]),
    FYODOR_STORE_PATH: join(cwd, 'prompt test.db'),
    FYODOR_CONSOLE_SOURCE: fileURLToPath(new URL('./tui_console.cs', import.meta.url)),
  };
  writeFileSync(join(cwd, 'cases.json'), JSON.stringify(cases));
  const ps = join(process.env.SystemRoot, 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe');
  const compile = '$ErrorActionPreference="Stop"; Add-Type -Path $env:FYODOR_CONSOLE_SOURCE ' +
    '-ReferencedAssemblies System.Web.Extensions.dll -OutputAssembly fixture.exe -OutputType ConsoleApplication';
  const error = join(cwd, 'error.txt');
  for (const [file, args] of [[ps, ['-NoProfile', '-NonInteractive', '-Command', compile]], [join(cwd, 'fixture.exe'), []]]) {
    const proc = spawnSync(file, args, { cwd, env, windowsHide: true, timeout: 27000, encoding: 'utf8' });
    if (proc.error) throw proc.error;
    if (proc.status !== 0) throw new Error(existsSync(error) ? readFileSync(error, 'utf8') : proc.stderr);
  }
});
console.log('Private console input, editing, history and restoration passed for all four color modes');
