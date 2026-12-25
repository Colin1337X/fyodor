import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { basename, join, resolve } from 'node:path';
import { contains, launcherSession, pty, run, workspace } from './tui_test.mjs';

const [, , binary, helper] = process.argv;
const cli = resolve(binary);
const suffix = process.platform === 'win32' ? '.exe' : '';
const options = { encoding: 'utf8', windowsHide: true, timeout: 5000 };

workspace('fyodor launch ', dir => {
  const path = join(dir, '한글 workspace.db');
  process.env.FYODOR_STORE_PATH = path;
  const bare = spawnSync(cli, [], { ...options, input: '1\noverview\n' });
  assert.equal(bare.status, 2);
  assert.equal(bare.stdout, '');
  contains(bare.stderr, 'CLI, TUI or GUI');
  for (const mode of ['cli', 'tui', 'gui']) {
    assert.equal(run(cli, [mode, '--help']), run(cli, ['help', mode]));
    assert.equal(run(cli, [mode, '-h']), run(cli, ['help', mode]));
  }
  assert.equal(run(cli, ['cli', 'resource', 'kinds']), run(cli, ['resource', 'kinds']));
  run(cli, ['cli', 'unknown'], { expected: 2 });
  assert(!existsSync(path), 'A help or usage path opened the workspace');

  // A private installation lets us exercise both missing and present siblings
  // without launching a real desktop or relying on the optional GUI build.
  const local = join(dir, basename(cli));
  copyFileSync(cli, local);
  if (process.platform === 'win32') {
    const installed = join(dir, 'backend', 'fyodor.exe');
    mkdirSync(join(dir, 'backend'));
    copyFileSync(cli, installed);
    copyFileSync(cli, join(dir, 'fyodor-desktop.exe'));
    run(installed, ['gui', 'resource', 'kinds'], { expected: 1 });
    writeFileSync(join(dir, 'Start-Fyodor.cmd'), '@echo off\r\n');
    assert.equal(run(installed, ['gui', 'resource', 'kinds']), run(cli, ['resource', 'kinds']));
    contains(run(installed, ['doctor']), '../fyodor-desktop');
  }
  if (helper) {
    pty(helper, local, [], [['', 'Choose 1-3 or q'], ['3\r', 'That interface is missing'], ['q\r', 'q']]);
  }
  for (const mode of ['gui', 'tui']) {
    const name = 'fyodor-' + mode;
    const missing = spawnSync(local, [mode], options);
    assert.equal(missing.status, 1);
    contains(missing.stderr, 'Missing ' + name);
    copyFileSync(cli, join(dir, name + suffix));
    assert.match(run(local, ['doctor']), new RegExp('found\\s+' + name));
    if (helper) {
      // Each copied CLI should launch its own chooser in the same terminal.
      pty(helper, local, [], [['', 'Choose 1-3 or q'], [mode.toUpperCase() + '\r', 'Choose an interface'], ['q\r', 'q']]);
    }
    // Use the CLI as an argv probe for spaces, quotes and literal shell syntax.
    const args = ['--store', path, '--namespace', mode, 'resource'];
    const title = 'A "quoted" title & $HOME';
    const body = 'C:\\folder with space\\';
    const { uri } = JSON.parse(run(local, [mode, ...args, 'create', 'note', title, body]));
    const note = JSON.parse(run(cli, [...args, 'export', uri]));
    assert.equal(note.title, title);
    assert.equal(note.content, body);
    run(local, [mode, 'unknown'], { expected: 2 });
  }
  if (helper) {
    pty(helper, cli, [], [...launcherSession, ['q\r', 'q']]);
    pty(helper, cli, ['cli'], [['', 'fyodor>'], ['exit\r', 'exit']]);
    const scope = ['--store', path, '--namespace', 'workspace', 'resource'];
    const { uri } = JSON.parse(run(cli, [...scope, 'list']));
    const note = JSON.parse(run(cli, [...scope, 'export', uri]));
    assert.equal(note.title, 'A short note');
    assert.equal(note.content, 'c:\\data\\한글');
  }
});
console.log('Launcher modes, sibling discovery, argument forwarding and exit status passed');
