// Shared palette integration and native training CSVs through both TUI entry points.
import assert from 'node:assert/strict';
import { appendFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { contains, lines, run, workspace } from './tui_test.mjs';

const env = { ...process.env };
delete env.FYODOR_THEME;
function cli(args, expected = 0, overrides = {}) {
  return run(process.argv[2], args, { expected, env: { ...env, ...overrides }, timeout: 15000 });
}

const ids = lines(cli(['--themes']));
assert(ids.length && ids.every(Boolean) && new Set(ids).size === ids.length);
assert.deepEqual(lines(cli(['--monitor', '--themes'])), ids);
assert.equal(cli(['--monitor', '--licenses']), cli(['--licenses']));
for (const id of ids) {
  const output = cli(['--monitor', '--theme', id, '--color', 'truecolor', '--snapshot']);
  contains(output, 'FYODOR');
  assert(!output.includes('\x1b'));
}
for (const opt of ['--theme', '--color']) cli(['--monitor', opt, 'missing', '--snapshot'], 2);
cli(['--monitor', '--theme'], 2);
cli(['--monitor', '--snapshot'], 2, { FYODOR_THEME: 'missing' });
contains(cli(['--monitor', '--snapshot', '--theme', ids[0]], 0, { FYODOR_THEME: 'missing', NO_COLOR: '1' }), 'FYODOR');
console.log('Shared palettes, licenses, ' + ids.length + ' plain snapshots, invalid options and environment override passed');

function snapshot(args, expected = 0) {
  const output = cli(['--monitor', '--snapshot', ...args], expected);
  assert(!output.includes('\x1b'));
  return output;
}
workspace('fyodor metrics ', root => {
  const path = join(root, 'training.csv');
  const metrics = (...args) => snapshot(['--metrics', path, ...args]);
  for (const intro of [snapshot(['--view', 'overview']), cli(['--monitor', '--help'])]) {
    contains(intro, 'Native Fyodor', 'fyodor train --capabilities');
    assert(!intro.includes('--backend') && !intro.includes('Archived CSV'));
  }
  contains(snapshot(['--model', path], 1), 'Cannot open model file');
  writeFileSync(path, 'GGUF');
  contains(snapshot(['--model', path], 1), 'malformed or truncated');

  const header = 'step,loss,tokens_per_second,compute,validation_loss,learning_rate,backend\n';
  writeFileSync(path, header + '1,3,10,cpu,4,0.002,native\n2,2,20,cpu,,0.002,native\n' +
    '3,1,30,cpu,,0.002,native\n4,0,20,cpu,,0.002,');
  let frame = metrics('--chart', 'validation');
  contains(frame, 'TRAINING / Native Fyodor / cpu', 'Step 3', 'LAST 3 UPDATES', 'Loss down from 3',
    'Low 1 at step 3', 'Mean 20 tokens/s', 'Validation loss 4 (step 1)', 'Learning rate 0.002',
    '1 of 3 values', 'Validation loss / 4 .. 4', 'TOKENS/S');
  contains(metrics('--view', 'overview'), 'WORKSPACE', 'MODEL INSPECTION', 'TRAINING METRICS',
    'Native Fyodor', 'Step 3', 'fyodor train');
  for (const [width, height] of [[48, 16], [60, 19], [80, 30], [100, 28], [240, 80]]) {
    const small = metrics('--size', width + 'x' + height);
    contains(small, 'Native Fyodor', 'Step 3', 'Loss 1', '0.002', 'training.csv', 'q quit', 'z zoom');
    assert.equal(lines(small).length, height);
    if (/^[\x00-\x7f]+$/.test(path)) assert(lines(small).every(row => [...row].length === width), small);
  }
  const zoom = metrics('--size', '48x16', '--zoom', '--chart', 'validation');
  contains(zoom, 'Step 3', 'Validation loss / 4 .. 4', '1 of 3 values', 'training.csv');
  assert(!zoom.includes('Learning rate 0.002'));
  const narrow = snapshot(['--view', 'overview', '--size', '48x30']);
  contains(narrow, 'fyodor train --capabilities', 'fyodor train --help', 'q quit');

  // Rolling statistics cannot mix archived providers and the active trainer.
  writeFileSync(path, header + '1,8,500,cpu,5,0.2,pytorch\n2,2,12,cpu,,0.002,tensorflow\n');
  frame = metrics('--chart', 'validation');
  contains(frame, 'Archived CSV', 'LAST 1 UPDATE', 'Mean 12 tokens/s', 'Validation loss / no samples available');
  assert(!frame.includes('(step 1)'));
  appendFileSync(path, '3,1,14,cuda,,0.002,native\n');
  frame = metrics();
  contains(frame, 'TRAINING / Native Fyodor / cuda', 'Mean 14 tokens/s');
  assert(!frame.includes('Archived CSV'));
  writeFileSync(path, header + '100,9,200,cpu,6,0.01,native\n1,2,5,cpu,,0.01,native\n' +
    '2,2,5,cpu,,0.01,\n3,1,9,cpu,,0.01,\x1b[2J\n');
  frame = metrics();
  contains(frame, 'Native Fyodor', 'Step 2', 'Loss flat from 2', 'LAST 2 UPDATES', '1 rejected');
  assert(!frame.includes('(step 100)'));

  writeFileSync(path, 'step,loss,tokens_per_second\n1,0,999\n' +
    Array.from({ length: 10 }, (_, i) => (i + 2) + ',' + (i + 2) + ',1\n').join(''));
  frame = metrics('--chart', 'rate');
  contains(frame, 'Native Fyodor', 'LAST 10 UPDATES', 'Mean 1 tokens/s', 'Loss up from 2', 'Tokens/s / 1 .. 999');
  for (const bad of ['47x16', '100x81', '80x24junk', '999999999999999x16']) snapshot(['--size', bad], 2);
  for (const opt of ['--view', '--chart']) snapshot([opt, 'invalid'], 2);
  cli(['--monitor', '--size', '90x25'], 2);
});
console.log('Native training, archived CSVs, restarts, graph gaps, compact layouts and inspection failures passed');
