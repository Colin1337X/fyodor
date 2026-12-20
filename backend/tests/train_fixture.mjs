// Common native trainer fixtures for Unicode paths, validation and stop/resume.
import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import { closeSync, constants, existsSync, mkdtempSync, openSync, rmSync, writeFileSync, writeSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { readSteps, sha256 } from '../../scripts/training_metrics.mjs';

export function cli(allowCompute = true) {
  const options = { evidence: { type: 'string' }, help: { type: 'boolean', short: 'h' } };
  if (allowCompute) options.compute = { type: 'string', default: 'cpu' };
  const { values, positionals } = parseArgs({ options, allowPositionals: true });
  if (values.help || positionals.length !== 1 || (allowCompute && !['cpu', 'cuda'].includes(values.compute))) {
    console.log('Usage: node', process.argv[1], 'TRAINER [--evidence FILE]', allowCompute ? '[--compute cpu|cuda]' : '');
    process.exit(values.help ? 0 : 2);
  }
  const trainer = resolve(positionals[0]);
  if (values.compute === 'cuda') {
    const { cuda } = JSON.parse(execFileSync(trainer, ['--capabilities'], { timeout: 30_000, windowsHide: true }));
    assert.equal(typeof cuda, 'boolean');
    if (!cuda) {
      console.log('CUDA training device unavailable');
      process.exit(77);
    }
  }
  return { ...values, trainer };
}

export function testFile(folder, name, content) {
  const file = join(folder, name);
  writeFileSync(file, content);
  return file;
}

// Node's regular POSIX child stdio channels can be socket pairs. The trainer
// intentionally accepts only a FIFO, so supply a real anonymous-lifetime FIFO.
function fifo(root, before) {
  const path = join(root, 'control.fifo');
  execFileSync('mkfifo', ['-m', '600', path], { timeout: 5000 });
  const read = openSync(path, constants.O_RDONLY | constants.O_NONBLOCK);
  const write = openSync(path, constants.O_WRONLY | constants.O_NONBLOCK);
  rmSync(path);
  if (before) writeSync(write, 'S');
  return { read, write };
}

async function processRun(command, stop, root) {
  const before = stop === 'before';
  const pipe = stop && process.platform !== 'win32' ? fifo(root, before) : undefined;
  const options = {
    stdio: [pipe?.read ?? (stop ? 'pipe' : 'ignore'), 'pipe', 'pipe'],
    timeout: 30_000, killSignal: 'SIGKILL', windowsHide: true,
  };
  let child, released = false, stdout = '', stderr = '', failure;
  function closeControl(send) {
    released = true;
    if (pipe) {
      try { if (send) writeSync(pipe.write, 'S'); }
      finally { closeSync(pipe.write); }
    } else child.stdin.end(send ? 'S' : undefined);
  }
  try {
    child = spawn(command[0], command.slice(1), options);
    child.stdin?.on('error', error => { failure = error; });
    if (before) closeControl(!pipe);
    child.stderr.setEncoding('utf8').on('data', data => { stderr += data; });
    child.stdout.setEncoding('utf8').on('data', data => {
      stdout += data;
      if (!stop || released || !stdout.includes('\n')) return;
      const first = stdout.split('\n', 1)[0];
      try {
        assert.ok(first.startsWith(stop === 'evaluation' ? 'evaluation_start step=0' : 'step=1 '), first);
        closeControl(stop === 'command' || stop === 'evaluation');
        if (stop === 'disconnect') {
          stdout = first + '\n';
          child.stdout.destroy();
        }
      } catch (error) {
        failure = error;
        child.kill('SIGKILL');
      }
    });
    const code = await new Promise((accept, reject) => {
      child.once('error', reject);
      child.once('close', accept);
    });
    if (failure) throw failure;
    if (stop) assert.ok(released, 'No control boundary reached for ' + stop);
    assert.notEqual(code, null, 'Trainer timed out or received a signal');
    return { exit_code: code, stdout: stdout.replaceAll('\r\n', '\n'), stderr: stderr.replaceAll('\r\n', '\n') };
  } finally {
    if (pipe) {
      closeSync(pipe.read);
      if (!released) closeSync(pipe.write);
    }
  }
}

export async function fixture(args, prefix, body) {
  const root = mkdtempSync(join(tmpdir(), 'fyodor-' + prefix + '-'));
  const records = [];
  try {
    const { trainer, compute } = args;
    async function run(name, steps, settings = [], {
      target = root, resume, stop, existing = false, failure = false, data = join(root, 'corpus.txt'),
      dimension = 16, context = 16, accumulate = 3, evaluation = false, paths = false,
    } = {}) {
      const path = ext => join(target, name + '.' + ext);
      const model = path('gguf'), checkpoint = path('ckpt'), metrics = path('csv');
      if (existing) writeFileSync(model, 'preserve existing output');
      const command = [trainer, ...(compute ? ['--compute', compute] : []), '--data', data,
        '--output', model, '--checkpoint', checkpoint, '--metrics', metrics, '--steps', String(steps),
        '--accumulate', String(accumulate), '--dimension', String(dimension), '--ff', String(dimension * 2),
        '--layers', '1', '--heads', '2', '--kv-heads', '1', '--context', String(context), ...settings];
      if (resume) command.push('--resume', resume);
      if (stop) command.push('--control-stdin', '1');
      const record = { name, command, ...await processRun(command, stop, root) };
      records.push(record);
      if (failure) {
        if (paths) assert.equal(record.exit_code, 1, JSON.stringify(record));
        else {
          assert.notEqual(record.exit_code, 0, JSON.stringify(record));
          assert.ok(!existsSync(model) && !existsSync(checkpoint));
        }
      } else {
        assert.equal(record.exit_code, existing ? 1 : 0, JSON.stringify(record));
        if (paths) assert.ok(record.stdout.includes('exported=' + model));
        const rows = readSteps(metrics);
        record.model_sha256 = sha256(model);
        record.checkpoint_sha256 = sha256(checkpoint);
        if (evaluation) {
          record.metrics = rows;
          record.evaluations = record.stdout.split('\n').filter(s => s.startsWith('eval_step='))
            .map(line => Object.fromEntries(line.trim().split(/\s+/).map(item => item.split('='))));
        } else {
          if (!paths) record.steps = rows.length;
          record.losses = rows.map(row => row.loss);
        }
      }
      return { ...record, model, checkpoint };
    }
    await body({ root, run, records });
  } finally {
    rmSync(root, { recursive: true, force: true, maxRetries: 3 });
  }
  if (args.evidence) writeFileSync(args.evidence, JSON.stringify(records, null, 2));
  return records.length;
}

export function sameModel(left, right, includeLosses = false) {
  for (const key of ['model_sha256', 'checkpoint_sha256', ...(includeLosses ? ['losses'] : [])]) {
    assert.deepEqual(left[key], right[key], left.name + ' vs ' + right.name + ' ' + key);
  }
}
