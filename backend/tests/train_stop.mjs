// Stop a native trainer at a published update, then compare against an uninterrupted run.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { closeSync, existsSync, openSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { cli, fixture, sameModel, testFile } from './train_fixture.mjs';

const args = cli();
const count = await fixture(args, 'stop', async ({ root, run, records }) => {
  const corpus = testFile(root, 'corpus.txt', 'abc'.repeat(15));
  const sft = testFile(root, 'sft.tsv', 'a\tbc\nabc\tabcabc\nc\tacba\n');
  const dpo = testFile(root, 'dpo.tsv', 'a\tbc\tc\nabc\tabcabc\tcabc\nc\tacba\tabc\n');

  async function train(name, steps, settings = [], options = {}) {
    const record = await run(name, steps, settings, { dimension: 32, ...options });
    if (options.stop) {
      const step = options.stop === 'disconnect' ? record.steps :
        Number(/stopping step=(\d+)/.exec(record.stdout)?.[1]);
      assert.equal(step, record.steps, record.stdout);
      assert.ok(step < steps && (options.stop === 'before' ? step === 0 : step >= 1), record.stdout);
    }
    if (options.existing) {
      assert.equal(readFileSync(record.model, 'utf8'), 'preserve existing output');
      assert.match(record.stderr, /GGUF output must be a new writable path/);
    }
    return record;
  }

  const base = await train('base', 2);
  for (const mode of ['pretrain', 'cpt', 'sft', 'dpo']) {
    const settings = ['--mode', mode];
    if (mode !== 'pretrain') settings.push('--base', base.model, '--rank', '4');
    if (mode === 'sft' || mode === 'dpo') settings.push('--data', mode === 'sft' ? sft : dpo);
    for (const stop of ['command', 'eof', 'disconnect']) {
      const name = mode + '-' + stop;
      const stopped = await train(name, 5000, settings, { stop });
      const reference = await train(name + '-reference', stopped.steps, settings);
      const resumed = await train(name + '-resumed', 3, settings, { resume: stopped.checkpoint });
      const full = await train(name + '-full', stopped.steps + 3, settings);
      sameModel(stopped, reference, true);
      sameModel(resumed, full);
      assert.deepEqual(stopped.losses.concat(resumed.losses), full.losses);
    }
  }
  const zero = await train('before-first-update', 5000, [], { stop: 'before' });
  const resumed = await train('zero-resumed', 3, [], { resume: zero.checkpoint });
  sameModel(resumed, await train('zero-reference', 3), true);
  await train('save-failure', 5000, [], { stop: 'command', existing: true });

  // A regular file must never be consumed as the control pipe.
  const output = join(root, 'invalid.gguf');
  const command = [args.trainer, '--compute', args.compute, '--data', corpus, '--output', output,
    '--control-stdin', '1', '--dimension', '32', '--ff', '64', '--layers', '1',
    '--heads', '2', '--kv-heads', '1', '--context', '16'];
  const fd = openSync(corpus, 'r');
  try {
    const result = spawnSync(args.trainer, command.slice(1), {
      stdio: [fd, 'pipe', 'pipe'], timeout: 30_000, windowsHide: true, encoding: 'utf8',
    });
    if (result.error) throw result.error;
    assert.equal(result.status, 2);
    assert.match(result.stderr, /requires a pipe/);
    assert.ok(!existsSync(output));
    records.push({ name: 'reject-regular-stdin', command, exit_code: result.status, stderr: result.stderr });
  } finally {
    closeSync(fd);
  }
});
console.log('Safe stop, exact checkpoints, exports and losses passed in', count, 'processes.');
