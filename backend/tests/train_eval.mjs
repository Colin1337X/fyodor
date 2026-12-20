// Held-out evaluation must preserve exact training and recovery trajectories.
import assert from 'node:assert/strict';
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { cli, fixture, sameModel, testFile } from './train_fixture.mjs';

const count = await fixture(cli(), 'eval', async ({ root, run }) => {
  const corpus = testFile(root, 'corpus.txt', 'abc'.repeat(30));
  const sft = testFile(root, 'sft.tsv', 'a\tbc\nabc\tcabcabc\nc\tacba\n');
  const dpo = testFile(root, 'dpo.tsv', 'a\tbc\tc\nabc\tcabcabc\tccabc\nc\tacba\tabc\n');
  const validation = join(root, '한글-🐾');
  mkdirSync(validation);
  const evalCorpus = testFile(validation, 'corpus.txt', 'abacbc'.repeat(8));
  const evalSft = testFile(validation, 'sft.tsv', 'ac\tbcabc\na\tc\n');
  const evalDpo = testFile(validation, 'dpo.tsv', 'ac\tbcabc\tcabc\na\tc\tb\n');
  const train = (name, steps, settings = [], options = {}) =>
    run(name, steps, settings, { evaluation: true, ...options });
  const loss = record => record.metrics.map(row => row.loss);
  const base = await train('base', 2);
  for (const [mode, data, held] of [
    ['pretrain', corpus, evalCorpus], ['cpt', corpus, evalCorpus], ['sft', sft, evalSft], ['dpo', dpo, evalDpo],
  ]) {
    const settings = ['--mode', mode, '--data', data];
    if (mode !== 'pretrain') settings.push('--base', base.model, '--rank', '2');
    const enabled = [...settings, '--eval-data', held, '--eval-every', '2'];
    const plain = await train(mode + '-plain', 5, settings);
    const full = await train(mode + '-eval', 5, enabled);
    const first = await train(mode + '-first', 2, enabled);
    const resume = first.checkpoint;
    const resumed = await train(mode + '-resume', 3, enabled, { resume });
    sameModel(plain, full);
    sameModel(full, resumed);
    assert.deepEqual(loss(plain), loss(full));
    assert.deepEqual(loss(full), loss(first).concat(loss(resumed)));
    assert.deepEqual(full.evaluations.map(row => row.eval_step), ['0', '2', '4', '5']);
    assert.deepEqual(resumed.evaluations.map(row => row.eval_step), ['2', '4', '5']);
    resumed.evaluations.forEach((row, index) => {
      assert.ok('validation_loss' in row);
      assert.equal(row.validation_loss, full.evaluations[index + 1].validation_loss);
    });
    assert.deepEqual(full.metrics.filter(row => row.validation_loss).map(row => row.step), ['2', '4', '5']);
    for (const row of plain.metrics) {
      assert.equal(row.validation_loss, '');
      assert.equal(row.eval_ms, '');
    }
    const limited = await train(mode + '-limited', 5, [...enabled, '--eval-records', '1']);
    assert.ok(limited.evaluations.length && limited.evaluations.every(row => row.eval_records === '1'));
    assert.equal(limited.checkpoint_sha256, plain.checkpoint_sha256);
    const changed = [...enabled, '--eval-records', '1', '--threads', '3'];
    const toggled = await train(mode + '-toggled', 3, changed, { resume });
    assert.equal(toggled.checkpoint_sha256, full.checkpoint_sha256);
  }

  const rejected = [
    ['--eval-every', '0'], ['--eval-every', '-1'], ['--eval-records', '-1'],
    ['--eval-every', '1'], ['--eval-records', '1'], ['--eval-data', join(root, 'absent')],
  ];
  for (const [index, options] of rejected.entries()) await train('invalid-' + index, 1, options, { failure: true });
  const malformed = testFile(validation, 'bad.tsv', 'no tabs\n');
  await train('malformed', 1, [
    '--mode', 'sft', '--base', base.model, '--data', sft, '--eval-data', malformed,
  ], { failure: true });
  const empty = testFile(validation, 'empty.txt', '');
  await train('empty', 1, ['--eval-data', empty], { failure: true });

  // Interrupt the initial pass at its published boundary, before any update.
  const long = testFile(validation, 'long.txt', 'abc'.repeat(40000));
  const stopped = await train('stop-eval', 5, ['--eval-data', long], { stop: 'evaluation' });
  assert.deepEqual(stopped.evaluations, []);
  assert.deepEqual(stopped.metrics, []);
  assert.match(stopped.stdout, /stopping step=0/);
  const resumed = await train('stop-resume', 5, [], { resume: stopped.checkpoint });
  sameModel(resumed, await train('stop-plain', 5));
});
console.log('Evaluation, exact training, masking, fixed subset and stop passed in', count, 'processes.');
