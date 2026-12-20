// Unicode paths, exact resume and exclusive-output protection in the native CLI.
import assert from 'node:assert/strict';
import { copyFileSync, existsSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { sha256 } from '../../scripts/training_metrics.mjs';
import { cli, fixture, sameModel, testFile } from './train_fixture.mjs';

const count = await fixture(cli(false), 'unicode', async ({ root, run }) => {
  const unicode = join(root, '한글 🐾 café');
  mkdirSync(unicode);
  const asciiData = testFile(root, 'corpus.txt', 'a한🙂bc'.repeat(3));
  const data = join(unicode, '자료 🐾.txt');
  copyFileSync(asciiData, data);
  const sft = testFile(unicode, '지도.tsv', 'a\tbc\nabc\tabcabc\nc\tacba\n');
  const dpo = testFile(unicode, '선호.tsv', 'a\tbc\tc\nabc\tabcabc\tcabc\nc\tacba\tabc\n');
  const train = (name, steps, settings = [], options = {}) => run(name, steps, settings, {
    data, target: unicode, context: 32, paths: true, ...options,
  });
  const { model } = await train('base', 2, ['--data', asciiData], { target: root });
  const base = join(unicode, '모델 🐾.gguf');
  copyFileSync(model, base);
  for (const mode of ['pretrain', 'cpt', 'sft', 'dpo']) {
    const settings = ['--mode', mode];
    if (mode !== 'pretrain') settings.push('--base', base, '--rank', '4');
    if (mode === 'sft' || mode === 'dpo') settings.push('--data', mode === 'sft' ? sft : dpo);
    const first = await train(mode + '-첫', 2, settings);
    const resumed = await train(mode + '-재개', 3, settings, { resume: first.checkpoint });
    const full = await train(mode + '-전체', 5, settings);
    sameModel(resumed, full);
    assert.deepEqual(first.losses.concat(resumed.losses), full.losses);
    // Checkpoint identity follows bytes even when inputs are relocated.
    const asciiSettings = settings.map(arg => arg === base ? model : arg);
    if (mode !== 'sft' && mode !== 'dpo') asciiSettings.push('--data', asciiData);
    const resume = join(root, mode + '.ckpt');
    copyFileSync(first.checkpoint, resume);
    const moved = await train(mode + '-moved', 3, asciiSettings, { target: root, resume });
    sameModel(moved, resumed, true);
  }
  const zero = await train('중지', 5000, [], { stop: 'before' });
  assert.equal(zero.losses.length, 0);
  const resumed = await train('중지-재개', 3, [], { resume: zero.checkpoint });
  sameModel(resumed, await train('stop-reference', 3, [], { target: root }), true);
  for (const flag of ['--output', '--checkpoint', '--metrics']) {
    const path = testFile(unicode, flag.slice(2) + '-보호.bin', Buffer.from('keep existing bytes\0\xff', 'latin1'));
    const before = sha256(path);
    await train('protect-' + flag.slice(2), 1, [flag, path], { failure: true });
    assert.equal(sha256(path), before);
  }
  const corrupt = testFile(unicode, '손상.ckpt', 'NYARUN\x01\0');
  const rejected = await train('corrupt', 1, [], { resume: corrupt, failure: true });
  assert.ok(!existsSync(rejected.model));
});
console.log('Unicode training paths passed in', count, 'native processes.');
