import { join, resolve } from 'node:path';
import {
  cli,
  options,
  digest,
  ids_hash,
  check,
  equal,
  median,
  read,
  json,
  save,
  stringify,
} from './bench_common.mjs';

import { Vocab } from './prepare_decode_suite.mjs';
import { CASES, workload } from './qualify_decode.mjs';
import { schedule, DEPTH, validate } from './run_split.mjs';
import { numbered } from './bench_driver.mjs';
export function audit(dir) {
  const d = json(join(dir, 'results.json'));
  check(
    d.mode === 'hardware' &&
      d.scope === 'primary' &&
      d.protocol === 'split-64k-v1' &&
      d.outputs === 512 &&
      d.repetitions === 5 &&
      !d.blockers.length,
    'Incomplete primary run',
  );
  check(d.monitor.exited && d.monitor.exit_code === 0, 'Driver exit unconfirmed');
  const rows = read(join(dir, 'attempts.jsonl'))
      .trimEnd()
      .split(/\r?\n/)
      .map((x) => JSON.parse(x)),
    pair = (r) => [r.round, r.name];
  check(
    equal(rows, d.attempts) && equal(rows.map(pair), d.schedule),
    'Attempt order disagrees with the report',
  );
  check(
    equal(rows.filter((r) => !r.warmup).map(pair), schedule(CASES, 0, 5)),
    'Expected all 15 measured trials',
  );
  const starts = [0];
  for (const s of d.previous_sessions ?? []) starts.push(starts.at(-1) + s.completed);
  const [cfg] = Object.values(d.configs),
    hashes = {},
    retrieval = [];
  check(Object.keys(d.configs).length === 1, 'Expected one configuration');
  for (const [n, start] of starts.entries()) {
    const part = rows.slice(start, starts[n + 1]);
    check(
      equal(
        part.filter((r) => r.warmup).map((r) => r.name),
        CASES,
      ),
      'Expected one set of warmups per process',
    );
    const log = read(join(dir, n + 1 < starts.length ? 'session-' + n + '.log' : 'run.log')),
      head = log.slice(0, 131072);
    const markers = log
      .split(/\r?\n/)
      .filter((line) => /^FY_(ROUND|DECODE)/.test(line))
      .map((s) => s.trim());
    for (const [k, row] of part.entries()) {
      check(row.valid && row.warmup === row.round < 0 && row.size === DEPTH, 'Unusable trial');
      check(
        markers[2 * k] === 'FY_ROUND index=' + k + ' initial_depth=0' &&
          /^FY_DECODE depth=65536 prefill=[0-9.]+ output=512$/.test(markers[2 * k + 1]),
        'Unexpected reset or decode depth',
      );
      const raw = json(join(dir, numbered('driver', start + k)));
      if (row.name === 'retrieval' && !row.warmup) retrieval.push(raw.ids);
      validate(raw, cfg, head, d.placement);
      check(
        Object.keys(raw).every((key) => equal(row[key], raw[key])),
        'Raw record disagrees with report',
      );
      hashes[row.name] ??= raw.output_hash;
      check(hashes[row.name] === raw.output_hash, 'Repeated generation disagrees');
    }
  }
  check(
    equal(
      d.summary.map((s) => s.workload),
      CASES,
    ),
    'Incomplete workload summary',
  );
  for (const s of d.summary) {
    const group = rows.filter((r) => r.name === s.workload && !r.warmup);
    check(
      s.trials === 5 && group.length === 5 && s.median === median(group.map((r) => 512 / r.seconds)),
      'Incorrect workload median',
    );
  }
  return [
    {
      model_sha256: d.model_sha256,
      driver_sha256: d.build.driver_sha256,
      measured: 15,
      warmups: rows.length - 15,
      measured_tokens: 15 * 512,
      output_sha256: hashes,
      sessions: starts.length,
      summary: d.summary,
    },
    retrieval,
  ];
}
export function score_lookup(vocab, source, sequences) {
  const matches = [...source.matchAll(/Orchid-65536 inventory code: ([a-f0-9]{12})/g)];
  check(matches.length === 1, 'Expected one inventory code');
  const target = matches[0][1];
  let exact = 0,
    contains = 0;
  for (const seq of sequences) {
    const answer = vocab
      .decode(seq)
      .split(/<turn\|>|<eos>/, 1)[0]
      .split('<channel|>')
      .at(-1)
      .trim();
    if (answer === target) exact++;
    if (answer.includes(target)) contains++;
  }
  return { queries: 1, repetitions: sequences.length, target_percent: 90, exact, contains };
}
cli(import.meta, (argv) => {
  const a = options(argv, ['run', 'root', 'model', 'suite'], { out: null });
  const [result, ids] = audit(a.run);
  check(digest(a.model) === result.model_sha256, 'Wrong model');
  const vocab = new Vocab(resolve(a.root), resolve(a.model)),
    prompt = workload(a.suite, 'retrieval', DEPTH),
    saved = json(join(a.run, 'manifest.json'));
  const keys = saved.inputs.filter((i) => i.name === 'retrieval');
  check(
    keys.length === 1 && ids_hash(vocab.tokenize(prompt, true)) === keys[0].ids,
    'Wrong retrieval input',
  );
  result.lookup = score_lookup(vocab, prompt, ids);
  save(a.out ?? join(a.run, 'audit.json'), result);
  console.log(stringify(result));
});
