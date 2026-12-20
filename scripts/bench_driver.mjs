// Both protocols use one long-lived process. Persist each raw driver line
// before validating it, so a failure can be investigated or resumed offline.
import fs from 'node:fs';
import { join } from 'node:path';
import { spawn } from 'node:child_process';
import { check, read, utc } from './bench_common.mjs';
import { sampler, summary, watch } from './monitor_split.mjs';
export const numbered = (prefix, i) => prefix + '-' + String(i).padStart(2, '0') + '.json';
async function* lines(stream) {
  let buf = Buffer.alloc(0);
  for await (const chunk of stream) {
    buf = Buffer.concat([buf, chunk]);
    let end;
    while ((end = buf.indexOf(10)) !== -1) {
      check(end < 65536, 'Oversized driver output');
      yield buf.subarray(0, end + 1);
      buf = buf.subarray(end + 1);
    }
    check(buf.length < 65536, 'Oversized driver output');
  }
  check(!buf.length, 'Incomplete driver line');
}
export async function drive({
  out,
  exe,
  args,
  env,
  jobs,
  data,
  prefix,
  prompt,
  validate,
  report,
  after,
}) {
  sampler();
  const log = join(out, 'run.log'),
    trace = join(out, 'monitor.jsonl'),
    records = join(out, 'attempts.jsonl'),
    offset = data.attempts.length;
  fs.writeFileSync(records, data.attempts.map((x) => JSON.stringify(x) + '\n').join(''), { flag: 'wx' });
  const fd = fs.openSync(log, 'wx');
  let p;
  try {
    p = spawn(exe, args.map(String), { env, windowsHide: true, stdio: ['pipe', 'pipe', fd] });
  } finally {
    fs.closeSync(fd);
  }
  let failure;
  const done = new Promise((r) => {
    p.on('error', (e) => {
      failure = e;
      r(-1);
    });
    p.on('close', r);
  });
  p.stdin.on('error', (e) => {
    failure = e;
  });
  const interrupt = () => {
    failure = new Error('Interrupted');
    p.kill();
  };
  process.once('SIGINT', interrupt);
  let mon;
  try {
    if (!p.pid) {
      await done;
      throw failure ?? new Error('Driver failed to start');
    }
    fs.writeFileSync(join(out, 'pid'), String(p.pid));
    mon = watch(p.pid, trace)
      .then(() => summary(trace))
      .catch((e) => {
        (data.errors ?? data.blockers).push('Device sampling incomplete. ' + e.message);
      });
    const stream = lines(p.stdout);
    for (const [index, job] of jobs.entries()) {
      const row = { ...job, valid: false, started: utc() };
      console.log(index, job.name, job.round, 'pid', p.pid);
      try {
        const input = prompt(job);
        if (index + 1 === jobs.length) p.stdin.end(input);
        else p.stdin.write(input);
        const { value: line } = await stream.next();
        if (failure) throw failure;
        check(line, 'Driver exited without a measurement');
        const file = join(out, numbered(prefix, index + offset));
        fs.writeFileSync(file, line, { flag: 'wx' });
        const raw = JSON.parse(line),
          ids = raw.ids;
        validate({ row, raw, ids, index, log: read(log) });
        row.valid = true;
        console.log(row.name, row.rate.toFixed(3), 'tok/s, p95', row.p95_ms.toFixed(3), 'ms');
      } catch (e) {
        row.error = e.message;
        throw e;
      } finally {
        row.finished = utc();
        fs.appendFileSync(records, JSON.stringify(row) + '\n');
        data.attempts.push(row);
        report(out, data);
      }
    }
    const timer = setTimeout(() => p.kill(), 120000);
    try {
      check((await stream.next()).done && (await done) === 0, 'Abnormal driver shutdown');
    } finally {
      clearTimeout(timer);
    }
    after?.(read(log));
  } finally {
    process.removeListener('SIGINT', interrupt);
    if (p.exitCode === null && p.signalCode === null) p.kill();
    await done;
    const traceResult = await mon;
    if (traceResult) data.monitor = traceResult;
  }
}
