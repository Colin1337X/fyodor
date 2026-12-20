// Paired CPU microbenchmarks using GGML public MUL_MAT. No GPU or model.
import { copyFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { basename, join, resolve } from 'node:path';
import { spawnSync } from 'node:child_process';
import { check, cli, digest, equal, median, options, save } from '../../../scripts/bench_common.mjs';

export function rows(csv) {
  // The probe writes an unquoted type name followed by numeric fields.
  const rows = csv.split(/\r?\n/).map(line => line.split(',')).filter(r => r.length > 6);
  check(rows.length === 8 && rows.every(r => r.length === 37 &&
    r.slice(1).every(v => v.trim() && Number.isFinite(Number(v)))), 'Incomplete trials');
  return rows;
}

export function compare({ stock, fast }) {
  const times = (pair, i) => pair.flatMap(trial => trial[i].slice(6).map(v => Number(v) * 1000));
  return stock[0].map((first, i) => {
    check([...stock, ...fast].every(t => equal(t[i].slice(0, 6), first.slice(0, 6))), 'Mismatched workloads');
    const [k, m, columns, threads, weight_bytes] = first.slice(1, 6).map(Number);
    check([k, m, columns, threads, weight_bytes].every(Number.isSafeInteger), 'Invalid workload shape');
    const baseline = times(stock, i), candidate = times(fast, i);
    const stock_ms = median(baseline), fast_ms = median(candidate), ratio = stock_ms / fast_ms;
    check(Number.isFinite(ratio), 'Invalid timing');
    console.log(first[0], k, m, columns, stock_ms.toFixed(4), 'ms vs', fast_ms.toFixed(4), 'ms (' + ratio.toFixed(3) + 'x)');
    return { type: first[0], k, m, columns, threads, weight_bytes, stock_ms, fast_ms, ratio,
      stock_trials_ms: baseline, fast_trials_ms: candidate };
  });
}

function run(build, stock) {
  const order = ['stock', 'fast', 'fast', 'stock'];
  const binaries = {}, outputs = new Set(), csvs = { stock: [], fast: [] };
  for (const [key, folder] of Object.entries({ stock, fast: join(build, 'build/bin') })) {
    const directory = join(build, key + '-test');
    mkdirSync(directory);
    for (const file of [join(build, 'probe.exe'), join(folder, 'ggml-cpu.dll'), join(stock, 'ggml-base.dll')]) {
      copyFileSync(file, join(directory, basename(file)));
    }
    binaries[key] = digest(join(directory, 'ggml-cpu.dll'));
  }
  for (const key of order) {
    const cwd = join(build, key + '-test'), base = join(cwd, 'pair' + (csvs[key].length + 1));
    const data = base + '.bin';
    const result = spawnSync(join(cwd, 'probe.exe'), [data, '4', '31'], { cwd, encoding: 'utf8', windowsHide: true });
    if (result.error) throw result.error;
    check(result.status === 0, key + ' failed (' + result.status + ') ' + result.stderr);
    if (key === 'fast') {
      check(/^fyodor_cpu_four_calls: 130\s*$/m.test(result.stderr), 'All 130 custom dispatches are required on a supported CPU');
    }
    writeFileSync(base + '.csv', result.stdout);
    outputs.add(digest(data));
    csvs[key].push(rows(result.stdout));
  }
  check(outputs.size === 1, 'Synthetic outputs changed');
  save(join(build, 'paired.json'), { synthetic: true, order, output_sha256: [...outputs][0],
    dll_sha256: binaries, rows: compare(csvs) });
}

cli(import.meta, argv => {
  const args = options(argv, ['build', 'stock']);
  run(resolve(args.build), resolve(args.stock));
});
