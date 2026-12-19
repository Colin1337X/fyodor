"""Run or report a normal-speed Gemma decode comparison (Python 3.11+)."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / 'backend/benchmarks'
MONITOR = BENCH / 'gpu-monitor-20261114'
REFERENCE = BENCH / 'aligned-prefix-runtime-20261114'
NATIVE_SOURCE = BENCH / 'mtp-joint-base-v2-20261114/generation.c'
CONTEXTS = {'short': 25, 'long': 8205}
MODES = ('ordinary', 'mtp-serial2', 'mtp-batch2', 'mtp-joint3')
TARGET_PERCENT = 125
OUTPUT_TOKENS = 32
MODE_SET = 'joint-base'
REFERENCE_REVISION = '5266f24da75dc449bd56cbed7addb9c8e4a6a73e'
TARGET_MODEL = Path('E:/models/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf')
DRAFT_MODEL = TARGET_MODEL.with_name('mtp-gemma-4-12B-it.gguf')
PROMPT_START = '<|turn>user\n'
PROMPT_END = ('Write a numbered list of twenty concise facts about the Moon.<turn|>\n'
              '<|turn>model\n<|channel>thought\n<channel|>')
ERRORS = (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError,
          OverflowError, subprocess.SubprocessError)


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    with path.open('x', encoding='utf-8') as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write('\n')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validators():
    # The legacy audit imports its sibling as "coverage". Bind that module
    # only during loading, so environments with coverage.py installed work too.
    coverage = load_module('decode_gpu_coverage', MONITOR / 'coverage.py')
    previous = sys.modules.get('coverage')
    sys.modules['coverage'] = coverage
    sys.path.insert(0, str(MONITOR))
    try:
        native = load_module('decode_native_audit', MONITOR / 'audit_generation.py')
    finally:
        sys.path.pop(0)
        if previous is None:
            del sys.modules['coverage']
        else:
            sys.modules['coverage'] = previous
    llama = load_module('decode_llama_intervals', REFERENCE / 'llama_intervals.py')
    comparison = load_module('decode_generation_comparison', REFERENCE / 'compare_generation.py')
    return native, llama, coverage, comparison


def case_order():
    return [(round_, mode) for round_ in range(3)
            for mode in (reversed(MODES) if round_ == 1 else MODES)]


def attempt_order(paired):
    return [(context, block, engine) for context in CONTEXTS
            for block, engines in enumerate((('fyodor', 'llama'), ('llama', 'fyodor'))
                                            if paired else (('fyodor',),))
            for engine in engines]


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def summary(milliseconds):
    require(bool(milliseconds) and all(positive(value) for value in milliseconds),
            'Missing or invalid decode durations')
    rates = [OUTPUT_TOKENS * 1000 / value for value in milliseconds]
    require(all(positive(value) for value in rates), 'Invalid decode throughput')
    return dict(repetitions=len(rates), tokens_per_second=statistics.mean(rates),
                stdev=statistics.stdev(rates) if len(rates) > 1 else None,
                decode_ms=milliseconds)


def historical(path):
    source = read_json(path)
    result = dict(kind='historical normal-speed archive', accepted_benchmark=False,
                  comparison='unavailable', contexts={}, source_sha256=digest(path),
                  reasons=['No fresh matching llama.cpp reference or continuous per-process GPU audit.'])
    require(source['instrumented'] is False and source['accepted_benchmark'] is False,
            'Unexpected historical benchmark evidence type')
    require(source['status'] == 'completed', 'Historical run did not complete')
    require(re.fullmatch(r'[0-9a-f]{64}', source['binary_sha256']), 'Missing archived binary identity')
    require([row['context'] for row in source['runs']] == list(CONTEXTS), 'Incomplete historical contexts')
    result['recorded_binary'] = source['binary']
    result['recorded_binary_sha256'] = source['binary_sha256']
    result['recorded_settings'] = source['environment']
    for run in source['runs']:
        context = run['context']
        require(run['status'] == 'completed' and type(run['exit_code']) is int and run['exit_code'] == 0,
                f'{context} historical process failed')
        for key, prompt_key, generated_key in (('cases', 'prompt', 'generated'),
                                               ('decode_measurements', 'prompt_tokens', 'generated_tokens')):
            rows = run[key]
            require([(row['round'], row['mode']) for row in rows] == case_order(),
                    f'{context} historical case inventory differs')
            require(all(type(row['round']) is int and type(row[prompt_key]) is int and
                        row[prompt_key] == CONTEXTS[context] and type(row[generated_key]) is int and
                        row[generated_key] == OUTPUT_TOKENS for row in rows),
                    f'{context} historical workload differs')
        require(all(row['parity'] is True for row in run['cases']), f'{context} output parity failed')
        result['contexts'][context] = {'fyodor': {mode: summary([
            row['decode_ms'] for row in run['decode_measurements'] if row['mode'] == mode]) for mode in MODES}}
    return result


def prompt_ids(folder, context):
    left, right = [[int(token) for token in (folder / f'{context}-{engine}.ids').read_text().split()]
                   for engine in ('fyodor', 'llama')]
    require(left == right and len(left) == CONTEXTS[context] and all(token >= 0 for token in left),
            f'{context} prompt token proof differs')
    return left


def check_dispatch(stderr):
    expected = {'mtp-serial2': 'serial; proposal window=2', 'mtp-batch2': 'batched; proposal window=2',
                'mtp-joint3': 'batched; proposal window=3'}
    cases = re.split(r'^CASE round=\d+ mode=(\S+)\n', stderr, flags=re.M)
    require('CUDA native metadata Q4: selected' in cases[0], 'Native CUDA metadata dispatch missing')
    for mode, log in zip(cases[1::2], cases[2::2]):
        if mode in expected:
            require('MTP target: resident borrowed KV; assistant: host/assisted' in log.splitlines() and
                    f'MTP verification: {expected[mode]}' in log.splitlines(), f'Native {mode} dispatch missing')
        if mode == 'mtp-joint3':
            require('MTP joint base: enabled; proposal window=3' in log.splitlines(), 'Native joint dispatch missing')


def inspect_attempt(attempt, context, engine, ids, modules):
    native, llama, coverage, comparison = modules
    process = read_json(attempt / 'process.json')
    pid, bounds = native.lifetime(process)
    stdout = (attempt / 'stdout.log').read_text(encoding='utf-8')
    stderr = (attempt / 'stderr.log').read_text(encoding='utf-8')
    require(not re.search(r'compute.sanitizer|compile_time_memcheck=1|SANITIZER_MODULE', stdout + stderr, re.I),
            'Instrumented process output')
    monitor_path = attempt / 'gpu-monitor.json'
    monitor = read_json(monitor_path) if monitor_path.exists() else {}
    samples_path = attempt / 'gpu-pdh.jsonl'
    samples = [json.loads(line) for line in samples_path.read_text().splitlines()] if samples_path.exists() else []
    luid = monitor.get('adapter', {}).get('counter_luid', '')
    reasons = []
    if not (monitor.get('ready') is True and monitor.get('successful_stop') is True and
            not monitor.get('errors') and luid):
        reasons.append('Per-process GPU monitor lifecycle evidence is missing or invalid')
    if process.get('monitoring') is not True or process.get('idle_gate_passed') is not True:
        reasons.append('Monitor or desktop idle gate did not pass')
    if process.get('competing_processes') != []:
        reasons.append('Process observer reported missing or competing GPU activity evidence')
    if engine == 'fyodor':
        result = native.audit_run(process, stdout, stderr, samples, luid=luid,
                                  lifetimes={pid: bounds}, mode_set=MODE_SET)
        check_dispatch(stderr)
        rows = result['observations']
        require(all(row['interval']['prompt'] == CONTEXTS[context] for row in rows),
                f'{context} measured native prompt count differs')
        text = comparison.native_text(stdout)
    else:
        rows = llama.parse(stdout, ids, bounds)
        for row in rows:
            row['coverage'] = coverage.audit(samples, luid=luid, start=row['start'], end=row['end'],
                                              lifetimes={pid: bounds})
        text = bytes.fromhex(rows[0]['text_hex'])
    for row in rows:
        audit = row['coverage']
        if not audit['sampled_coverage_clear']:
            reasons.extend(audit['errors'])
        elif not any(event['process_id'] == pid and event['known_workload'] for event in audit['positive_engines']):
            reasons.append('No positive GPU engine activity attributed to the benchmark child')
    return dict(rows=rows, output=text, reasons=sorted(set(reasons)), luid=luid, bounds=bounds)


def inspect_pair(native, reference, context, comparator):
    comparison = comparator.compare(native['rows'], reference['rows'], native['output'], mode_set=MODE_SET)
    require(comparison['prompt_tokens'] == CONTEXTS[context], 'Cross-engine prompt length differs')
    require(native['luid'] == reference['luid'], 'Benchmarks used different monitored adapters')
    return comparison['output_sha256']


def inventory(folder):
    reports = {'seal.json', 'RESULTS.md', 'results.json'}
    return {path.relative_to(folder).as_posix(): digest(path) for path in sorted(folder.rglob('*'))
            if path.is_file() and path.relative_to(folder).as_posix() not in reports}


def validate_manifest(manifest):
    require(type(manifest['schema']) is int and manifest['schema'] == 1 and
            manifest['kind'] == 'normal-speed-generation', 'Unsupported run manifest')
    require(manifest['workload'] == workload() and type(manifest['paired']) is bool,
            'Run workload differs from this report contract')
    require(manifest['settings'] == normalize_settings(manifest['settings']), 'Invalid normal timing settings')
    models = manifest['models']
    require({Path(key).name for key in models} == {TARGET_MODEL.name, DRAFT_MODEL.name} and len(models) == 2 and
            all(re.fullmatch(r'[0-9a-f]{64}', model['sha256']) and type(model['size']) is int and model['size'] > 0
                for model in models.values()), 'Missing model identity')
    executables = manifest['executables']
    require(set(executables) == ({'fyodor', 'llama'} if manifest['paired'] else {'fyodor'}),
            'Missing executable identity')
    for engine in executables.values():
        require(re.fullmatch(r'[0-9a-f]{64}', engine['sha256']) and
                manifest['input_sha256'][engine['path']] == engine['sha256'], 'Invalid executable hash')
    expected = {}
    for context, block, engine in attempt_order(manifest['paired']):
        arguments = [str(TARGET_MODEL)] if engine == 'llama' else []
        expected[f'{context}-{block + 1}-{engine}'] = [executables[engine]['path'], *arguments, context]
    require(manifest['commands'] == expected, 'Incomplete or unexpected benchmark commands')


def saved(folder):
    result = dict(kind='fresh normal-speed generation', accepted_benchmark=False,
                  comparison='unavailable', contexts={}, reasons=[], target_met=False)
    seal = read_json(folder / 'seal.json')
    require(inventory(folder) == seal['sha256'], 'Run evidence changed or is incomplete')
    manifest = read_json(folder / 'manifest.json')
    validate_manifest(manifest)
    result['manifest_sha256'] = seal['sha256']['manifest.json']
    result['started_utc'] = manifest['started_utc']
    result['reference_revision'] = manifest.get('reference_revision')
    result['reasons'].extend(seal['errors'])
    if not manifest['paired']:
        result['reasons'].append('Native-only run has no fresh llama.cpp denominator.')
    modules = validators()
    measured = {context: {} for context in CONTEXTS}
    previous_end = 0
    for context, block, engine in attempt_order(manifest['paired']):
        try:
            ids = prompt_ids(folder, context) if manifest['paired'] else None
            attempt = folder / f'{context}-{block + 1}-{engine}'
            process = read_json(attempt / 'process.json')
            require(process['command'] == manifest['commands'][attempt.name] and process['context'] == context,
                    'Transcribed command or context differs')
            row = inspect_attempt(attempt, context, engine, ids, modules)
            require(row['bounds'][0] >= previous_end, 'Engine order changed or process lifetimes overlap')
            previous_end = row['bounds'][1]
            measured[context][block, engine] = row
            result['reasons'].extend(f'{attempt.name}: {reason}' for reason in row['reasons'])
        except ERRORS as error:
            result['reasons'].append(f'{context}, block {block + 1}, {engine}: {error}')
    for context, runs in measured.items():
        cell = {'fyodor': {}}
        result['contexts'][context] = cell
        for mode in MODES:
            times = [row['interval']['milliseconds'] for (_, engine), run in runs.items()
                     if engine == 'fyodor' for row in run['rows'] if row['mode'] == mode and row['round'] > 0]
            if times:
                cell['fyodor'][mode] = summary(times)
        times = [row['decode_ms'] for (_, engine), run in runs.items()
                 if engine == 'llama' for row in run['rows'] if row['round'] > 0]
        if times:
            cell['llama'] = summary(times)
    if manifest['paired'] and not result['reasons']:
        try:
            require(manifest['reference_revision'] == REFERENCE_REVISION, 'Unexpected reference revision')
            for context, runs in measured.items():
                outputs = [inspect_pair(runs[block, 'fyodor'], runs[block, 'llama'], context, modules[3])
                           for block in (0, 1)]
                require(outputs[0] == outputs[1], f'{context} output differs across engine orders')
                result['contexts'][context]['output_sha256'] = outputs[0]
            for cell in result['contexts'].values():
                for rate in cell['fyodor'].values():
                    rate['percent_of_llama'] = 100 * rate['tokens_per_second'] / cell['llama']['tokens_per_second']
            result['comparison'] = 'fresh comparable generation'
            result['target_met'] = any(all(cell['fyodor'][mode]['percent_of_llama'] >= TARGET_PERCENT
                                          for cell in result['contexts'].values()) for mode in MODES)
        except ERRORS as error:
            result['reasons'].append(str(error))
    return result


def workload():
    return dict(prompt_family='Gemma chat Moon prompt, long adds 4090 repetitions of Hello. ',
                prompt_tokens=CONTEXTS, output_tokens=OUTPUT_TOKENS, sampling='greedy',
                metric='mean per-round output tokens/s; model load and prefill excluded',
                timing='decode loop including first token selected from prefill logits',
                warmup_round=0, timed_rounds=[1, 2], fyodor_modes=list(MODES), fyodor_kv='F32',
                reference=dict(threads=6, batch=512, ubatch=512, kv='F32',
                               flash_attention=False, gpu='CUDA0', gpu_layers=99))


def normalize_settings(source):
    values = source.get('environment', source)
    require(isinstance(values, dict) and all(re.fullmatch(r'NYA_[A-Z0-9_]+', key) and
            isinstance(value, str) and '\0' not in value for key, value in values.items()),
            'Expected explicit NYA_ string settings')
    result = {key: value for key, value in values.items()
              if not any(marker in key for marker in ('PROFILE', 'TRACE', 'DEBUG', 'SANIT', 'SYNC'))}
    result.update(NYA_COMPUTE='cuda', NYA_CPU_THREADS='6', NYA_CUDA_BATCH='512',
                  NYA_KV_TYPE='f32', NYA_CUDA_PROFILE='0', NYA_GENERATION_PROFILE='1',
                  NYA_MTP_TRACE='1', NYA_BENCH_MODE_SET=MODE_SET)
    return result


def common_environment():
    prefixes = ('NYA_', 'LLAMA_', 'GGML_', 'CUDA_', 'NV_', 'NVIDIA_', 'COMPUTE_SANITIZER', 'NSIGHT_', 'CUPTI_')
    return {key: value for key, value in os.environ.items() if not key.upper().startswith(prefixes)}


def check_proof(proof, path):
    expected = {str((ROOT / name).resolve()).casefold(): value for name, value in proof['sha256'].items()}
    require(digest(path) == expected.get(str(path.resolve()).casefold()),
            f'Artifact absent from supplied proof or hash changed: {path}')


def copy_prompt_proof(folder, model):
    source = REFERENCE / 'prompt-token-parity'
    proof_path = source / 'result.json'
    proof = read_json(proof_path)
    require(Path(proof['model']) == model and proof['cpu_only'] is True, 'Prompt proof model or method differs')
    shutil.copyfile(proof_path, folder / 'prompt-proof.json')
    for path in (NATIVE_SOURCE, REFERENCE / 'llama_generation.c'):
        code = path.read_text()
        require(all(json.dumps(fragment) in code for fragment in (PROMPT_START, 'Hello. ', PROMPT_END)) and
                'i<4090' in code, f'Prompt constructor differs: {path}')
    for context in CONTEXTS:
        path = source / f'{context}.txt'
        check_proof(proof, path)
        expected = PROMPT_START + ('Hello. ' * 4090 if context == 'long' else '') + PROMPT_END
        require(path.read_bytes() == expected.encode(), f'{context} prompt bytes differ')
        for engine in ('fyodor', 'llama'):
            path = source / f'{context}-{engine}.stdout'
            check_proof(proof, path)
            shutil.copyfile(path, folder / f'{context}-{engine}.ids')
        prompt_ids(folder, context)


def prepare(args, folder):
    paired = not args.native_only
    settings = normalize_settings(read_json(args.settings))
    binary = args.fyodor.resolve()
    require(binary.suffix.lower() == '.exe', 'Expected a normal native benchmark executable')
    proof = read_json(args.fyodor_build)
    require(proof['build_passed'] is True, 'Native build proof did not pass')
    for path in (binary, NATIVE_SOURCE):
        check_proof(proof, path)
    commands = [command for command in proof['commands']
                if str(binary).casefold() in [str(Path(arg)).casefold() for arg in command]]
    require(len(commands) == 1 and str(NATIVE_SOURCE).casefold() in
            [str(Path(arg)).casefold() for arg in commands[0]], 'Native executable lacks matching build command')
    require(not any(re.search(r'sanitize|instrument-functions|memcheck', arg, re.I) for arg in commands[0]),
            'Native build command indicates diagnostic instrumentation')
    banner = binary.read_bytes()
    require(b'Generation interval:' in banner and b'SANITIZER_MODULE' not in banner,
            'Binary lacks native timing endpoints or contains a sanitizer marker')
    shutil.copyfile(args.fyodor_build, folder / 'fyodor-build-proof.json')
    identity = load_module('decode_model_identity', BENCH / 'mtp-joint-base-v2-20261114/model_identity.py').verify_gemma()
    models = {str(Path(name).resolve()): data for name, data in identity['models'].items()}
    require(set(models) == {str(TARGET_MODEL.resolve()), str(DRAFT_MODEL.resolve())}, 'Unexpected model identities')
    inputs = {binary, NATIVE_SOURCE, Path(__file__).resolve(), args.fyodor_build.resolve(), args.settings.resolve()}
    inputs.update(MONITOR.glob('*.py'))
    inputs.update([BENCH / 'gemma4-qkv-20261029/environment.py',
                   BENCH / 'gpu-activity-20261114/cuda_identity.py'])
    for key in ('NYA_CUDA_BLAS_LIBRARY', 'NYA_CUDA_NVRTC'):
        if key in settings:
            inputs.add(Path(settings[key]).resolve())
    common = common_environment()
    env = {'fyodor': {**common, **settings}}
    executable = {'fyodor': binary}
    reference = None
    if paired:
        build_path = REFERENCE / 'llama-generation-build.json'
        build = read_json(build_path)
        require(build['upstream_revision'] == REFERENCE_REVISION, 'Unexpected reference revision')
        reference = ROOT / 'build-cuda/aligned-generation-20261114/llama-generation-c17.exe'
        libraries = ROOT / '.tools/llama-b10809-cuda'
        for path in [reference, REFERENCE / 'llama_generation.c'] + list(libraries.glob('*.dll')):
            key = path.relative_to(ROOT)
            if path == reference or path.suffix != '.dll' or str(key) in build['sha256']:
                check_proof(build, path)
            inputs.add(path)
        for library in ('llama.dll', 'ggml.dll', 'ggml-base.dll', 'ggml-cuda.dll', 'cublas64_13.dll', 'cublasLt64_13.dll'):
            check_proof(build, libraries / library)
        require(not any(reference.parent.glob('*.dll')), 'Unexpected DLL beside reference executable')
        require(not any(ROOT.glob('*.dll')), 'Unexpected DLL in benchmark working directory')
        shutil.copyfile(build_path, folder / 'llama-build-proof.json')
        copy_prompt_proof(folder, TARGET_MODEL)
        inputs.update([build_path, REFERENCE / 'llama_intervals.py', REFERENCE / 'compare_generation.py'])
        executable['llama'] = reference
        env['llama'] = {**common, 'PATH': str(libraries) + os.pathsep + common['PATH']}
    commands = {}
    for context, block, engine in attempt_order(paired):
        arguments = [str(TARGET_MODEL)] if engine == 'llama' else []
        commands[f'{context}-{block + 1}-{engine}'] = [str(executable[engine]), *arguments, context]
    manifest = dict(schema=1, kind='normal-speed-generation', paired=paired, started_utc=utc(),
                    workload=workload(), working_directory=str(ROOT), commands=commands,
                    reference_revision=REFERENCE_REVISION if paired else None,
                    runner_checkout=dict(revision=subprocess.check_output(
                        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                        tracked_status=subprocess.check_output(
                            ['git', 'status', '--porcelain=v1', '-uno'], cwd=ROOT, text=True).splitlines()),
                    platform=platform.platform(), processor=platform.processor(), settings=settings,
                    normal_timing='Direct child launch; generation timing endpoints enabled; kernel profiling disabled',
                    child_paths={key: value['PATH'] for key, value in env.items()}, models=models,
                    executables={key: dict(path=str(path), sha256=digest(path)) for key, path in executable.items()},
                    input_sha256={str(path): digest(path) for path in sorted(inputs)})
    return manifest, env


def utc():
    return datetime.now(timezone.utc).isoformat()


def collect_attempt(folder, context, command, env, gate, monitor, timeout):
    from contextlib import nullcontext

    folder.mkdir()
    row = dict(context=context, command=command, observer_clock='qpc', monitoring=monitor is not None,
               competing_processes=[], started_utc=utc())
    try:
        gate.configure(folder)
        row['preflight'] = gate.idle()
        with (monitor.capture(folder) if monitor else nullcontext()) as observer:
            with (folder / 'stdout.log').open('xb') as stdout, (folder / 'stderr.log').open('xb') as stderr:
                row['spawn_before_seconds'] = time.perf_counter()
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                         stdout=stdout, stderr=stderr)
                row.update(spawn_after_seconds=time.perf_counter(), process_id=child.pid)
                try:
                    gate.set_active_pid(child.pid)
                    poll_end = time.monotonic() + timeout
                    row['samples'] = []
                    while child.poll() is None:
                        if observer:
                            observer.check_alive()
                        sample = gate.snapshot()
                        row['samples'].append(sample)
                        competitors = gate.competitors(sample)
                        if competitors:
                            row['competing_processes'].extend(competitors)
                            raise RuntimeError('Competing GPU activity observed')
                        require(time.monotonic() < poll_end, 'Benchmark child exceeded its timeout')
                        try:
                            child.wait(timeout=1)
                        except subprocess.TimeoutExpired:
                            pass
                finally:
                    if child.poll() is None:
                        row['terminated_by_observer'] = True
                        child.kill()
                        child.wait(timeout=15)
                    row.update(exit_observed_seconds=time.perf_counter(), exit_code=child.returncode)
                    gate.set_active_pid(None)
                require(child.returncode == 0, f'Benchmark child exited with {child.returncode}')
        row['postflight'] = gate.idle()
        row['idle_gate_passed'] = True
    except BaseException as error:
        row['observer_error'] = str(error) or type(error).__name__
        raise
    finally:
        row['finished_utc'] = utc()
        write_json(folder / 'process.json', row)


def render(result):
    heading = '# Normal-speed Gemma decode benchmark'
    lines = [heading, '', f"Evidence: {result['kind']}. Comparison: {result['comparison']}.", '',
             '| Context | Prompt tokens | Engine / mode | Outputs | Repetitions | Mean tok/s | SD | % of llama.cpp |',
             '|---|---:|---|---:|---:|---:|---:|---:|']
    for context, cell in result['contexts'].items():
        modes = dict(cell['fyodor'])
        if 'llama' in cell:
            modes['llama.cpp'] = cell['llama']
        for mode, rate in modes.items():
            sd = f"{rate['stdev']:.3f}" if rate['stdev'] is not None else '—'
            percent = f"{rate['percent_of_llama']:.2f}%" if 'percent_of_llama' in rate else '—'
            lines.append(f"| {context} | {CONTEXTS[context]} | {mode} | {OUTPUT_TOKENS} | "
                         f"{rate['repetitions']} | {rate['tokens_per_second']:.3f} | {sd} | {percent} |")
    lines.extend(['', 'Each rate measures the decode loop, including the first token selected from prefill logits.',
                  'Fresh results use warmed rounds and a pinned llama.cpp b10809 CUDA build with F32 KV and flash attention off.',
                  'This report covers the 32-output generation workload. Fixed-forward scorecard entries use a separate workload.'])
    if result['comparison'] == 'fresh comparable generation':
        lines.extend(['', f"125% on both contexts for one mode: {'met' if result['target_met'] else 'unmet'}.",
                      'CPU and thermal equivalence remain subject to review of retained telemetry.'])
    if result['reasons']:
        lines.extend(['', *[f'- {reason}' for reason in result['reasons']]])
    return '\n'.join(lines) + '\n'


def save_report(folder, result):
    write_json(folder / 'results.json', result)
    with (folder / 'RESULTS.md').open('x', encoding='utf-8') as output:
        output.write(render(result))


def run(args):
    require(os.name == 'nt', 'Normal benchmark capture requires Windows QPC and PDH')
    require(positive(args.timeout), 'The process timeout must be positive')
    base = args.output.resolve()
    base.mkdir(parents=True, exist_ok=True)
    folder = base / datetime.now(timezone.utc).strftime('decode-%Y%m%dT%H%M%S-%fZ')
    folder.mkdir()
    print(folder, flush=True)
    errors = []
    try:
        manifest, env = prepare(args, folder)
        write_json(folder / 'manifest.json', manifest)
        gate = load_module('decode_desktop_gate', BENCH / 'gemma4-qkv-20261029/environment.py')
        monitor = load_module('decode_gpu_monitor', MONITOR / 'monitor_capture.py') if manifest['paired'] else None
        for context, block, engine in attempt_order(manifest['paired']):
            name = f'{context}-{block + 1}-{engine}'
            print(name, flush=True)
            collect_attempt(folder / name, context, manifest['commands'][name], env[engine], gate, monitor,
                            args.timeout)
        for name, sha256 in manifest['input_sha256'].items():
            require(digest(Path(name)) == sha256, f'Input changed during benchmark: {name}')
        for name, identity in manifest['models'].items():
            stat = Path(name).stat()
            require(stat.st_size == identity['size'] and stat.st_mtime_ns == identity['mtime_ns'],
                    f'Model changed during benchmark: {name}')
    except (*ERRORS, KeyboardInterrupt) as error:
        errors.append(str(error) or type(error).__name__)
    finally:
        write_json(folder / 'seal.json', dict(finished_utc=utc(), errors=errors, sha256=inventory(folder)))
    if (folder / 'manifest.json').exists():
        result = saved(folder)
    else:
        result = dict(kind='fresh normal-speed generation', accepted_benchmark=False,
                      comparison='unavailable', reasons=errors, contexts={}, target_met=False)
    save_report(folder, result)
    if errors:
        raise RuntimeError('; '.join(errors))
    if args.native_only:
        return 0 if all(set(result['contexts'].get(context, {}).get('fyodor', {})) == set(MODES)
                        for context in CONTEXTS) else 1
    return 0 if result['comparison'] == 'fresh comparable generation' else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='action', required=True)
    launch = modes.add_parser('run', help='Run normal decode and save a new evidence folder')
    launch.add_argument('--fyodor', required=True, type=Path)
    launch.add_argument('--fyodor-build', required=True, type=Path)
    launch.add_argument('--settings', required=True, type=Path)
    launch.add_argument('--native-only', action='store_true')
    launch.add_argument('--output', type=Path, default=ROOT / 'saved-results')
    launch.add_argument('--timeout', type=float, default=1800, help='Per process timeout in seconds')
    report = modes.add_parser('report', help='Recompute a report from a sealed run or archived results.json')
    report.add_argument('evidence', type=Path)
    report.add_argument('--output', type=Path, help='Optional new report directory')
    args = parser.parse_args()
    try:
        if args.action == 'run':
            return run(args)
        result = saved(args.evidence) if args.evidence.is_dir() else historical(args.evidence)
        if args.output:
            args.output.mkdir(parents=True)
            save_report(args.output, result)
        else:
            print(render(result), end='')
    except ERRORS as error:
        print(f'Decode benchmark rejected: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
