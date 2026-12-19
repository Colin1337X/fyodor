"""Measure paired Q4 kernels with prepacked activations and rotating weight banks."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import random
import statistics
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
KERNELS = ('nya_q4_pair_rows', 'nya_q4_pair_header')
SHAPES = ((3840, 512), (3840, 4096), (3840, 15360), (15360, 3840))
BANKS = 4
NODES = BANKS * 4
WARMUP_REPLAYS = 40
SAMPLE_REPLAYS = 10
SAMPLES = 10


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def oracle_provenance():
    path = HERE / 'shared-device-oracle.json'
    report = json.loads(path.read_text())
    assert report['passed'] is True
    assert report['bitwise_equivalence_required'] is True
    assert len(report['cases']) == 224 and len(report['rejection_cases']) == 12
    assert all(case['byte_exact'] is True and case['guards_clear'] is True
               for case in report['cases'])
    for name, expected in report['input_sha256'].items():
        assert digest(ROOT / name) == expected, name
    return {
        'report_sha256': digest(path),
        'source_sha256': report['source_sha256'],
        'nvrtc_options': report['options'],
    }


def write_results(path, result):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(path)


def timing(result, save):
    # Import after evidence, process and idle checks. common creates a context.
    import common as gpu
    from ctypes import byref, c_float, cast

    P, I, U, Q = gpu.P, gpu.I, gpu.U, gpu.Q

    def bind(name, args):
        return gpu.bind(gpu.cu, name, args)

    stream_create = bind('cuStreamCreate', [P, U])
    stream_destroy = bind('cuStreamDestroy_v2', [P])
    begin = bind('cuStreamBeginCapture_v2', [P, I])
    end = bind('cuStreamEndCapture', [P, P])
    instantiate = bind('cuGraphInstantiateWithFlags', [P, P, Q])
    launch_graph = bind('cuGraphLaunch', [P, P])
    graph_destroy = bind('cuGraphDestroy', [P])
    exec_destroy = bind('cuGraphExecDestroy', [P])
    event_create = bind('cuEventCreate', [P, U])
    event_destroy = bind('cuEventDestroy_v2', [P])
    event_record = bind('cuEventRecord', [P, P])
    event_sync = bind('cuEventSynchronize', [P])
    elapsed = bind('cuEventElapsedTime', [P, P, P])

    check = gpu.check
    with ExitStack() as session:
        session.callback(check_release, gpu)
        session.callback(lambda: check(gpu.unload(gpu.module)))
        assert hashlib.sha256(gpu.source).hexdigest() == result['oracle']['source_sha256']
        assert [option.decode() for option in gpu.opts] == result['oracle']['nvrtc_options']
        result['compute_capability'] = [gpu.major, gpu.minor]
        stream, start, stop = P(), P(), P()
        check(stream_create(byref(stream), 1))
        session.callback(lambda: check(stream_destroy(stream)))
        for event in (start, stop):
            check(event_create(byref(event), 0))
            session.callback(lambda handle=event: check(event_destroy(handle)))

        for columns, rows in result['shapes']:
            stride = columns // 256 * 144
            size = rows * stride
            rng = random.Random(9600 + columns * 17 + rows)
            with ExitStack() as shape:
                shape.callback(free_buffers, gpu)
                weights = []
                for _ in range(BANKS):
                    fixture = bytearray(rng.randbytes(size))
                    for offset in range(0, size, 144):
                        struct.pack_into('<ee', fixture, offset, .03125, .00390625)
                    weights.append(gpu.buffer(fixture))

                packed = gpu.array.array('f', (rng.uniform(-1, 1)
                                                for _ in range(columns * 4))).tobytes()
                inputs = gpu.buffer(packed)
                output_size = rows * 4 * 4
                outputs = [gpu.buffer(bytes(output_size)) for _ in range(BANKS)]
                check(gpu.sync())

                graphs = {}
                for kernel in KERNELS:
                    graph, executable = P(), P()
                    check(begin(stream, 0))
                    for node in range(NODES):
                        bank = node % BANKS
                        args = [Q(weights[bank]), Q(inputs), Q(outputs[bank]), Q(columns),
                                Q(stride), U(rows), U(4)]
                        params = (P * len(args))(*(cast(byref(arg), P) for arg in args))
                        check(gpu.launch(gpu.funcs[kernel], (rows + 15) // 16, 1, 1,
                                         256, 1, 1, 0, stream, params, None))
                    check(end(stream, byref(graph)))
                    shape.callback(lambda handle=graph: check(graph_destroy(handle)))
                    check(instantiate(byref(executable), graph, 0))
                    shape.callback(lambda handle=executable: check(exec_destroy(handle)))
                    graphs[kernel] = executable

                reverse = (SHAPES.index((columns, rows)) + result['mirror']) % 2
                order = KERNELS[::-1] if reverse else KERNELS
                series = (order, order[::-1], order[::-1], order)
                case = dict(columns=columns, rows=rows, weight_bank_bytes=size, rounds=[])
                result['cases'].append(case)
                expected = None
                for pair in series:
                    for kernel in pair:
                        graph = graphs[kernel]
                        for _ in range(WARMUP_REPLAYS):
                            check(launch_graph(graph, stream))
                        check(gpu.sync())
                        entries = []
                        for _ in range(SAMPLES):
                            check(event_record(start, stream))
                            for _ in range(SAMPLE_REPLAYS):
                                check(launch_graph(graph, stream))
                            check(event_record(stop, stream))
                            check(event_sync(stop))
                            ms = c_float()
                            check(elapsed(byref(ms), start, stop))
                            assert gpu.math.isfinite(ms.value) and ms.value > 0
                            entries.append(ms.value)
                        case['rounds'].append(dict(kernel=kernel, raw_ms=entries))
                        save()
                        actual = [gpu.read(address, output_size) for address in outputs]
                        if expected is None:
                            expected = actual
                        assert actual == expected, (columns, rows, kernel)
                case['timed_outputs_bitwise_equal'] = True
                case['median_us_per_kernel'] = {
                    kernel: 1000 * statistics.median(
                        value for record in case['rounds'] if record['kernel'] == kernel
                        for value in record['raw_ms']
                    ) / (NODES * SAMPLE_REPLAYS)
                    for kernel in KERNELS
                }
                save()


def check_release(gpu):
    gpu.check(gpu.release(gpu.device))


def free_buffers(gpu):
    for address in gpu.owned:
        gpu.check(gpu.free(address))
    gpu.owned.clear()


def main():
    if not __debug__:
        raise SystemExit('Assertions are required')
    usage = 'Usage: benchmark.py NEW_OUTPUT_DIRECTORY [--mirror] [--preflight]'
    if sys.argv[1:] in (['--help'], ['-h']):
        print(usage)
        return
    if (len(sys.argv) < 2 or sys.argv[1].startswith('-') or
        sorted(sys.argv[2:]) not in ([], ['--mirror'], ['--preflight'], ['--mirror', '--preflight'])):
        raise SystemExit(usage)
    mirror = '--mirror' in sys.argv[2:]
    preflight = '--preflight' in sys.argv[2:]
    oracle = oracle_provenance()
    output = Path(sys.argv[1]).resolve()
    output.mkdir()
    sys.path.insert(0, str(HERE.parent / 'gemma4-qkv-20261029'))
    import environment

    result = dict(oracle=oracle, harness_sha256=digest(Path(__file__)),
                  environment_harness_sha256=digest(Path(environment.__file__)),
                  accepted_benchmark=False, monitor_passed=False,
                  mirror=mirror, preflight_only=preflight,
                  shapes=SHAPES[::-1] if mirror else SHAPES,
                  weight_banks=BANKS, nodes_per_graph=NODES, sample_replays=SAMPLE_REPLAYS,
                  warmup_replays_per_round=WARMUP_REPLAYS, samples_per_round=SAMPLES,
                  cases=[])

    def save():
        write_results(output / 'results.json', result)

    try:
        environment.configure(output)
        if preflight:
            result['idle_samples'] = environment.idle()
        else:
            environment.capture('paired Q4 kernel events')(timing)(result, save)
            result['monitor_passed'] = True
    except (Exception, SystemExit) as error:
        result['failure'] = str(error) or type(error).__name__
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
