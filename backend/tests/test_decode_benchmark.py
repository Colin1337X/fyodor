"""CPU-only regressions for normal-speed decode evidence handling."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import decode_benchmark as bench


def archived_result():
    runs = []
    for context, count in bench.CONTEXTS.items():
        cases = [dict(round=round_, mode=mode, prompt=count, generated=32, parity=True)
                 for round_, mode in bench.case_order()]
        measurements = [dict(round=row['round'], mode=row['mode'], prompt_tokens=count,
                             generated_tokens=32, decode_ms=1000) for row in cases]
        runs.append(dict(context=context, status='completed', exit_code=0, cases=cases,
                         decode_measurements=measurements,
                         summaries=[dict(mean_tokens_per_second=999999)]))
    return dict(instrumented=False, accepted_benchmark=False, status='completed',
                binary='normal.exe', binary_sha256='a' * 64, environment={}, runs=runs)


class BenchmarkEvidenceTests(unittest.TestCase):
    def test_historical_summary_derives_rates_and_has_no_denominator(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'archive.json'
            source = archived_result()
            source['llama_tokens_per_second'] = 1
            bench.write_json(path, source)
            result = bench.historical(path)
            self.assertEqual(result['comparison'], 'unavailable')
            self.assertIs(result['accepted_benchmark'], False)
            mode = result['contexts']['short']['fyodor']['ordinary']
            self.assertEqual(mode['tokens_per_second'], 32)
            self.assertNotIn('percent_of_llama', mode)

    def test_archive_rejects_wrong_inventory_workload_parity_or_duration(self):
        mutations = [lambda row: row['cases'].reverse(),
                     lambda row: row['cases'][0].update(parity=1),
                     lambda row: row['decode_measurements'][0].update(prompt_tokens=8205),
                     lambda row: row['decode_measurements'][0].update(generated_tokens=31),
                     lambda row: row['decode_measurements'][0].update(decode_ms=True),
                     lambda row: row['decode_measurements'][0].update(decode_ms=float('nan'))]
        for mutation in mutations:
            with self.subTest(mutation=mutation), TemporaryDirectory() as temp:
                source = archived_result()
                mutation(source['runs'][0])
                path = Path(temp) / 'archive.json'
                path.write_text(json.dumps(source))
                with self.assertRaises(ValueError):
                    bench.historical(path)

    def test_manifest_does_not_accept_injected_profile_setting(self):
        settings = bench.normalize_settings({'NYA_CUDA_PROFILE': '1', 'NYA_CUDA_DEBUG': '1',
                                             'NYA_CUDA_CACHED_QUERY': '0'})
        self.assertEqual(settings, bench.normalize_settings(settings))
        self.assertEqual(settings['NYA_CUDA_PROFILE'], '0')
        self.assertEqual(settings['NYA_KV_TYPE'], 'f32')
        self.assertEqual(settings['NYA_CUDA_CACHED_QUERY'], '0')
        self.assertNotIn('NYA_CUDA_DEBUG', settings)
        with self.assertRaises(ValueError):
            bench.normalize_settings({'CUDA_LAUNCH_BLOCKING': '1'})

    def test_schedule_has_two_orders_per_context(self):
        self.assertEqual(bench.attempt_order(True), [
            ('short', 0, 'fyodor'), ('short', 0, 'llama'), ('short', 1, 'llama'), ('short', 1, 'fyodor'),
            ('long', 0, 'fyodor'), ('long', 0, 'llama'), ('long', 1, 'llama'), ('long', 1, 'fyodor')])

    def test_sealed_evidence_rejects_changed_artifact(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            manifest = folder / 'manifest.json'
            bench.write_json(manifest, {'schema': 1})
            bench.write_json(folder / 'seal.json', {'sha256': bench.inventory(folder)})
            manifest.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'evidence changed'):
                bench.saved(folder)

    def test_complete_reference_times_without_monitor_are_diagnostic(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            ids = [0] * bench.CONTEXTS['short']
            bench.write_json(folder / 'process.json', dict(process_id=123, observer_clock='qpc',
                spawn_before_seconds=1, spawn_after_seconds=1.25, exit_observed_seconds=7, exit_code=0,
                monitoring=False, idle_gate_passed=True, competing_processes=[]))
            lines = ['PROMPT_IDS ' + ' '.join(str(token) for token in ids)]
            for round_ in range(3):
                lines.append(json.dumps(dict(round=round_, prompt=len(ids), generated=32, eos=False,
                    start=round_ + 2, end=round_ + 2.5, decode_ms=500, ids=[1] * 32, text_hex='61')))
            (folder / 'stdout.log').write_text('\n'.join(lines))
            (folder / 'stderr.log').touch()
            row = bench.inspect_attempt(folder, 'short', 'llama', ids, bench.validators())
            self.assertIn('missing successful cooperative termination', row['reasons'])
            self.assertFalse(any(obs['coverage']['sampled_coverage_clear'] for obs in row['rows']))


if __name__ == '__main__':
    unittest.main()
