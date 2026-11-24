import unittest

from analysis.kimi_merge_probe import paired, summarize, verdict
from bench.kimi_overhead_probe import (FINAL_CASES, FINE10_HOST_CASES, HOST_BASELINE_CASES,
                                       LONG_MERGE_CASES, MERGE_CASES,
                                       NATIVE_CASES, NATIVE_CPUS, NATIVE_HOST_CASES,
                                       NATIVE_TEAM_CASES, RETRIEVAL_CASES, ROUNDING_CASES, team_cpus)
from dataclasses import asdict


def rows(ms):
    out = [dict(event='started', repeats=2, cases=[asdict(case) for case in MERGE_CASES])]
    for case in MERGE_CASES:
        for repeat in (-1, 0, 1):
            row = dict(event='measurement', repeat=repeat, case=case.name, total_ms=ms[case.name] + repeat)
            if case.schedule != 'fixed':
                row['balance'] = [dict(balance_share=.09, cpu_partition_ms=9., gpu_partition_ms=9.5,
                                       balance_gap_ms=-.5)]
            out.append(row)
        if case.matches:
            out.append(dict(event='paired_comparison', candidate=case.name, bit_equal=True))
        out.append(dict(event='numerical_comparison', candidate=case.name, bit_equal=False,
                        relative_l2=.01, argmax_matches=16))
    return out + [dict(event='complete')]


class MergeProbeTests(unittest.TestCase):
    def test_verdict_applies_project_gates(self):
        self.assertEqual(verdict([-4, -5, -3.5]), 'faster')
        self.assertEqual(verdict([-1, -2, -.5]), 'small_gain')
        self.assertEqual(verdict([-1, .2, .4]), 'tie')
        self.assertEqual(verdict([2, 3, -1]), 'slower')
        self.assertEqual(verdict([-2, -3, 1]), 'unclassified')

    def test_paired_gates_are_exact_at_their_boundaries(self):
        def judged(*candidate):
            reference = {r: 100. for r in range(len(candidate))}
            return paired({'a': dict(enumerate(candidate)), 'b': reference}, 'a', 'b')['verdict']
        self.assertEqual(judged(97., 97., 97.), 'small_gain')
        self.assertEqual(judged(101., 101., 101.), 'tie')
        self.assertEqual(judged(98., 99., 101.), 'tie')

    def test_summarizes_async_against_its_blocking_path(self):
        times = {case.name: 1000. for case in MERGE_CASES}
        times['paced-c2048'] = 990.
        times['paced-c2048-async'] = 950.
        result = summarize(rows(times))
        case = result['cases']['paced-c2048-async']
        self.assertEqual(case['versus_gpu_only']['verdict'], 'faster')
        self.assertEqual(case['versus_blocking']['faster_rounds'], 2)
        self.assertAlmostEqual(case['versus_blocking']['median_change_pct'], -4.04, places=2)
        self.assertEqual(case['balance']['balance_gap_ms'], -.5)
        self.assertEqual(result['paired_bit_checks'], {'fixed-1/128-async': True, 'fixed-3/32-async': True})
        self.assertNotIn('versus_blocking', result['cases']['paced-c2048'])

    def test_long_case_set_keeps_every_blocking_pair(self):
        names = {case.name for case in LONG_MERGE_CASES}
        self.assertEqual(len(names), 7)
        self.assertIn('gpu-only', names)
        for case in LONG_MERGE_CASES:
            if case.async_merge:
                self.assertIn(case.name.removesuffix('-async'), names)
            if case.matches:
                self.assertIn(case.matches, names)

    def test_native_paths_are_paired_with_the_torch_kernel(self):
        times = {case.name: 1000. for case in NATIVE_CASES}
        times['native-two-ended-c2048-async'] = 900.
        data = [dict(event='started', repeats=2, cases=[asdict(case) for case in NATIVE_CASES])]
        for case in NATIVE_CASES:
            data += [dict(event='measurement', repeat=repeat, case=case.name, total_ms=times[case.name])
                     for repeat in (0, 1)]
        result = summarize(data)['cases']
        native = result['native-two-ended-c2048-async']
        self.assertAlmostEqual(native['versus_torch_kernel']['median_change_pct'], -10)
        self.assertEqual(native['versus_gpu_only']['verdict'], 'faster')
        self.assertNotIn('versus_blocking', native)
        self.assertNotIn('versus_torch_kernel', result['two-ended-c2048-async'])

    def test_native_teams_are_paired_with_six_threads(self):
        times = {case.name: 1000. for case in NATIVE_TEAM_CASES}
        times['native-t11-c64-async'] = 950.
        data = [dict(event='started', repeats=2, cases=[asdict(case) for case in NATIVE_TEAM_CASES])]
        for case in NATIVE_TEAM_CASES:
            data += [dict(event='measurement', repeat=repeat, case=case.name, total_ms=times[case.name])
                     for repeat in (0, 1)]
        result = summarize(data)['cases']
        self.assertAlmostEqual(result['native-t11-c64-async']['versus_six_threads']['median_change_pct'], -5)
        self.assertNotIn('versus_six_threads', result['native-t6-c128-async'])
        self.assertNotIn('versus_blocking', result['native-t11-c64-async'])
        self.assertNotIn('versus_torch_kernel', result['native-t11-c64-async'])

    def test_native_teams_never_use_the_host_cpu(self):
        for case in NATIVE_TEAM_CASES[1:]:
            team = NATIVE_CPUS[:case.cpu_threads]
            self.assertEqual(len(set(team)), case.cpu_threads)
            self.assertNotIn(0, team)

    def test_host_cases_keep_host_and_team_on_separate_cpus(self):
        for case in NATIVE_HOST_CASES:
            self.assertIsNotNone(case.host_cpus)
            if case.cpu_threads:
                team = team_cpus(case)
                self.assertEqual(len(set(team)), case.cpu_threads)
                self.assertFalse(set(team) & set(range(case.host_cpus)))

    def test_host_cases_are_paired_with_six_threads(self):
        times = {case.name: 1000. for case in NATIVE_HOST_CASES}
        times['native-t10-c64-h2-async'] = 900.
        data = [dict(event='started', repeats=2, cases=[asdict(case) for case in NATIVE_HOST_CASES])]
        for case in NATIVE_HOST_CASES:
            data += [dict(event='measurement', repeat=repeat, case=case.name, total_ms=times[case.name])
                     for repeat in (0, 1)]
        result = summarize(data)['cases']
        self.assertAlmostEqual(result['native-t10-c64-h2-async']['versus_six_threads']['median_change_pct'], -10)
        self.assertNotIn('versus_six_threads', result['native-t6-c64-h6-async'])
        self.assertNotIn('versus_six_threads', result['gpu-only-h2'])

    def test_rounding_controls_only_change_the_gpu_tiling(self):
        control, *tiled, split = ROUNDING_CASES
        self.assertIsNone(control.gpu_tile)
        self.assertEqual([case.gpu_tile for case in tiled], [16384, 65536])
        self.assertTrue(all(case.backend == 'absorbed' for case in tiled))
        self.assertEqual((split.cpu_kernel, split.cpu_threads, split.cpu_chunk), ('native', 6, 64))

    def test_retrieval_cases_compare_the_same_selected_budget(self):
        selected = [case for case in RETRIEVAL_CASES if case.backend == 'selected']
        split = [case for case in RETRIEVAL_CASES if case.backend == 'split' and case.fraction < 1]
        self.assertEqual([case.gpu_tile for case in selected], [None, 16384, 4096])
        self.assertEqual(len(split), 2)
        for case in selected + split:
            self.assertEqual(case.fraction, .1)
        for case in split:
            self.assertEqual((case.cpu_kernel, case.cpu_threads, case.cpu_chunk), ('native', 6, 64))
            self.assertTrue(case.async_merge)
            self.assertLessEqual(case.gpu_tile, 16384)

    def test_retrieval_split_is_paired_with_each_gpu_tile(self):
        times = {case.name: 1000. for case in RETRIEVAL_CASES}
        times['fine10-gpu-tile4k'] = 800.
        times['fine10-native-t4k-c1024'] = 780.
        data = [dict(event='started', repeats=2, cases=[asdict(case) for case in RETRIEVAL_CASES])]
        for case in RETRIEVAL_CASES:
            extra = dict(selected_tokens=100, kv_h2d_bytes=1000) if case.fraction < 1 else {}
            data += [dict(event='measurement', repeat=repeat, case=case.name, total_ms=times[case.name], **extra)
                     for repeat in (0, 1)]
        data.append(dict(event='retrieval_comparison', candidate='fine10-native-t4k-c1024',
                         bit_equal=False, relative_l2=.01, argmax_matches=16))
        result = summarize(data)
        split = result['cases']['fine10-native-t4k-c1024']
        self.assertAlmostEqual(split['versus_retrieval_gpu']['fine10-gpu-tile4k']['median_change_pct'], -2.5)
        self.assertAlmostEqual(split['versus_retrieval_gpu']['fine10-gpu']['median_change_pct'], -22)
        self.assertEqual(split['retrieval'], dict(selected_tokens=100, kv_h2d_bytes=1000))
        self.assertEqual(result['retrieval_numerics']['fine10-native-t4k-c1024']['argmax_matches'], 16)
        self.assertNotIn('versus_retrieval_gpu', result['cases']['fine10-gpu'])
        self.assertNotIn('versus_retrieval_gpu', result['cases']['native-full-c2048'])

    def test_host_baseline_gives_gpu_paths_every_host_size(self):
        names = [case.name for case in HOST_BASELINE_CASES]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(names), 15)
        self.assertTrue(all(case.host_cpus for case in HOST_BASELINE_CASES))
        for backend in ('absorbed', 'selected'):
            grid = {(case.host_cpus, case.gpu_tile) for case in HOST_BASELINE_CASES if case.backend == backend}
            self.assertEqual(grid, {(host, tile) for host in (6, 12, 24) for tile in (None, 16384)})
        for case in HOST_BASELINE_CASES:
            if case.cpu_threads:
                self.assertEqual(case.host_cpus, 6)
                self.assertFalse(set(team_cpus(case)) & set(range(case.host_cpus)))

    def test_fine10_host_cases_search_below_six_cpus(self):
        names = [case.name for case in FINE10_HOST_CASES]
        self.assertEqual(len(names), len(set(names)))
        grid = {(case.host_cpus, case.gpu_tile) for case in FINE10_HOST_CASES if case.backend == 'selected'}
        self.assertEqual(grid, {(host, tile) for host in (1, 2, 3, 4, 6) for tile in (None, 16384)})
        splits = [case for case in FINE10_HOST_CASES if case.backend == 'split']
        self.assertEqual(len(splits), 2)
        self.assertTrue(all(case.host_cpus == 6 and case.fraction == .1 for case in splits))

    def test_final_matrix_holds_every_candidate(self):
        names = [case.name for case in FINAL_CASES]
        self.assertEqual(len(names), 24)
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(all(case.host_cpus for case in FINAL_CASES))
        fine = {(case.host_cpus, case.gpu_tile) for case in FINAL_CASES if case.backend == 'selected'}
        self.assertEqual(fine, {(host, tile) for host in (1, 2, 4, 6) for tile in (None, 16384)})
        for case in FINAL_CASES:
            if case.cpu_threads:
                team = team_cpus(case)
                self.assertEqual(team, (6, 7, 8, 9, 10, 11))
                self.assertFalse(set(team) & set(range(case.host_cpus)))
        retrieved = [case for case in FINAL_CASES if case.backend == 'split' and case.fraction < 1]
        self.assertEqual(sorted(case.host_cpus for case in retrieved), [1, 1, 2, 2, 4, 4, 6, 6])

    def test_host_baseline_compares_with_the_fastest_gpu_path(self):
        times = {case.name: 1000. for case in HOST_BASELINE_CASES}
        times['gpu-only-h12'] = 900.
        times['fine10-gpu-tile16k-h24'] = 800.
        times['native-full-c2048'] = 810.
        data = [dict(event='started', case_set='host_baseline', repeats=2,
                     cases=[asdict(case) for case in HOST_BASELINE_CASES])]
        for case in HOST_BASELINE_CASES:
            data += [dict(event='measurement', repeat=repeat, case=case.name, total_ms=times[case.name])
                     for repeat in (0, 1)]
        versus = summarize(data)['cases']['native-full-c2048']['versus_fastest_gpu']
        self.assertEqual(versus['full']['reference'], 'gpu-only-h12')
        self.assertAlmostEqual(versus['full']['median_change_pct'], -10)
        self.assertEqual(versus['fine10']['reference'], 'fine10-gpu-tile16k-h24')
        self.assertAlmostEqual(versus['fine10']['median_change_pct'], 1.25)

    def test_rejects_missing_rounds(self):
        data = [row for row in rows({case.name: 1000. for case in MERGE_CASES})
                if not (row.get('case') == 'fixed-3/32' and row.get('repeat') == 1)]
        with self.assertRaises(ValueError):
            summarize(data)


if __name__ == '__main__':
    unittest.main()
