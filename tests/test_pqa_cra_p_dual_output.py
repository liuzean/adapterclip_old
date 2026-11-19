"""CPU synthetic Q routing, metric-donor and resumable scheduler checks."""
from contextlib import nullcontext
import copy
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'models_test'))
import pqa_cra_p_dual_output as entry
import pqa_cra_p_dual_utils as helpers
from fusion_ablation_utils import read_csv, read_json, write_json
from pqa_training_routes_test import AliasMetricsBuffer
from rma_utils import MetricsBuffer


def tables():
    """Distinct donors make accidental score/map swaps observable."""
    current, previous, old_o, old_dual, baseline = [], [], [], [], []
    values = dict(K_dual=(80., 60.), O_full=(90., 50.), O_fresh_dual=(90., 60.),
                  route_full=(70., 85.), route_dual=(70., 60.), Q=(90., 85.))
    for category in ('sample', 'Mean'):
        for condition in helpers.CONDITIONS:
            image, pixel = values[condition]
            row = dict(Category=category, Condition=condition,
                       **{field: image if field in helpers.FIELDS[:3] else pixel for field in helpers.FIELDS})
            current.append(row)
            if condition != 'Q':
                previous.append(dict(row))
            if condition in ('K_dual', 'O_full', 'O_fresh_dual'):
                old_dual.append(dict(row))
        for condition, donor in (('K_dual', 'K_dual'), ('K_original_local', 'K_dual'),
                                 ('O_dual', 'O_full'), ('O_full', 'O_full')):
            old_o.append(dict(next(row for row in current if row['Category'] == category and row['Condition'] == donor),
                              Condition=condition))
        baseline.append(dict(Category=category, Condition='baseline', **{field: 40. for field in helpers.FIELDS}))
    return current, previous, old_o, old_dual, baseline


class QTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / 'results/pqa_cra_p_dual_development/unit_temp'
        base.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_scheduler_import_and_help_never_import_torch(self):
        script = ("import sys; sys.path.insert(0, 'models_test'); import pqa_cra_p_dual_output as q; "
                  "assert 'torch' not in sys.modules; assert tuple(q.CONDITIONS)[-1]=='Q'; "
                  "q.parse_args(['--help'])")
        result = subprocess.run([sys.executable, '-B', '-c', script], cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--resume_from', result.stdout)

    def test_Q_reuses_actual_complete_donors_without_map_max_scoring(self):
        import torch
        h, o, p = (torch.full((2, 3, 3), value) for value in (9., -5., 123.))
        k_score, o_score, p_score = (torch.tensor(value) for value in ([.1, .2], [.8, .9], [.3, .4]))
        maps, scores = entry.route(dict(K_dual=h, O_full=o), dict(K_dual=k_score, O_full=o_score), p, p_score)
        self.assertIs(maps['Q'], p)
        self.assertIs(scores['Q'], o_score)
        self.assertIs(maps['O_fresh_dual'], h)
        self.assertFalse(torch.equal(scores['Q'], p.flatten(1).max(1).values))
        buffer = AliasMetricsBuffer('sample', helpers.CONDITIONS, helpers.ALIASES)
        buffer.append(torch.zeros(3, 3), 0, maps, scores, 0)
        self.assertEqual(set(buffer.maps), {'K_dual', 'O_full', 'route_full'})
        pixels = [dict(Category='sample', Condition=name, **{field: index for field in helpers.FIELDS[3:]})
                  for index, name in enumerate(('K_dual', 'O_full', 'route_full'))]
        images = [dict(Category='sample', Condition=name, **{field: index + 10 for field in helpers.FIELDS[:3]})
                  for index, name in enumerate(('K_dual', 'O_full', 'route_full'))]
        with patch.object(MetricsBuffer, 'finish', return_value=(pixels, images)):
            local, global_ = buffer.finish('cpu')
        self.assertEqual(next(row for row in local if row['Condition'] == 'Q')['P-AP'], 2)
        self.assertEqual(next(row for row in global_ if row['Condition'] == 'Q')['I-AP'], 11)
        altered = dict(maps, Q=p + 1)
        with self.assertRaisesRegex(ValueError, 'donors'):
            buffer.append(torch.zeros(3, 3), 0, altered, scores, 0)

    def test_router_checks_P_native_scores_query_order_and_final_map_hash(self):
        import torch
        p_map, p_score = torch.ones(1, 2, 2), torch.tensor([.3])
        calls = []
        engine = SimpleNamespace(predict=lambda *args: (calls.append('P') or (p_map, p_score)))
        donor = SimpleNamespace(predict=lambda *args: (calls.append('O') or
            (dict(K_dual=torch.zeros(1, 2, 2), O_full=torch.full((1, 2, 2), 2.)),
             dict(K_dual=torch.tensor([.1]), O_full=torch.tensor([.9])))))
        history = [dict(Category='sample', **{'Image Path': 'a.png'}, Label='0', route_full=.3, route_dual=.3)]
        expected = [dict(Category='sample', **{'Image Path': 'a.png', 'Sample Type': 'Normal'})]
        router = entry.PredictionRouter(engine, donor, history, expected)
        shared = object()
        maps, scores = router(shared, [shared], shared, [shared], ['a.png'])
        self.assertEqual(calls, ['O', 'P'])
        self.assertEqual(router.count, 1)
        self.assertEqual(router.routing_checks[0]['PFinalMapSHA256'], router.routing_checks[0]['QFinalMapSHA256'])
        self.assertTrue(all(row['Passed'] for row in router.p_checks))
        wrong = copy.deepcopy(history)
        wrong[0]['route_full'] = .7
        with self.assertRaisesRegex(ValueError, 'native image score'):
            entry.PredictionRouter(engine, donor, wrong, expected)(shared, [], shared, [], ['a.png'])
        with self.assertRaisesRegex(ValueError, 'identity'):
            entry.PredictionRouter(engine, donor, history, expected)(shared, [], shared, [], ['b.png'])

    def test_offline_six_metrics_preserve_both_protocols_and_all_comparators(self):
        current, previous, old_o, old_dual, baseline = tables()
        for protocol in ('historical', 'common'):
            checks, offline, deltas = helpers.compare_metrics(current, previous, old_o, old_dual,
                ['sample'], protocol, original_A=baseline)
            self.assertTrue(all(row['Passed'] for row in checks))
            self.assertEqual(len(checks), 2 * 9 * 6)
            self.assertTrue(all(row['I-AP'] == 90 and row['P-AP'] == 85 for row in offline))
            names = {row['Comparator'] for row in deltas}
            self.assertEqual(names, set(helpers.OUTPUT_DEFINITION['comparisons']) |
                             ({'original_A'} if protocol == 'historical' else set()))
            self.assertTrue(all(row['ImageNet'] == 0 for row in deltas if row['Comparator'] == 'O_fresh_dual'))
        bad = copy.deepcopy(current)
        next(row for row in bad if row['Condition'] == 'Q')['P-AP'] += .01
        with self.assertRaisesRegex(ValueError, 'Same-inference'):
            helpers.compare_metrics(bad, previous, old_o, old_dual, ['sample'], 'common')
        bad_p = copy.deepcopy(previous)
        next(row for row in bad_p if row['Condition'] == 'route_full')['P-AP'] += .1
        checks, _, _ = helpers.compare_metrics(current, bad_p, old_o, old_dual, ['sample'], 'common')
        self.assertFalse(all(row['Passed'] for row in checks))
        self.assertTrue(helpers.valid_metric(100.00000000000001))

    def test_completion_requires_all_flags_and_unchanged_artifacts(self):
        state = {name: True for name in helpers.FLAGS}
        state.update(processed_queries=1, artifact_sha256={})
        for name in helpers.ROUND_FILES:
            (self.root / name).write_text('saved artifact', encoding='utf-8')
            state['artifact_sha256'][name] = helpers.digest(self.root / name)
        write_json(self.root / 'run_status.json', state)
        helpers.verified_complete(self.root, 1)
        (self.root / 'offline_metrics.csv').write_text('altered', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Changed'):
            helpers.verified_complete(self.root, 1)
        state['same_P_map_passed'] = False
        write_json(self.root / 'run_status.json', state)
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            helpers.verified_complete(self.root, 1)

    def test_failure_stops_workers_and_resume_preserves_failed_directory(self):
        result_root = self.root / 'results'
        plan = dict(jobs={'Visa/1': {'queries': 1}, 'Visa/2': {'queries': 1}, 'BTAD/1': {'queries': 1}})
        calls, cleanups = [], []
        failed = False

        def child(command):
            nonlocal failed
            key = (command[command.index('--_dataset') + 1], command[command.index('--_shot') + 1])
            calls.append(key)
            output = Path(command[command.index('--_output') + 1])
            output.mkdir()
            if key == ('Visa', '2') and not failed:
                failed = True
                write_json(output / 'run_status.json', {'complete': False})
                raise RuntimeError('synthetic interruption')
            write_json(output / 'run_status.json', {'complete': True})

        def summary(session, state):
            for name in helpers.SUMMARY_FILES:
                (session / name).write_text('summary', encoding='utf-8')

        replacements = dict(RESULT_ROOT=result_root, preflight=lambda *args: plan,
            verify_files=lambda *args: None, session_lock=lambda *args: nullcontext(),
            run_child=child, cleanup=lambda: cleanups.append(True), verified_complete=lambda *args: None,
            summarize=summary, checked_session=lambda *args: None)
        with patch.multiple(entry, **replacements):
            with self.assertRaisesRegex(RuntimeError, 'synthetic interruption'):
                entry.main([])
            session = result_root / 'Q_seed10'
            self.assertEqual(read_json(session / 'run_status.json')['completed_jobs'], ['Visa/1'])
            entry.main(['--status', str(session)])
            self.assertEqual(len(calls), 2)
            entry.main(['--resume_from', str(session)])
            self.assertTrue(read_json(session / 'run_status.json')['complete'])
            self.assertTrue((session / 'Visa/2shot_seed10').is_dir())
            self.assertTrue((session / 'Visa/2shot_seed10_run02').is_dir())
        self.assertEqual(calls, [('Visa', '1'), ('Visa', '2'), ('Visa', '2'), ('BTAD', '1')])
        self.assertEqual(len(cleanups), 4)
        self.assertEqual(helpers.schedule(), tuple(f'{dataset}/{shot}' for dataset in helpers.DATASETS for shot in (1, 2, 4)))

    def test_resume_rejects_protocol_overrides(self):
        with self.assertRaises(SystemExit):
            entry.parse_args(['--resume_from', str(self.root), '--p_run', str(self.root)])

    def test_retention_counts_separate_shots_and_never_pools_metric_values(self):
        rows = []
        for comparator in (*helpers.OUTPUT_DEFINITION['comparisons'], 'original_A'):
            for shot in (1, 2, 4):
                for index, dataset in enumerate(helpers.DATASETS):
                    net = (10. if index < 3 else -.5) if shot in (1, 2) else (1. if index < 2 else -1.)
                    rows.append(dict(Condition='Q', Comparator=comparator, Shot=shot,
                                     Dataset=dataset, Category='Mean', Net=net))
        helpers._retention(rows, self.root, '')
        saved = read_json(self.root / 'retention_summary.json')
        self.assertTrue(all(row['PassingShots'] == 2 and row['Retain'] for row in saved['results']))
        for row in rows:
            if row['Shot'] == 2:
                row['Net'] = -.1
        helpers._retention(rows, self.root, '')
        saved = read_json(self.root / 'retention_summary.json')
        self.assertTrue(all(row['PassingShots'] == 1 and not row['Retain'] for row in saved['results']))
        helpers._retention(rows, self.root, 'common_')
        common = read_json(self.root / 'common_retention_summary.json')
        self.assertNotIn('original_A', {row['Comparator'] for row in common['results']})

    def test_six_outputs_share_one_encoding_and_both_evaluators_use_actual_donors(self):
        import numpy as np
        import torch
        from PIL import Image
        from pqa_common_metrics import binary_metrics

        data, output = self.root / 'data', self.root / 'output'
        data.mkdir()
        output.mkdir()
        labels, paths, records, masks = (0, 1, 0, 1), [], [], []
        foreground = np.array([[1, 0], [0, 1]], dtype=bool)
        for index, label in enumerate(labels):
            image, mask = data / f'image{index}.png', data / f'mask{index}.png'
            Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8)).save(image)
            Image.fromarray(foreground.astype(np.uint8) * 255).save(mask)
            paths.append(str(image))
            masks.append(foreground if label else np.zeros_like(foreground))
            records.append(dict(img_path=image.name, mask_path=mask.name, cls_name='sample', anomaly=label))
        write_json(data / 'meta.json', dict(test={'sample': records}))
        truth = torch.from_numpy(np.stack(masks))
        image = torch.zeros(4, 3, 2, 2)
        k_score, o_score, p_score = (torch.tensor(values) for values in (
            [.6, .4, .8, .2], [.1, .9, .3, .7], [.2, .8, .4, .6]))
        items = dict(img=image, img_path=paths, cls_name=['sample'] * 4,
                     anomaly=torch.tensor(labels), img_mask=truth[:, None].float())
        expected = [dict(Category='sample', **{'Image Path': path, 'Sample Type': 'Anomaly' if label else 'Normal'})
                    for path, label in zip(paths, labels)]
        p_history = [dict(Category='sample', **{'Image Path': path}, Label=label,
                         route_full=float(p_score[index]), route_dual=float(p_score[index]))
                     for index, (path, label) in enumerate(zip(paths, labels))]
        o_history = [dict(Category='sample', **{'Image Path': path}, Label=label,
                         K_dual=float(k_score[index]), O_full=float(o_score[index]), O_fresh_dual=float(o_score[index]))
                     for index, (path, label) in enumerate(zip(paths, labels))]
        calls, encoded = dict(encode=0, P=0, O=0), {}

        class Model:
            def encode_image(self, *args, **kwargs):
                calls['encode'] += 1
                return image, [image]

        def p_predict(*args):
            calls['P'] += 1
            encoded['P'] = args[:4]
            return .1 + .7 * truth.float(), p_score

        def o_predict(*args):
            calls['O'] += 1
            encoded['O'] = args[:4]
            return dict(K_dual=truth.float(), O_full=1 - truth.float()), dict(K_dual=k_score, O_full=o_score)

        def synthetic_finish(buffer, device):
            local, global_ = [], []
            for name in buffer.conditions:
                local.append(dict(Category=buffer.category, Condition=name,
                    **dict(zip(('AUROC', 'AP', 'F1max'), binary_metrics(
                        torch.stack(buffer.masks).numpy(), torch.stack(buffer.maps[name]).numpy())))))
                global_.append(dict(Category=buffer.category, Condition=name,
                    **dict(zip(('AUROC', 'AP', 'F1max'), binary_metrics(
                        buffer.labels, torch.stack(buffer.scores[name]).numpy())))))
            return local, global_

        state = SimpleNamespace(device='cpu', model=Model(), memory=({}, {}), loader=[items],
            config=SimpleNamespace(test_data_path=str(data), image_size=2, features_list=[6, 12, 18, 24]))
        router = entry.PredictionRouter(SimpleNamespace(predict=p_predict), SimpleNamespace(predict=o_predict),
                                        p_history, expected)
        fake_test = SimpleNamespace(prompt_association=lambda *args: (torch.zeros(1), [torch.zeros(1)]))
        with patch.dict(sys.modules, {'test': fake_test}), patch.object(MetricsBuffer, 'finish', synthetic_finish):
            native = entry._evaluate(state, state.loader, output, expected, router, helpers.CONDITIONS,
                aliases=helpers.ALIASES, common_evaluation=True, history_scores=o_history)
        self.assertEqual(calls, dict(encode=1, P=1, O=1))
        self.assertTrue(all(left is right for left, right in zip(encoded['P'], encoded['O'])))
        for rows in (native, read_csv(output / 'common_metrics.csv')):
            lookup = {(row['Category'], row['Condition']): row for row in rows}
            self.assertEqual({row['Condition'] for row in rows}, set(helpers.CONDITIONS))
            for category in ('sample', 'Mean'):
                for field in helpers.FIELDS:
                    donor = 'O_full' if field in helpers.FIELDS[:3] else 'route_full'
                    self.assertEqual(float(lookup[category, 'Q'][field]), float(lookup[category, donor][field]))
        self.assertEqual(router.count, 4)
        self.assertEqual(len(read_csv(output / 'score_checks.csv')), 12)


if __name__ == '__main__':
    unittest.main()
