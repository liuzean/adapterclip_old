"""Reference-only seed isolation and resumable evaluation contracts.

These checks use synthetic ledgers and mocked subprocesses. They never load
CLIP, start CUDA inference, or consume the target datasets.
"""

import copy
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'models_test'))

import reference_sampling_common as common
import reference_sampling_workflow as workflow


class ReferenceSamplingContracts(unittest.TestCase):
    def test_reference_seed_changes_ledger_while_model_seed_stays_ten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = root / 'meta.json'
            metadata.write_text('{}', encoding='utf-8')
            references = {
                '20': [dict(img_path='sample/train/good/a.png', cls_name='sample', anomaly=0)],
                '30': [dict(img_path='sample/train/good/b.png', cls_name='sample', anomaly=0)],
            }
            manifest = [dict(Category='sample', **{'Image Path': str(root / 'sample/test/good/q.png'),
                                                  'Sample Type': 'Normal'})]
            job = dict(config=dict(test_data_path=str(root), seed=10, sigma=4, image_size=518),
                       references=references, classes=['sample'], manifest=manifest,
                       metadata_sha256=common.digest(metadata))
            original = copy.deepcopy(job)
            twenty = common.make_inputs(job, 20, 1)
            thirty = common.make_inputs(job, 30, 1)

            self.assertEqual(common.MODEL_SEED, 10)
            self.assertEqual(common.REFERENCE_SEEDS, (20, 30))
            self.assertEqual(twenty['config']['seed'], 10)
            self.assertEqual(thirty['config']['seed'], 10)
            self.assertEqual(twenty['config']['sigma'], thirty['config']['sigma'])
            self.assertEqual(twenty['config']['image_size'], thirty['config']['image_size'])
            self.assertEqual(twenty['manifest'], thirty['manifest'])
            self.assertNotEqual(twenty['reference_paths'], thirty['reference_paths'])
            self.assertEqual(twenty['references'], references['20'])
            self.assertEqual(thirty['references'], references['30'])
            self.assertEqual(job, original)

    def test_metadata_change_is_rejected_before_reference_use(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = root / 'meta.json'
            metadata.write_text('{}', encoding='utf-8')
            job = dict(config=dict(test_data_path=str(root)), references={'20': []},
                       classes=[], manifest=[], metadata_sha256=common.digest(metadata))
            metadata.write_text('{"changed": true}', encoding='utf-8')
            with self.assertRaises(ValueError):
                common.make_inputs(job, 20, 1)

    def test_six_metrics_allow_machine_precision_overshoot(self):
        rows = self.metric_rows()
        rows[0]['I-AP'] = '100.00000000000003'
        rows[1]['P-AUROC'] = '-0.00000001'
        common.valid_metrics(rows, ['sample'], 'original_A')

    def test_six_metrics_reject_invalid_values_and_incomplete_categories(self):
        for value in ('NaN', 'inf', '-inf', '100.01', '-0.01'):
            with self.subTest(value=value):
                rows = self.metric_rows()
                rows[0]['I-AP'] = value
                with self.assertRaises(ValueError):
                    common.valid_metrics(rows, ['sample'], 'original_A')
        for rows in (self.metric_rows()[:1], self.metric_rows() + self.metric_rows()[:1]):
            with self.subTest(rows=rows):
                with self.assertRaises(ValueError):
                    common.valid_metrics(rows, ['sample'], 'original_A')
        with self.assertRaises(ValueError):
            common.valid_metrics(self.metric_rows(), ['sample'], 'Q')

    def test_three_methods_finish_all_conditions_with_distinct_model_seed(self):
        plan = dict(methods=list(common.METHODS), reference_seeds=[20, 30])
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory).resolve()
            tasks = list(workflow.schedule(session, plan))
            self.assertEqual(len(tasks), 108)
            expected = [(seed, dataset, shot) for seed in (20, 30)
                        for dataset in common.DATASETS for shot in common.SHOTS]
            for number, method in enumerate(common.METHODS):
                group = tasks[number * 36:(number + 1) * 36]
                self.assertEqual({task['method'] for task in group}, {method})
                self.assertEqual([(task['reference_seed'], task['dataset'], task['shot'])
                                  for task in group], expected)
                self.assertEqual([task['round'] for task in group], list(range(1, 37)))
                for task in group:
                    self.assertEqual(Path(task['output']), session / method /
                                     f"reference_seed{task['reference_seed']}" /
                                     task['dataset'] / f"{task['shot']}shot")

    def test_entry_points_help_from_project_root_and_models_test(self):
        files = ('reference_sampling_a.py', 'reference_sampling_k.py',
                 'reference_sampling_q.py', 'run_reference_sampling.py')
        for directory in (ROOT, ROOT / 'models_test'):
            for name in files:
                with self.subTest(directory=directory, entry=name):
                    script = ROOT / 'models_test' / name
                    result = subprocess.run([sys.executable, '-B', str(script), '--help'],
                                            cwd=directory, capture_output=True, timeout=20)
                    self.assertEqual(result.returncode, 0, result.stderr.decode(errors='replace'))
                    self.assertIn(b'--reference_seeds', result.stdout)
                    self.assertIn(b'--resume_from', result.stdout)
                    self.assertIn(b'--status', result.stdout)

    def test_failure_cleans_up_and_keeps_partial_attempt_out_of_retry_path(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory).resolve()
            plan = dict(methods=['original_A'], reference_seeds=[20])
            task = next(workflow.schedule(session, plan))
            output = Path(task['output'])
            output.mkdir(parents=True)
            (output / 'partial.csv').write_text('original partial', encoding='utf-8')
            with patch.object(workflow, 'run_child', side_effect=RuntimeError('child failed')) as child, \
                    patch.object(workflow, 'cleanup') as cleanup, \
                    patch.object(workflow, 'verified_round') as verify:
                with self.assertRaisesRegex(RuntimeError, 'child failed'):
                    workflow.run_round(session, plan, task)
            cleanup.assert_called_once_with()
            verify.assert_not_called()
            child.assert_called_once()
            archived = output.with_name('1shot_interrupted01')
            self.assertEqual((archived / 'partial.csv').read_text(encoding='utf-8'), 'original partial')
            self.assertTrue(output.is_dir())
            self.assertFalse((output / 'partial.csv').exists())

    def test_success_verifies_round_only_after_child_and_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory).resolve()
            plan = dict(methods=['Q'], reference_seeds=[30])
            task = next(workflow.schedule(session, plan))
            calls = []
            with patch.object(workflow, 'run_child', side_effect=lambda command: calls.append('child')), \
                    patch.object(workflow, 'cleanup', side_effect=lambda: calls.append('cleanup')), \
                    patch.object(workflow, 'verified_round', side_effect=lambda *_: calls.append('verify')):
                workflow.run_round(session, plan, task)
            self.assertEqual(calls, ['child', 'cleanup', 'verify'])

    def test_wrong_model_seed_or_changed_completed_artifact_cannot_be_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory).resolve()
            plan = dict(methods=['Q'], reference_seeds=[20],
                        jobs={'Visa/1': dict(manifest=[dict(Category='sample')])})
            task = next(workflow.schedule(session, plan))
            output = Path(task['output'])
            output.mkdir(parents=True)
            receipt = dict(complete=True, model_seed=30, queries=1,
                           **{key: task[key] for key in ('method', 'reference_seed', 'dataset', 'shot')},
                           artifact_sha256={name: 'unused' for name in common.ROUND_FILES})
            common.write_json(output / 'run_status.json', receipt)
            with self.assertRaisesRegex(ValueError, 'mismatched'):
                workflow.verified_round(task, plan)

            for name in common.ROUND_FILES:
                (output / name).write_text('committed artifact', encoding='utf-8')
            receipt.update(model_seed=10,
                           artifact_sha256={name: common.digest(output / name) for name in common.ROUND_FILES})
            common.write_json(output / 'run_status.json', receipt)
            (output / 'image_scores.csv').write_text('changed', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'changed'):
                workflow.verified_round(task, plan)

    def test_resume_reuses_prefix_and_restarts_next_round(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory).resolve()
            plan = dict(methods=['original_A'], reference_seeds=[20])
            with patch.object(workflow, 'DATASETS', ('Visa',)), patch.object(workflow, 'SHOTS', (1, 2)):
                tasks = list(workflow.schedule(session, plan))
                state = dict(complete=False, completed_tasks=1, total_tasks=2, current=tasks[1],
                             error='previous failure')
                common.write_json(session / 'campaign_config.json', plan)
                common.write_json(session / 'run_status.json', state)
                with patch.object(workflow, 'verify_plan') as verify_plan, \
                        patch.object(workflow, 'verified_round') as verify, \
                        patch.object(workflow, 'run_round') as run, \
                        patch.object(workflow, 'summarize'):
                    workflow.execute(session, ('original_A',))
                verify_plan.assert_called()
                verify.assert_called_once_with(tasks[0], plan)
                run.assert_called_once_with(session, plan, tasks[1])
                saved = common.read_json(session / 'run_status.json')
                self.assertTrue(saved['complete'])
                self.assertEqual(saved['completed_tasks'], 2)
                self.assertIsNone(saved['current'])
                self.assertNotIn('error', saved)

    def test_resume_rejects_wrong_completed_prefix_without_starting_child(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory).resolve()
            plan = dict(methods=['original_A'], reference_seeds=[20])
            tasks = list(workflow.schedule(session, plan))
            state = dict(complete=False, completed_tasks=1, total_tasks=len(tasks), current=tasks[3])
            common.write_json(session / 'campaign_config.json', plan)
            common.write_json(session / 'run_status.json', state)
            with patch.object(workflow, 'verify_plan'), patch.object(workflow, 'run_round') as run:
                with self.assertRaisesRegex(ValueError, 'prefix'):
                    workflow.execute(session, ('original_A',))
                run.assert_not_called()

    def test_original_A_evaluation_keeps_model_seed_and_records_both_seed_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / 'meta.json').write_text('{}', encoding='utf-8')
            output = root / 'round'
            output.mkdir()
            references = [dict(img_path='sample/train/good/reference.png', cls_name='sample', anomaly=0)]
            manifest = [dict(Category='sample', **{'Image Path': str(root / name), 'Sample Type': kind})
                        for name, kind in (('normal.png', 'Normal'), ('defect.png', 'Anomaly'))]
            job = dict(config=dict(test_data_path=str(root), seed=10),
                       references={'20': references}, classes=['sample'], manifest=manifest,
                       metadata_sha256=common.digest(root / 'meta.json'))
            checkpoint = root / 'original_A.pth'
            plan = dict(jobs={'Visa/1': job},
                        weights={'A': dict(path=str(checkpoint), sha256='locked-A-weight', epoch=15)},
                        outputs={'original_A': 'original A native score and map'})
            task = dict(method='original_A', reference_seed=20, dataset='Visa', shot=1,
                        output=str(output))

            def native_test(inputs, folder, weight, dataset, shot, seed):
                self.assertEqual(seed, 10)
                self.assertEqual(inputs['config']['seed'], 10)
                self.assertEqual(inputs['config']['checkpoint_path'], str(checkpoint))
                self.assertEqual(weight, checkpoint)
                self.assertEqual(inputs['references'], references)
                self.assertEqual((dataset, shot), ('Visa', 1))
                for name in ('metrics_combined.csv', 'common_metrics.csv'):
                    common.save_rows(folder / name, self.metric_rows())
                common.write_json(folder / 'common_evaluation.json', {'same_inference': True})
                return [dict(Dataset='Visa', Shot=1, Seed=seed, Condition='original_A',
                             Category='sample', **{'Image Path': row['Image Path']},
                             Label=label, Score=score)
                        for row, label, score in zip(manifest, (0, 1), (.2, .8))]

            with patch.object(common, 'original_test', side_effect=native_test) as native:
                receipt = common.evaluate(task, plan)
            native.assert_called_once()
            self.assertTrue(receipt['complete'])
            self.assertEqual(receipt['queries'], 2)
            self.assertEqual(set(receipt['artifact_sha256']), set(common.ROUND_FILES))
            config = common.read_json(output / 'experiment_config.json')
            self.assertEqual((config['seed'], config['model_seed'], config['reference_seed']), (10, 10, 20))
            for name in ('image_scores.csv', 'image_decisions.csv', 'fpr_fnr_by_product.csv'):
                rows = common.read_csv(output / name)
                self.assertTrue(rows)
                self.assertTrue(all(row['ModelSeed'] == '10' and row['ReferenceSeed'] == '20' for row in rows))
            common.write_json(output / 'run_status.json', receipt)
            workflow.verified_round(task, plan)

    def test_final_summary_retry_clears_previous_error_after_all_rounds_finished(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory).resolve()
            plan = dict(methods=['original_A'], reference_seeds=[20])
            with patch.object(workflow, 'DATASETS', ('Visa',)), patch.object(workflow, 'SHOTS', (1,)):
                common.write_json(session / 'campaign_config.json', plan)
                common.write_json(session / 'run_status.json', dict(complete=False, current=None,
                    completed_tasks=1, total_tasks=1, error='earlier summary failure'))
                with patch.object(workflow, 'verify_plan'), patch.object(workflow, 'verified_round'), \
                        patch.object(workflow, 'run_round') as run, patch.object(workflow, 'summarize') as summarize:
                    workflow.execute(session, ('original_A',))
                run.assert_not_called()
                summarize.assert_called_once()
                saved = common.read_json(session / 'run_status.json')
                self.assertTrue(saved['complete'])
                self.assertNotIn('error', saved)

    def test_summaries_keep_reference_seeds_and_evaluation_protocols_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory).resolve()
            plan = dict(methods=list(common.METHODS), reference_seeds=[20, 30], reference10_metrics={})
            history = {}
            for protocol, offset in (('common', 0), ('historical', 10)):
                history[protocol] = {method: [dict(Category='Mean', Condition=method,
                    **{field: str(value + offset) for field in common.FIELDS})]
                    for method, value in (('original_A', 19), ('K_dual', 20), ('Q', 21))}
            plan['reference10_metrics']['Visa/1'] = history
            with patch.object(workflow, 'DATASETS', ('Visa',)), patch.object(workflow, 'SHOTS', (1,)):
                tasks = list(workflow.schedule(session, plan))
                for task in tasks:
                    output = Path(task['output'])
                    output.mkdir(parents=True)
                    current = {20: {'original_A': 20, 'K_dual': 21, 'Q': 23},
                               30: {'original_A': 20, 'K_dual': 24, 'Q': 22}}
                    value = current[task['reference_seed']][task['method']]
                    for filename, offset in (('common_metrics.csv', 0), ('metrics_combined.csv', 10)):
                        common.save_rows(output / filename, [dict(Category=category, Condition=task['method'],
                            **{field: str(value + offset) for field in common.FIELDS})
                            for category in ('sample', 'Mean')])
                    common.save_rows(output / 'references.csv', [dict(Category='sample',
                        **{'Image Path': f"reference{task['reference_seed']}.png"})])
                    common.save_rows(output / 'sample_manifest.csv', [dict(Category='sample',
                        **{'Image Path': 'same-query.png', 'Sample Type': 'Normal'})])
                workflow.summarize(session, plan, tasks)
            for protocol in ('common', 'historical'):
                deltas = common.read_csv(session / f'{protocol}_deltas_by_dataset.csv')
                self.assertEqual(len(deltas), 6)
                q_k = {int(row['ReferenceSeed']): row for row in deltas
                       if row['Method'] == 'Q' and row['Comparator'] == 'K_dual'}
                self.assertEqual(float(q_k[20]['AverageDeltaPP']), 2)
                self.assertEqual(float(q_k[30]['AverageDeltaPP']), -2)
                for seed, value in ((20, 3), (30, 2)):
                    row = next(row for row in deltas if int(row['ReferenceSeed']) == seed
                               and row['Method'] == 'Q' and row['Comparator'] == 'original_A')
                    self.assertEqual(float(row['AverageDeltaPP']), value)
                old_deltas = common.read_csv(session / f'{protocol}_reference_deltas.csv')
                q_old = {int(row['ReferenceSeed']): row for row in old_deltas if row['Method'] == 'Q'}
                self.assertEqual(float(q_old[20]['I-AUROC']), 2)
                self.assertEqual(float(q_old[30]['I-AUROC']), 1)
                summaries = common.read_csv(session / f'{protocol}_deltas_by_shot.csv')
                q_summaries = {int(row['ReferenceSeed']): row for row in summaries
                               if row['Method'] == 'Q' and row['Comparator'] == 'K_dual'}
                self.assertEqual(q_summaries[20]['PositiveDatasets'], '1')
                self.assertEqual(q_summaries[30]['PositiveDatasets'], '0')

    @staticmethod
    def metric_rows():
        return [dict(Category=category, Condition='original_A',
                     **{field: '50.0' for field in common.FIELDS})
                for category in ('sample', 'Mean')]


if __name__ == '__main__':
    unittest.main()
