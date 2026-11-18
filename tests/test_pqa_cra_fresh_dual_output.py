"""CPU synthetic and scheduler checks for O's fresh-CRA dual-output validation."""
from contextlib import nullcontext
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'models_test'))
import pqa_cra_fresh_dual_output as entry
import pqa_cra_fresh_dual_utils as helpers
from fusion_ablation_utils import read_csv, read_json, write_json
from pqa_common_metrics import CommonMetrics, binary_metrics
from rma_utils import MetricsBuffer


def original_table():
    rows = []
    for category in ('sample', 'Mean'):
        for condition in ('K_dual', 'K_original_local', 'O_dual', 'O_full'):
            values = {field: (90 if field.startswith('I-') else 70) for field in helpers.FIELDS}
            if condition == 'O_full':
                values = {field: (95 if field.startswith('I-') else 60) for field in helpers.FIELDS}
            rows.append(dict(Category=category, Condition=condition, **values))
    return rows


def current_table():
    original = original_table()
    rows = [row for row in original if row['Condition'] in ('K_dual', 'O_full')]
    for category in ('sample', 'Mean'):
        rows.append(dict(Category=category, Condition='O_fresh_dual',
                         **{field: 95 if field.startswith('I-') else 70 for field in helpers.FIELDS}))
    return rows


class FreshDualTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / 'results/pqa_cra_fresh_dual_output_development/20261118/unit_temp'
        base.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_route_uses_complete_new_score_with_H_map(self):
        import torch
        h_map = torch.full((2, 3, 3), 99.)
        new_map = torch.full((2, 3, 3), -2.)
        old_score, new_score = torch.tensor([.1, .2]), torch.tensor([.8, .9])
        maps, scores = entry.route(dict(K_dual=h_map, O_full=new_map),
                                   dict(K_dual=old_score, O_full=new_score))
        self.assertIs(maps['O_fresh_dual'], h_map)
        self.assertIs(scores['O_fresh_dual'], new_score)
        self.assertFalse(torch.equal(scores['O_fresh_dual'], h_map.flatten(1).max(1).values))

    def test_buffer_caches_two_donors_and_reuses_checked_metrics(self):
        import torch
        maps, scores = entry.route(
            dict(K_dual=torch.zeros(2, 2, 2), O_full=torch.ones(2, 2, 2)),
            dict(K_dual=torch.tensor([.1, .2]), O_full=torch.tensor([.8, .9])))
        buffer = helpers.FreshDualBuffer('sample')
        buffer.append(torch.zeros(2, 2), 0, maps, scores, 0)
        self.assertEqual(set(buffer.maps), {'K_dual', 'O_full'})
        pixels = [dict(Category='sample', Condition=name, **{field: value for field in helpers.FIELDS[3:]})
                  for name, value in [('K_dual', 70), ('O_full', 60)]]
        images = [dict(Category='sample', Condition=name, **{field: value for field in helpers.FIELDS[:3]})
                  for name, value in [('K_dual', 90), ('O_full', 95)]]
        with patch.object(MetricsBuffer, 'finish', return_value=(pixels, images)):
            local, global_ = buffer.finish('cpu')
        self.assertEqual(local[-1]['Condition'], 'O_fresh_dual')
        self.assertEqual(local[-1]['P-AP'], 70)
        self.assertEqual(global_[-1]['I-AP'], 95)
        changed = dict(scores, O_fresh_dual=torch.tensor([.3, .4]))
        with self.assertRaisesRegex(ValueError, 'donors'):
            buffer.append(torch.zeros(2, 2), 0, maps, changed, 0)

    def test_offline_comparison_checks_all_categories_and_six_metrics(self):
        checks, offline, deltas = helpers.compare_metrics(current_table(), original_table(), ['sample'], 'common')
        self.assertEqual(len(checks), 2 * 3 * 6)
        self.assertTrue(all(row['Passed'] for row in checks))
        self.assertTrue(all(row['I-AP'] == 95 and row['P-AP'] == 70 for row in offline))
        self.assertTrue(all(row['Net'] == 15 for row in deltas if row['Comparator'] == 'K_dual'))
        bad = copy.deepcopy(current_table())
        next(row for row in bad if row['Condition'] == 'O_fresh_dual')['P-AP'] += .1
        with self.assertRaisesRegex(ValueError, 'same-inference donor'):
            helpers.compare_metrics(bad, original_table(), ['sample'], 'historical')

    def test_missing_candidate_identity_flag_cannot_complete_round(self):
        state = dict(complete=True, same_H_map_passed=True, same_O_score_passed=True,
                     historical_scores_passed=True, offline_six_metric_parity_passed=True,
                     dual_evaluation_passed=True, frozen_integrity_passed=True, processed_queries=4)
        write_json(self.root / 'run_status.json', state)
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            helpers.verified_complete(self.root, 4)

    def test_interrupted_condition_stops_and_resume_skips_completed_round(self):
        result_root = self.root / 'results'
        plan = dict(jobs={'Visa/1': {'queries': 4}, 'Visa/2': {'queries': 4}})
        calls, cleaned = [], []
        failed = False

        def child(command):
            nonlocal failed
            shot = command[command.index('--_shot') + 1]
            calls.append(shot)
            output = Path(command[command.index('--_output') + 1])
            output.mkdir()
            if shot == '2' and not failed:
                failed = True
                write_json(output / 'run_status.json', {'complete': False})
                raise RuntimeError('synthetic interruption')
            write_json(output / 'run_status.json', {'complete': True})

        def summary(session, state):
            for name in helpers.SUMMARY_FILES:
                (session / name).write_text('synthetic summary', encoding='utf-8')

        patches = dict(RESULT_ROOT=result_root, preflight=lambda *args: plan,
                       verify_files=lambda *args: None, session_lock=lambda *args: nullcontext(),
                       run_child=child, cleanup=lambda: cleaned.append(True),
                       verified_complete=lambda *args: None, summarize=summary,
                       checked_session=lambda *args: None)
        with patch.multiple(entry, **patches):
            with self.assertRaisesRegex(RuntimeError, 'synthetic interruption'):
                entry.main([])
            session = result_root / 'O_fresh_dual_seed10'
            saved = read_json(session / 'run_status.json')
            self.assertEqual(saved['completed_jobs'], ['Visa/1'])
            self.assertEqual(saved['current'], {'dataset': 'Visa', 'shot': 2})
            entry.main(['--resume_from', str(session)])
            self.assertTrue(read_json(session / 'run_status.json')['complete'])
        self.assertEqual(calls, ['1', '2', '2'])
        self.assertEqual(len(cleaned), 3)

    def test_one_encoded_batch_produces_three_outputs_and_two_evaluations(self):
        import torch
        data = self.root / 'data'
        data.mkdir()
        raw_mask = np.array([[1, 0], [0, 255]], dtype=np.uint8)
        foreground = np.asarray(Image.fromarray((raw_mask > 0).astype(np.uint8) * 255).resize(
            (5, 5), Image.Resampling.BILINEAR), dtype=np.float32) / 255 > .5
        paths, records, masks = [], [], []
        for index, label in enumerate((0, 1, 0, 1)):
            image, mask = data / f'image{index}.png', data / f'mask{index}.png'
            Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8)).save(image)
            Image.fromarray(raw_mask).save(mask)
            paths.append(str(image))
            records.append(dict(img_path=image.name, mask_path=mask.name, cls_name='sample', anomaly=label))
            masks.append(foreground if label else np.zeros_like(foreground))
        write_json(data / 'meta.json', dict(test={'sample': records}, train={'sample': [records[0]]}))
        truth = torch.from_numpy(np.stack(masks))
        image = torch.zeros(4, 3, 5, 5)
        old_score, new_score = torch.tensor([.1, .8, .3, .6]), torch.tensor([.2, .9, .4, .7])
        items = dict(img=image, img_path=paths, cls_name=['sample'] * 4,
                     anomaly=torch.tensor([0, 1, 0, 1]), img_mask=truth[:, None].float())
        expected = [dict(Category='sample', **{'Image Path': path},
                         **{'Sample Type': 'Anomaly' if label else 'Normal'})
                    for path, label in zip(paths, (0, 1, 0, 1))]
        recorded = [dict(Category='sample', **{'Image Path': path}, Label=label,
                         K_dual=float(old_score[index]), O_full=float(new_score[index]))
                    for index, (path, label) in enumerate(zip(paths, (0, 1, 0, 1)))]
        calls = dict(encode=0, predict=0)

        class Model:
            def encode_image(self, *args, **kwargs):
                calls['encode'] += 1
                return image, [image]

        class Engine:
            def set_training(self, training):
                pass

            def predict(self, *args):
                calls['predict'] += 1
                return dict(K_dual=truth.float(), O_full=1 - truth.float()), dict(K_dual=old_score, O_full=new_score)

        def synthetic_historical_finish(buffer, device):
            pixels, images = [], []
            for name in buffer.conditions:
                pixels.append(dict(Category=buffer.category, Condition=name,
                    **dict(zip(('AUROC', 'AP', 'F1max'), binary_metrics(torch.stack(buffer.masks).numpy(),
                                                                 torch.stack(buffer.maps[name]).numpy())))))
                images.append(dict(Category=buffer.category, Condition=name,
                    **dict(zip(('AUROC', 'AP', 'F1max'), binary_metrics(buffer.labels,
                                                                 torch.stack(buffer.scores[name]).numpy())))))
            return pixels, images

        def tiny_common(root, output, conditions, image_size):
            self.assertEqual(image_size, 518)
            return CommonMetrics(root, output, conditions, image_size=5)

        state = SimpleNamespace(device='cpu', model=Model(), memory=({}, {}), loader=[items],
            config=SimpleNamespace(test_data_path=str(data), image_size=518, features_list=[6, 12, 18, 24]))
        output = self.root / 'output'
        output.mkdir()
        fake_test = SimpleNamespace(prompt_association=lambda *args: (torch.zeros(1), [torch.zeros(1)]))
        with patch.dict(sys.modules, {'test': fake_test}), patch.object(MetricsBuffer, 'finish', synthetic_historical_finish), \
                patch('pqa_common_metrics.CommonMetrics', side_effect=tiny_common):
            native, common, count = entry.evaluate(state, Engine(), expected, recorded, output, lambda *args: None)
        self.assertEqual(calls, dict(encode=1, predict=1))
        self.assertEqual(count, 4)
        self.assertEqual({row['Condition'] for row in native}, set(helpers.CONDITIONS))
        self.assertEqual({row['Condition'] for row in common}, set(helpers.CONDITIONS))
        self.assertTrue(all(float(row['O_fresh_dual']) == float(row['O_full'])
                            for row in read_csv(output / 'image_scores.csv')))


if __name__ == '__main__':
    unittest.main()
