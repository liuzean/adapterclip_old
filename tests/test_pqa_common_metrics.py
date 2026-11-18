"""CPU synthetic checks for O's second evaluator; no model weights or inference."""
import importlib.util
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
from pqa_common_metrics import CommonMetrics, FIELDS, binary_metrics


def official_module():
    """Read the completed comparator for development parity, never at runtime."""
    path = ROOT / 'Reference/DictAS/common_evaluation.py'
    if not path.is_file():
        raise unittest.SkipTest('Optional ignored DictAS checkout is not installed; common runtime is independent.')
    spec = importlib.util.spec_from_file_location('dictas_metric_reference', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture(root, categories=('a', 'b'), size=5):
    root.mkdir()
    metadata = dict(train={}, test={})
    paths, masks = {}, {}
    raw = np.array([[1, 0], [0, 255]], dtype=np.uint8)
    foreground = np.asarray(Image.fromarray((raw > 0).astype(np.uint8) * 255).resize(
        (size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255 > .5
    for category in categories:
        folder = root / category
        folder.mkdir()
        records, category_paths = [], []
        for index, label in enumerate((0, 1, 0, 1)):
            image = folder / f'image{index}.png'
            mask = folder / f'mask{index}.png'
            Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8)).save(image)
            Image.fromarray(raw).save(mask)
            category_paths.append(str(image))
            records.append(dict(img_path=str(image.relative_to(root)), mask_path=str(mask.relative_to(root)),
                                cls_name=category, anomaly=label))
        metadata['test'][category] = records
        metadata['train'][category] = [records[0]]
        paths[category] = category_paths
        masks[category] = np.stack([np.zeros_like(foreground), foreground,
                                    np.zeros_like(foreground), foreground])
    (root / 'meta.json').write_text(json.dumps(metadata), encoding='utf-8')
    return paths, masks


class CommonMetricTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.root = self.base / 'data'
        self.paths, self.masks = fixture(self.root)
        self.labels = np.array([0, 1, 0, 1])

    def tearDown(self):
        self.tmp.cleanup()

    def test_step_ap_and_ties_match_completed_dictas_evaluator(self):
        reference = official_module()
        for labels, scores in (([1, 0, 1, 0], [.9, .8, .7, .1]),
                               ([0, 1], [.5, .5]),
                               ([0, 0, 1, 1], [3., 1., 3., -1.])):
            np.testing.assert_array_equal(binary_metrics(labels, scores),
                                          reference._binary_metrics(labels, scores))
        self.assertAlmostEqual(binary_metrics([1, 0, 1, 0], [.9, .8, .7, .1])[1], 100 * 5 / 6)

    def test_all_conditions_original_masks_and_category_means_equal_reference(self):
        reference = official_module()
        conditions = ('K_dual', 'K_original_local', 'O_dual', 'O_full')
        evaluator = CommonMetrics(self.root, self.base / 'new', conditions, image_size=5)
        previous = {name: reference.CommonEvaluator(self.root, self.base / name, image_size=5)
                    for name in conditions}
        for number, category in enumerate(self.paths):
            truth = self.masks[category]
            maps = {name: truth.astype(np.float32) * (index + 1)
                    for index, name in enumerate(conditions)}
            maps['O_full'] = maps['O_dual']
            scores = {name: np.array([.2, .9, .4, .7]) + number * .1 for name in conditions}
            scores['O_full'] = np.array([.9, .2, .7, .4])
            evaluator.add_category(category, self.paths[category], self.labels,
                ((name, None if name == 'O_full' else maps[name], scores[name]) for name in conditions),
                expected_masks=truth, pixel_aliases={'O_full': 'O_dual'})
            for name in conditions:
                previous[name].add_category(category, self.paths[category], self.labels,
                    scores[name], maps[name], expected_masks=truth)
        rows = evaluator.finish()
        self.assertEqual(evaluator.finish(), rows)
        table = {(row['Category'], row['Condition']): row for row in rows}
        for name in conditions:
            for old in previous[name].finish():
                current = table[old['Category'], name]
                np.testing.assert_array_equal([current[field] for field in FIELDS],
                                              [old[field] for field in FIELDS])
        self.assertEqual(len(rows), 12)
        self.assertEqual(table['Mean', 'K_dual']['P-AUROC'], 100)
        self.assertEqual(table['Mean', 'O_full']['I-AUROC'], 0)
        meta = json.loads((self.base / 'new/common_evaluation.json').read_text(encoding='utf-8'))
        self.assertEqual(meta['sample_count'], 8)
        self.assertEqual(meta['evaluation_size'], 5)
        self.assertIn('average_precision_score', meta['AP'])
        self.assertTrue(meta['same_inference'])
        self.assertFalse(meta['saved_full_maps'])
        self.assertFalse(any(isinstance(value, np.ndarray) for value in vars(evaluator).values()))

    def test_resize_only_pixel_maps_preserves_native_image_score_order(self):
        reference = official_module()
        evaluator = CommonMetrics(self.root, self.base / 'new', ('x',), image_size=5)
        for category in self.paths:
            maps = self.masks[category][:, ::2, ::2].astype(np.float32)
            scores = np.array([.9, .1, .8, .2])
            new = evaluator.add_category(category, self.paths[category], self.labels,
                [('x', maps, scores)], expected_masks=self.masks[category])[0]
            old = reference.CommonEvaluator(self.root, self.base / category, image_size=5)
            row = old.add_category(category, self.paths[category], self.labels, scores, maps,
                                   expected_masks=self.masks[category])
            np.testing.assert_array_equal([new[field] for field in FIELDS], [row[field] for field in FIELDS])
            self.assertEqual(new['I-AUROC'], 0)
        evaluator.finish()

    def test_bad_labels_masks_paths_or_condition_coverage_fail(self):
        evaluator = CommonMetrics(self.root, self.base / 'new', ('x',), image_size=5)
        category = 'a'
        paths, masks = self.paths[category], self.masks[category]
        preds = [('x', masks.astype(np.float32), [.1, .9, .2, .8])]
        with self.assertRaisesRegex(ValueError, 'label'):
            evaluator.add_category(category, paths, self.labels[::-1], preds, expected_masks=masks)
        with self.assertRaisesRegex(ValueError, 'loader masks'):
            evaluator.add_category(category, paths, self.labels, preds, expected_masks=np.zeros_like(masks))
        with self.assertRaisesRegex(ValueError, 'complete original'):
            evaluator.add_category(category, paths[:2], self.labels[:2], [], expected_masks=masks[:2])
        with self.assertRaisesRegex(ValueError, 'condition coverage'):
            evaluator.add_category(category, paths, self.labels, [], expected_masks=masks)
        with self.assertRaisesRegex(ValueError, 'incomplete|Incomplete'):
            evaluator.finish()
        with self.assertRaisesRegex(ValueError, 'Duplicate or unexpected'):
            evaluator.add_category(category, paths, self.labels, preds + preds, expected_masks=masks)

    def test_alias_must_refer_to_previously_evaluated_condition(self):
        evaluator = CommonMetrics(self.root, self.base / 'new', ('x', 'y'), image_size=5)
        with self.assertRaisesRegex(ValueError, 'evaluated source'):
            evaluator.add_category('a', self.paths['a'], self.labels,
                [('y', None, [.1, .9, .2, .8])], expected_masks=self.masks['a'], pixel_aliases={'y': 'x'})

    def test_reject_nonfinite_single_label_or_existing_outputs(self):
        for scores in ([.1, float('nan')], [.1, float('inf')]):
            with self.assertRaisesRegex(ValueError, 'finite'):
                binary_metrics([0, 1], scores)
        with self.assertRaisesRegex(ValueError, 'single-label'):
            binary_metrics([0, 0], [.1, .2])
        output = self.base / 'new'
        output.mkdir()
        (output / 'common_metrics.csv').write_text('prior result')
        with self.assertRaises(FileExistsError):
            CommonMetrics(self.root, output, ('x',), image_size=5)
        self.assertEqual((output / 'common_metrics.csv').read_text(), 'prior result')

    def test_same_mock_forward_supplies_both_evaluators_and_source_stays_historical(self):
        """Count CPU mock forwards; no CLIP/adapters/checkpoints are loaded."""
        import torch
        from fusion_ablation_utils import read_csv, write_csv
        from pqa_cra_joint_evaluation import evaluate_model

        conditions = ('K_dual', 'K_original_local', 'O_dual', 'O_full')
        paths = self.paths['a'] + self.paths['b']
        categories = ['a'] * 4 + ['b'] * 4
        truth = torch.from_numpy(np.concatenate([self.masks['a'], self.masks['b']]))
        native = torch.tensor([.2, .9, .4, .7] * 2)
        image = torch.zeros((8, 3, 5, 5))
        items = dict(img=image, cls_name=categories, img_path=paths,
                     anomaly=torch.tensor([0, 1, 0, 1] * 2), img_mask=truth[:, None].float())
        expected = [dict(Category=category, **{'Image Path': path},
                         **{'Sample Type': 'Anomaly' if label else 'Normal'})
                    for category, path, label in zip(categories, paths, items['anomaly'])]
        calls = dict(encode=0, predict=0, historical=0, integrity=0)

        class Model:
            def encode_image(self, *args, **kwargs):
                calls['encode'] += 1
                return image, [image]

        class Engine:
            def set_training(self, value):
                self.training = value

            def predict(self, *args):
                calls['predict'] += 1
                maps = {name: truth.float() for name in conditions}
                maps['K_original_local'] = 1 - truth.float()
                return maps, {name: native for name in conditions}

            def check_integrity(self):
                calls['integrity'] += 1

        class HistoricalBuffer:
            def __init__(self, category, conditions):
                self.category, self.conditions = category, conditions
                self.labels, self.masks = [], []
                self.maps, self.scores = ({name: [] for name in conditions} for _ in range(2))

            def append(self, mask, label, maps, scores, index):
                self.labels.append(label)
                self.masks.append(mask.to(torch.uint8))
                for name in self.conditions:
                    self.maps[name].append(maps[name][index])
                    self.scores[name].append(scores[name][index])

            def finish(self, device):
                calls['historical'] += 1
                # Only the historical *call plumbing* is mocked here. Real
                # native evaluator behavior is deliberately not claimed.
                return ([dict(Category=self.category, Condition=name, **{field: 50. for field in FIELDS[3:]})
                         for name in self.conditions],
                        [dict(Category=self.category, Condition=name, **{field: 50. for field in FIELDS[:3]})
                         for name in self.conditions])

        def historical_tables(output, pixels, images):
            rows = [dict(pixel, **{field: current[field] for field in FIELDS[:3]})
                    for pixel, current in zip(pixels, images)]
            write_csv(output / 'metrics_combined.csv', ['Category', 'Condition', *FIELDS], rows)
            return rows

        fake_rma = SimpleNamespace(MetricsBuffer=HistoricalBuffer, cleanup=lambda: None,
                                   save_tables=historical_tables)
        fake_test = SimpleNamespace(prompt_association=lambda *args: (torch.zeros(1), [torch.zeros(1)]))
        state = SimpleNamespace(device='cpu', config=SimpleNamespace(
            test_data_path=str(self.root), image_size=518, features_list=[6, 12, 18, 24]),
            model=Model(), memory=({}, {}))
        # This tiny fixture is 5x5. Keep the production fixed-grid guard intact,
        # replacing only construction's image_size for this synthetic test.
        original_common = CommonMetrics
        def tiny_common(root, output, names, image_size):
            self.assertEqual(image_size, 518)
            return original_common(root, output, names, image_size=5)
        with patch.dict(sys.modules, {'rma_utils': fake_rma, 'test': fake_test,
                                    'pqa_cra_joint_utils': SimpleNamespace(CONDITIONS=conditions)}):
            output = self.base / 'paired'
            output.mkdir()
            with patch('pqa_common_metrics.CommonMetrics', side_effect=tiny_common):
                evaluate_model(state, Engine(), [items], output, expected, common_evaluation=True)
            self.assertEqual(calls, dict(encode=1, predict=1, historical=2, integrity=1))
            self.assertTrue((output / 'metrics_combined.csv').is_file())
            self.assertTrue((output / 'common_metrics.csv').is_file())
            self.assertEqual(len(read_csv(output / 'image_scores.csv')), 8)
            self.assertEqual([float(row['O_dual']) for row in read_csv(output / 'image_scores.csv')],
                             native.tolist())
            calls.update(encode=0, predict=0, historical=0, integrity=0)
            source = self.base / 'source'
            source.mkdir()
            with patch('pqa_common_metrics.CommonMetrics', side_effect=AssertionError('Source common evaluator must stay disabled')):
                evaluate_model(state, Engine(), [items], source, expected)
            self.assertEqual(calls, dict(encode=1, predict=1, historical=2, integrity=1))
            self.assertFalse((source / 'common_metrics.csv').exists())


if __name__ == '__main__':
    unittest.main()
