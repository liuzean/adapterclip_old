"""Meaningful CPU checks of weighted, independently selected image-error rates."""
import copy
from fractions import Fraction
import math
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'models_test'))
from baseline_error_utils import select_threshold, summarize_image_scores


def brute_force(labels, scores):
    """Independent exhaustive classification oracle, including exact fractions."""
    n = labels.count(0)
    p = labels.count(1)
    candidates = sorted(set(scores)) + [math.nextafter(max(scores), math.inf)]
    outcomes = []
    for threshold in candidates:
        predictions = [int(score >= threshold) for score in scores]
        fp = sum(actual == 0 and predicted == 1 for actual, predicted in zip(labels, predictions))
        fn = sum(actual == 1 and predicted == 0 for actual, predicted in zip(labels, predictions))
        objective = Fraction(4 * fn, 5 * p) + Fraction(fp, 5 * n)
        outcomes.append(((objective, Fraction(fn, p), Fraction(fp, n), -threshold), threshold, fp, fn))
    return min(outcomes)


class WeightedErrorTests(unittest.TestCase):
    def test_matches_independent_exact_oracle_with_ties_and_imbalanced_classes(self):
        randomizer = random.Random(10)
        for size in range(2, 48):
            for repeat in range(10):
                labels = [0, 1] + [randomizer.randrange(2) for _ in range(size - 2)]
                scores = [randomizer.choice([-.5, .1, .1, .2, .8, 1.1]) for _ in labels]
                expected = brute_force(labels, scores)
                actual = select_threshold(labels, scores)
                self.assertEqual(actual['Threshold'], expected[1])
                self.assertEqual(actual['FP'], expected[2])
                self.assertEqual(actual['FN'], expected[3])
                self.assertAlmostEqual(actual['WeightedError'], float(expected[0][0]) * 100)

    def test_perfect_separation_keeps_full_precision_and_selects_boundary(self):
        threshold = math.nextafter(.5000000000000001, math.inf)
        result = select_threshold([0, 0, 1, 1], [.1, .5000000000000001, threshold, .9])
        self.assertEqual(result['Threshold'], threshold)
        self.assertEqual(result['FPR'], 0)
        self.assertEqual(result['FNR'], 0)
        self.assertEqual(result['WeightedError'], 0)
        self.assertEqual(result['TN'], 2)
        self.assertEqual(result['TP'], 2)

    def test_equal_scores_move_together_and_prioritize_avoiding_misses(self):
        result = select_threshold([0] * 19 + [1], [.12345678901234567] * 20)
        self.assertEqual(result['Threshold'], .12345678901234567)
        self.assertEqual((result['TN'], result['FP'], result['FN'], result['TP']), (0, 19, 0, 1))
        self.assertEqual(result['FPR'], 100)
        self.assertEqual(result['FNR'], 0)
        self.assertEqual(result['WeightedError'], 20)

    def test_equal_objective_prefers_lower_fnr_using_integer_comparison(self):
        # Genuine .2 tie: P=4 and N=1, one missed anomaly costs .2.
        labels = [0, 1, 1, 1, 1]
        scores = [.5, .1, .9, .9, .9]
        result = select_threshold(labels, scores)
        self.assertEqual(result['Threshold'], .1)
        self.assertEqual((result['FP'], result['FN']), (1, 0))
        self.assertEqual(result['WeightedError'], 20)
        for permutation in (list(reversed(range(5))), [2, 0, 4, 1, 3]):
            reordered = select_threshold([labels[i] for i in permutation], [scores[i] for i in permutation])
            self.assertEqual(result, reordered)

    def test_csv_numeric_labels_and_generators_are_supported(self):
        result = select_threshold((v for v in ['0', '1.0']), (v for v in ['-2.7', '4.3']))
        self.assertEqual(result['Threshold'], 4.3)
        self.assertEqual(result['WeightedError'], 0)

    def test_rejects_invalid_scores_labels_and_undefined_rates(self):
        invalid = [([], []), ([0], [.1]), ([1], [.1]), ([0, 1], [.1]),
                   ([0, .5], [.1, .2]), ([0, 2], [.1, .2]), ([0, float('nan')], [.1, .2]),
                   ([0, 1], [.1, float('inf')]), ([0, 1], [.1, float('nan')]),
                   ([0, 1], [.1, 'bad'])]
        for labels, scores in invalid:
            with self.subTest(labels=labels, scores=scores):
                with self.assertRaises(ValueError):select_threshold(labels, scores)

    def test_macro_average_is_not_pooled_counts_and_inputs_stay_unchanged(self):
        rows = []
        for category, labels, scores in [
            ('large', [0] * 9 + [1], [.1] * 10),
            ('small', [0, 1], [.1, .9]),
        ]:
            for i, (label, score) in enumerate(zip(labels, scores)):
                rows.append(dict(Dataset='Visa', Shot=1, Seed=10, Category=category,
                                 **{'Image Path': category + '/' + str(i) + '.png'},
                                 Label=label, Score=score, Untouched='keep'))
        before = copy.deepcopy(rows)
        decisions, summaries = summarize_image_scores(rows)
        self.assertEqual(rows, before)
        self.assertEqual([row['Category'] for row in summaries], ['large', 'small', 'AVG'])
        avg = summaries[-1]
        self.assertEqual(avg['FPR'], 50)
        self.assertEqual(avg['FNR'], 0)
        self.assertEqual(avg['WeightedError'], 10)
        self.assertNotEqual(avg['FPR'], 100 * 9 / 10)
        self.assertEqual(avg['Threshold'], '')
        self.assertEqual(avg['FP'], '')
        self.assertEqual((avg['Dataset'], avg['Shot'], avg['Seed']), ('Visa', 1, 10))
        self.assertTrue(all(row['Untouched'] == 'keep' for row in decisions))
        self.assertEqual(sum(row['ErrorType'] == 'FP' for row in decisions), 9)
        self.assertEqual(sum(row['ErrorType'] == 'TP' for row in decisions), 2)
        self.assertEqual(sum(row['ErrorType'] == 'TN' for row in decisions), 1)
        self.assertEqual(sum(row['ErrorType'] == 'FN' for row in decisions), 0)
        self.assertEqual([row['Score'] for row in decisions], [row['Score'] for row in rows])

    def test_single_product_has_explicit_avg_and_custom_score_column(self):
        rows = [dict(Category='single', **{'Image Path': 'normal.png'}, Label='0', Raw=.2),
                dict(Category='single', **{'Image Path': 'abnormal.png'}, Label='1', Raw=.9)]
        decisions, summaries = summarize_image_scores(rows, score_field='Raw')
        self.assertEqual(len(summaries), 2)
        self.assertEqual(summaries[1]['Category'], 'AVG')
        self.assertEqual(summaries[1]['FPR'], summaries[0]['FPR'])
        self.assertEqual(summaries[1]['FNR'], summaries[0]['FNR'])
        self.assertEqual(decisions[1]['Raw'], .9)
        self.assertEqual(decisions[1]['ErrorType'], 'TP')

    def test_false_negative_can_be_optimal_and_is_recorded_as_such(self):
        rows = []
        labels, scores = [0] + [1] * 10, [.5, .1] + [.9] * 9
        for index, (label, score) in enumerate(zip(labels, scores)):
            rows.append(dict(Category='product', **{'Image Path': str(index) + '.png'}, Label=label, Score=score))
        decisions, products = summarize_image_scores(rows)
        self.assertEqual(products[0]['Threshold'], .9)
        self.assertEqual((products[0]['FP'], products[0]['FN']), (0, 1))
        self.assertEqual(products[0]['FNR'], 10)
        self.assertEqual(products[0]['WeightedError'], 8)
        self.assertEqual(decisions[1]['ErrorType'], 'FN')
        self.assertEqual(decisions[1]['Prediction'], 0)

    def test_rejects_duplicate_images_and_mixed_condition_metadata(self):
        normal = dict(Category='sample', **{'Image Path': 'C:\\data\\TEST.png'}, Label=0, Score=.2)
        anomaly = dict(Category='sample', **{'Image Path': 'abnormal.png'}, Label=1, Score=.9)
        duplicate = dict(normal, **{'Image Path': 'c:/data/test.png'})
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            summarize_image_scores([normal, anomaly, duplicate])
        for field, first, second in [('Dataset', 'Visa', 'BTAD'), ('Shot', 1, 2), ('Seed', 10, 20)]:
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, 'separately'):
                    summarize_image_scores([dict(normal, **{field: first}), dict(anomaly, **{field: second})])
                with self.assertRaisesRegex(ValueError, 'metadata'):
                    summarize_image_scores([dict(normal, **{field: first}), anomaly])
        with self.assertRaisesRegex(ValueError, 'product sample'):
            summarize_image_scores([normal])

    def test_import_does_not_load_model_or_metric_dependencies(self):
        import subprocess
        result = subprocess.run([sys.executable, '-B', '-c',
            "import sys;sys.path.insert(0,'models_test');import baseline_error_utils;"
            "assert not ({'torch','sklearn','numpy'} & set(sys.modules))"],
            cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
