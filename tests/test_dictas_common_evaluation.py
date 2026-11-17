"""CPU-only common-metric and K donor contracts; never load model weights."""

import csv
from contextlib import redirect_stderr
import io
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
sys.path.insert(0, str(ROOT / "Reference/DictAS"))
from common_evaluation import CommonEvaluator, FIELDS, _binary_metrics
import evaluate_k_common as worker


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def fixture(root, categories=("c",)):
    root.mkdir()
    meta = {"train": {}, "test": {}}
    result = {}
    for category in categories:
        folder = root / category
        folder.mkdir()
        paths = []
        rows = []
        for label in (0, 1):
            image = folder / f"image{label}.png"
            Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8)).save(image)
            paths.append(str(image))
            mask = folder / f"mask{label}.png"
            # Value 1 must become full foreground BEFORE resizing.
            Image.fromarray(np.array([[1, 0], [0, 255]], dtype=np.uint8)).save(mask)
            rows.append(dict(img_path=str(image.relative_to(root)), mask_path=str(mask.relative_to(root)),
                             cls_name=category, specie_name="anomaly" if label else "good", anomaly=label))
        meta["test"][category] = rows
        meta["train"][category] = [rows[0]]
        result[category] = paths
    (root / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return result


def expected_masks(size):
    raw = np.array([[255, 0], [0, 255]], dtype=np.uint8)
    mask = np.asarray(Image.fromarray(raw).resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255 > .5
    return np.stack([np.zeros_like(mask), mask])


class CommonEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.root = self.base / "data"
        self.paths = fixture(self.root)["c"]
        self.output = self.base / "output"

    def tearDown(self):
        self.temporary.cleanup()

    def evaluator(self, size=4):
        return CommonEvaluator(self.root, self.output, size)

    def test_average_precision_is_step_ap_and_f1_handles_ties(self):
        metrics = _binary_metrics([1, 0, 1, 0], [.9, .8, .7, .1])
        self.assertAlmostEqual(metrics[0], 75)
        self.assertAlmostEqual(metrics[1], 100 * 5 / 6)
        self.assertAlmostEqual(metrics[2], 80)
        np.testing.assert_allclose(_binary_metrics([0, 1], [.5, .5]), [50, 50, 100 * 2 / 3])

    def test_native_image_scores_survive_independent_perfect_maps(self):
        evaluator = self.evaluator()
        masks = expected_masks(4)
        evaluator.add_category("c", self.paths, [0, 1], [.9, .1], masks.astype(np.float32), expected_masks=masks)
        rows = evaluator.finish()
        self.assertEqual(rows[0]["I-AUROC"], 0)
        self.assertEqual(rows[0]["P-AUROC"], 100)
        self.assertEqual(rows[-1]["Category"], "Mean")
        self.assertEqual([float(row["Image Score"]) for row in read_csv(self.output / "common_image_scores.csv")], [.9, .1])
        self.assertEqual(evaluator.finish(), rows)
        self.assertEqual(set(path.suffix for path in self.output.iterdir()), {".csv", ".json"})
        self.assertFalse(any(isinstance(value, np.ndarray) for value in evaluator.__dict__.values()))

    def test_original_gt_binarizes_before_pil_resize(self):
        evaluator = self.evaluator(5)
        expected = expected_masks(5)
        evaluator.add_category("c", self.paths, [0, 1], [.1, .9], expected.astype(np.float32), expected_masks=expected)
        self.assertFalse((self.output / "common_evaluation.json").exists())
        evaluator.finish()
        report = json.loads((self.output / "common_evaluation.json").read_text())
        self.assertEqual(report["evaluation_size"], 5)
        self.assertIn("average_precision_score", report["AP"])
        self.assertFalse(report["saved_full_maps"])

    def test_maps_resize_only_for_pixel_metrics(self):
        evaluator = self.evaluator(4)
        maps = np.array([[[0., 0.], [0., 0.]], [[1., 0.], [0., 1.]]], dtype=np.float32)
        aligned = np.stack([np.asarray(Image.fromarray(value).resize((4, 4), Image.Resampling.BILINEAR)) for value in maps])
        target = _binary_metrics(expected_masks(4), aligned)
        row = evaluator.add_category("c", self.paths, [0, 1], [5., 4.], maps)
        np.testing.assert_allclose([row[field] for field in FIELDS[3:]], target)
        self.assertEqual(row["I-AUROC"], 0)

    def test_expected_loader_mask_mismatch_fails(self):
        evaluator = self.evaluator()
        with self.assertRaisesRegex(ValueError, "loader masks"):
            evaluator.add_category("c", self.paths, [0, 1], [.1, .9], expected_masks(4).astype(float),
                                   expected_masks=np.zeros((2, 4, 4)))

    def test_path_label_and_complete_category_validation(self):
        evaluator = self.evaluator()
        maps = expected_masks(4).astype(float)
        for paths, labels in ((self.paths, [1, 0]), (self.paths[::-1], [0, 1]), ([self.paths[0]] * 2, [0, 1])):
            with self.subTest(paths=paths, labels=labels), self.assertRaises(ValueError):
                evaluator.add_category("c", paths, labels, [.1, .9], maps)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            evaluator.add_category("wrong", self.paths, [0, 1], [.1, .9], maps)
        with self.assertRaisesRegex(ValueError, "complete original category"):
            evaluator.add_category("c", self.paths[:1], [0], [.1], maps[:1])

    def test_paths_cannot_escape_dataset_root(self):
        outside = self.base / "outside.png"
        Image.fromarray(np.zeros((2, 2), dtype=np.uint8)).save(outside)
        with self.assertRaisesRegex(ValueError, "escaped"):
            self.evaluator().add_category("c", [outside, self.paths[1]], [0, 1], [.1, .9], expected_masks(4))

    def test_nonfinite_outputs_and_single_label_metrics_fail(self):
        evaluator = self.evaluator()
        for bad in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "Non-finite"):
                    evaluator.add_category("c", self.paths, [0, 1], [bad, .9], expected_masks(4))
                maps = expected_masks(4).astype(float)
                maps[0, 0, 0] = bad
                with self.assertRaisesRegex(ValueError, "Non-finite"):
                    evaluator.add_category("c", self.paths, [0, 1], [.1, .9], maps)
        with self.assertRaisesRegex(ValueError, "single-label"):
            _binary_metrics([0, 0], [.1, .2])

    def test_macro_mean_weights_categories_equally_and_releases_maps(self):
        root = self.base / "multi"
        paths = fixture(root, ("a", "b"))
        evaluator = CommonEvaluator(root, self.output, 4)
        maps = expected_masks(4).astype(float)
        evaluator.add_category("a", paths["a"], [0, 1], [.1, .9], maps)
        with self.assertRaisesRegex(ValueError, "incomplete category coverage"):
            evaluator.finish()
        evaluator.add_category("b", paths["b"], [0, 1], [.9, .1], maps)
        rows = evaluator.finish()
        self.assertEqual(rows[-1]["I-AUROC"], 50)
        for field in FIELDS:
            self.assertAlmostEqual(rows[-1][field], (rows[0][field] + rows[1][field]) / 2)
        with self.assertRaisesRegex(RuntimeError, "finished"):
            evaluator.add_category("b", paths["b"], [0, 1], [.9, .1], maps)

    def test_btad_semantic_categories_resolve_to_original_ids(self):
        root = self.base / "BTAD"
        paths = fixture(root, ("01", "02", "03"))
        evaluator = CommonEvaluator(root, self.output, 4)
        for semantic, original in (("metal1", "01"), ("wood", "02"), ("metal2", "03")):
            evaluator.add_category(semantic, paths[original], [0, 1], [.1, .9], expected_masks(4))
        self.assertEqual([row["Category"] for row in evaluator.finish()], ["01", "02", "03", "Mean"])

    def test_existing_common_outputs_are_not_overwritten(self):
        self.output.mkdir()
        (self.output / "common_metrics.csv").write_text("previous", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.evaluator()
        self.assertEqual((self.output / "common_metrics.csv").read_text(), "previous")


class KWorkerTests(unittest.TestCase):
    def test_cli_normalizes_dataset_and_keeps_fixed_protocol(self):
        args = worker.parse_args(["--dataset", "visa", "--shot", "4", "--output", "relative/new"])
        self.assertEqual((args.dataset, args.shot, args.seed, args.evaluation_size), ("Visa", 4, 10, 518))
        self.assertEqual(args.output, (ROOT / "relative/new").resolve())
        for extra in (("--seed", "222"), ("--evaluation_size", "512"), ("--device", "cpu")):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                worker.parse_args(["--dataset", "BTAD", "--shot", "1", "--output", "new", *extra])

    def test_query_order_label_and_native_score_parity(self):
        path = str(ROOT / "query.png")
        expected = {"Category": "c", "Image Path": path, "Sample Type": "Anomaly"}
        history = {"Category": "c", "Image Path": path, "Label": "1", "H": ".2", "K_CRA": ".7", "K_dual": ".7"}
        check = worker._query_check(expected, history, "c", path, 1, .2, .7 + 5e-7)
        self.assertTrue(check["Passed"])
        self.assertFalse(worker._query_check(expected, history, "c", path, 1, .2, .7 + 2e-6)["Passed"])
        with self.assertRaisesRegex(ValueError, "manifest"):
            worker._query_check(expected, history, "c", path, 0, .2, .7)
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            worker._query_check(expected, history, "c", path, 1, .2, float("nan"))

    def test_worker_uses_k_score_and_h_map_with_cpu_mock_predictions(self):
        import torch

        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = base / "data"
            paths = fixture(root, ("a", "b"))
            output = base / "out"
            evaluator = CommonEvaluator(root, output, 4)
            ordered_paths = paths["a"] + paths["b"]
            categories = ["a", "a", "b", "b"]
            labels = [0, 1, 0, 1]
            masks = torch.tensor(np.concatenate([expected_masks(4), expected_masks(4)]))
            h_scores = torch.tensor([.2, .3, .2, .3])
            k_scores = torch.tensor([.9, .1, .9, .1])
            manifest = [{"Category": category, "Image Path": path,
                         "Sample Type": "Anomaly" if label else "Normal"}
                        for category, path, label in zip(categories, ordered_paths, labels)]
            previous = [dict(Category=category, **{"Image Path": path}, Label=label,
                             H=float(h), K_CRA=float(k), K_dual=float(k))
                        for category, path, label, h, k in zip(categories, ordered_paths, labels, h_scores, k_scores)]
            items = dict(img=torch.zeros((4, 3, 4, 4)), cls_name=categories, img_path=ordered_paths,
                         img_mask=masks[:, None].float(), anomaly=torch.tensor(labels))
            state = SimpleNamespace(loader=[items])
            def fake_predict(*args):
                return {"H": masks.float(), "K_CRA": 1 - masks.float()}, {"H": h_scores, "K_CRA": k_scores}, {}
            with patch("cra_utils.predict_pair", side_effect=fake_predict):
                rows, count = worker._evaluate_batches(state, None, {"manifest": manifest}, previous, evaluator, output)
            self.assertEqual(count, 4)
            self.assertEqual(rows[-1]["I-AUROC"], 0)
            self.assertEqual(rows[-1]["P-AUROC"], 100)
            self.assertTrue(all(row["Passed"] == "True" for row in read_csv(output / "historical_score_checks.csv")))
            np.testing.assert_allclose([float(row["Image Score"]) for row in read_csv(output / "common_image_scores.csv")], k_scores.numpy())

    def test_worker_requires_new_output_before_any_model_loading(self):
        with tempfile.TemporaryDirectory() as existing:
            with self.assertRaises(FileExistsError):
                worker.main(["--dataset", "BTAD", "--shot", "1", "--output", existing])


if __name__ == "__main__":
    unittest.main()
