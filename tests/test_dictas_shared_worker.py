"""CPU contracts for shared worker verification, using tiny synthetic images."""

from contextlib import redirect_stdout
import copy
import importlib.util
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
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Reference/DictAS"))
SPEC = importlib.util.spec_from_file_location("dictas_shared_worker", ROOT / "Reference/DictAS/test_shared_modes.py")
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)


class TinyCLIP(torch.nn.Module):
    """Deterministic token producer, never loads pretrained assets or uses CUDA."""
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        self.calls = 0

    def encode_image(self, images, layers):
        self.calls += 1
        count = len(images)
        value = images.mean(dim=(1, 2, 3)).view(count, 1, 1)
        basis = torch.arange(80, dtype=torch.float32).reshape(1, 5, 16) / 80
        tokens = [basis + value * torch.sin(basis * (i + 2)) for i in range(len(layers))]
        global_values = torch.arange(8, dtype=torch.float32).reshape(1, 8) + images.mean(dim=(1, 2, 3)).reshape(count, 1)
        return global_values, tokens, tokens


class SharedWorkerContracts(unittest.TestCase):
    def setUp(self):
        from models.DictAS import MyDictionary
        checks = ROOT / "results/static_checks"
        checks.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="dictas_shared_worker_", dir=checks)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.dataset_root = self.root / "SDD"
        self.dataset_root.mkdir()
        self.pair = self.root / "pair"
        self.pair.mkdir()
        self.outputs = {mode: self.pair / mode for mode in worker.MODES}
        self.args = SimpleNamespace(dataset="SDD", k_shot=1, seed=222,
                                    data_path=str(self.dataset_root), image_size=8,
                                    common_evaluation_size=9, features_list=[6, 12, 18, 24],
                                    scale_list=[1, 3], sigm=6, alpha=.5,
                                    TEST_For_BESTSEGMENTATION=True, six_metrics_only=True,
                                    skip_visualizations=True, checkpoint_path="unused.pth")
        records, self.batches = [], []
        for index, label in enumerate((0, 0, 1, 1)):
            image, mask = self.dataset_root / f"query{index}.png", self.dataset_root / f"mask{index}.png"
            Image.new("RGB", (8, 8), (index * 40, 0, 0)).save(image)
            truth = np.zeros((8, 8), dtype=np.uint8)
            if label:
                truth[2:6, 2:6] = 255
            Image.fromarray(truth).save(mask)
            records.append(dict(img_path=image.name, mask_path=mask.name, cls_name="sample", anomaly=label))
            self.batches.append(dict(cls_name=["sample"], img_ano=torch.full((1, 3, 8, 8), index / 4),
                                     img_good=torch.full((1, 1, 3, 8, 8), .12),
                                     img_ano_mask=torch.from_numpy(truth.copy()).float().reshape(1, 1, 8, 8) / 255,
                                     img_ano_path=[str(image)], anomaly=torch.tensor([label])))
        (self.dataset_root / "meta.json").write_text(json.dumps(dict(test=dict(sample=records))), encoding="utf-8")
        self.clip = TinyCLIP().eval()
        torch.manual_seed(77)
        self.model = MyDictionary(dict(vision_cfg=dict(width=16), embed_dim=8), self.args).eval()
        self.prompts = dict(sample=torch.stack((torch.arange(8).float(), -torch.arange(8).float()), dim=-1))

    def evaluate(self, cached=None, outputs=None):
        temporary = self.root / f"verify_{len(list(self.root.glob('verify_*')))}"
        temporary.mkdir()
        with redirect_stdout(io.StringIO()):
            return worker.evaluate_batches(self.args, self.clip, self.model, self.batches,
                                           self.batches, self.prompts, cached is None,
                                           outputs or self.outputs, temporary, self.pair, cached=cached)

    def test_full_condition_checks_original_maps_scores_and_both_metric_protocols(self):
        result = self.evaluate()
        self.assertEqual(result["processed_queries"], 4)
        self.assertEqual(result["stats"]["query_encodes"], 4)
        self.assertEqual(result["stats"]["reference_encodes"], 1)
        self.assertEqual(self.clip.calls, 5)
        self.assertEqual(result["stats"]["shared_lookup_calls"], 4 * 8)
        self.assertEqual(result["CommonMetricError"], 0)
        self.assertEqual(result["NativeMetricError"], 0)
        self.assertTrue(all(value == 0 for value in result["max_errors"].values()))
        self.assertEqual(len(result["per_image_outputs"]), 8)
        for mode in worker.MODES:
            self.assertTrue((self.outputs[mode] / "common_image_scores.csv").is_file())
            self.assertTrue((self.outputs[mode] / "common_metrics.csv").is_file())
            self.assertTrue((self.outputs[mode] / "results_SDD.csv").is_file())
            self.assertEqual(result["metric_outputs"][mode]["common"][-1]["Category"], "Mean")
        self.assertFalse(list(self.root.rglob("*.npy")))
        self.assertFalse(list(self.root.rglob("*.npz")))

    def test_cache_rechecks_all_output_hashes_scores_and_metrics_without_original_forward(self):
        result = self.evaluate()
        new_outputs = {mode: self.pair / f"cached_{mode}" for mode in worker.MODES}
        with patch.object(worker, "original_maps", side_effect=AssertionError("cached oracle must not run")):
            repeated = self.evaluate(cached=result, outputs=new_outputs)
        self.assertEqual(repeated["metric_outputs"], result["metric_outputs"])
        self.assertEqual(repeated["per_image_outputs"], result["per_image_outputs"])

    def test_changed_cached_map_cannot_be_adopted(self):
        result = self.evaluate()
        result["per_image_outputs"][0]["FinalMapSHA256"] = "changed"
        new_outputs = {mode: self.pair / f"mismatch_{mode}" for mode in worker.MODES}
        with self.assertRaisesRegex(ValueError, "force_verify"):
            self.evaluate(cached=result, outputs=new_outputs)

    def test_changed_cached_metrics_cannot_be_adopted(self):
        result = self.evaluate()
        result["metric_outputs"]["seg"]["common"][0]["P-AP"] += .1
        new_outputs = {mode: self.pair / f"metrics_mismatch_{mode}" for mode in worker.MODES}
        with self.assertRaisesRegex(ValueError, "cached common"):
            self.evaluate(cached=result, outputs=new_outputs)

    def test_cache_does_not_accumulate_tolerance_against_original_proof(self):
        result = self.evaluate()
        result["per_image_outputs"][0]["ImageScore"] += 1e-9
        new_outputs = {mode: self.pair / f"tiny_drift_{mode}" for mode in worker.MODES}
        with self.assertRaisesRegex(ValueError, "force_verify"):
            self.evaluate(cached=result, outputs=new_outputs)

    def test_original_forward_restores_mode_on_failure(self):
        previous = self.model.args
        with patch.object(self.model, "forward", side_effect=RuntimeError("synthetic failure")):
            with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                worker.original_maps(self.model, [], [], {"seg": self.args}, 8)
        self.assertIs(self.model.args, previous)

    def test_incomplete_or_mismatched_cache_is_rejected(self):
        path = self.root / "cache.json"
        good = dict(signature="exact", passed=True, full_condition_checked=True,
                    processed_queries=4, modes=list(worker.MODES), tolerance=1e-6,
                    reference_forward_evaluated=True,
                    per_image_outputs=[dict(Mode=mode, Category="sample", **{"Image Path": f"query{index}.png"},
                                            ImageScore=.5, RawMapSHA256="a" * 64, FinalMapSHA256="b" * 64)
                                       for mode in worker.MODES for index in range(4)],
                    metric_outputs={mode: {protocol: [dict(Category="Mean", **{f: 50 for f in worker.FIELDS})]
                                           for protocol in ("native", "common")} for mode in worker.MODES},
                    scope="native_dictionary_and_outputs_on_shared_CLIP_features")
        worker.write_json(path, good)
        self.assertEqual(worker.matching_cache(path, "exact", 4), good)
        self.assertIsNone(worker.matching_cache(path, "other", 4))
        self.assertIsNone(worker.matching_cache(path, "exact", 3))
        for field in ("passed", "full_condition_checked", "reference_forward_evaluated"):
            worker.write_json(path, dict(good, **{field: False}))
            self.assertIsNone(worker.matching_cache(path, "exact", 4))
        path.write_text("broken", encoding="utf-8")
        self.assertIsNone(worker.matching_cache(path, "exact", 4))

    def test_native_metric_hooks_restore_on_error(self):
        import common_evaluation
        from models import metric_and_visualization as native
        originals = (common_evaluation.CommonEvaluator, native.roc_auc_score,
                     native.average_precision_score, native.precision_recall_curve)
        with self.assertRaisesRegex(RuntimeError, "synthetic"):
            with worker.native_capture(None, {}):
                raise RuntimeError("synthetic")
        self.assertEqual((common_evaluation.CommonEvaluator, native.roc_auc_score,
                          native.average_precision_score, native.precision_recall_curve), originals)

    def test_failed_worker_never_emits_passed_or_complete_receipt(self):
        args = worker.parse_args([])
        args.verification_cache = ROOT / "Reference/DictAS/results/shared_mode_verification"
        with patch.object(worker, "parse_args", return_value=args), \
             patch.object(worker, "reserve_output", return_value=self.pair), \
             patch.object(worker, "run", side_effect=RuntimeError("synthetic worker failure")), \
             patch.object(worker, "cleanup") as cleanup, redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "synthetic worker failure"):
                worker.main([])
        self.assertFalse(worker.read_json(self.pair / "run_status.json")["complete"])
        self.assertFalse(worker.read_json(self.pair / "shared_verification.json")["passed"])
        cleanup.assert_called_once()

    def test_stat_identity_changes_when_input_file_changes(self):
        path = self.root / "identity_input"
        path.write_bytes(b"original")
        before = worker._stat(path)
        path.write_bytes(b"changed size")
        self.assertNotEqual(worker._stat(path), before)

    def test_absolute_error_and_metric_comparison_reject_changes(self):
        self.assertEqual(worker.absolute_errors([1], [1], "equal"), 0)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            worker.absolute_errors([1], [1.1], "bad")
        row = dict(Category="Mean", **{field: 50. for field in worker.FIELDS})
        self.assertEqual(worker.compare_metric_rows([row], [row], "equal"), 0)
        with self.assertRaisesRegex(ValueError, "category/order"):
            worker.compare_metric_rows([row], [dict(row, Category="different")], "bad")


if __name__ == "__main__":
    unittest.main()
