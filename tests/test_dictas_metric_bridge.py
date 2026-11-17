"""Verify the shared evaluator receives DictAS native scores, without a model."""

import csv
import importlib.util
import json
import logging
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Reference/DictAS"))
SPEC = importlib.util.spec_from_file_location(
    "dictas_metric_bridge", ROOT / "Reference/DictAS/models/metric_and_visualization.py")
metric = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(metric)


class CPUArray:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class NativeMetricBridge(unittest.TestCase):
    def test_both_modes_keep_native_image_scores_and_skip_unrequested_outputs(self):
        checks = ROOT / "results/static_checks"
        checks.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="dictas_bridge_", dir=checks) as folder:
            root = Path(folder) / "DTD"
            root.mkdir()
            labels = [0, 0, 1, 1]
            records, masks, paths = [], [], []
            for index, label in enumerate(labels):
                image, mask = root / f"image{index}.png", root / f"mask{index}.png"
                Image.new("RGB", (8, 8)).save(image)
                pixels = np.zeros((8, 8), dtype=np.uint8)
                if label:
                    pixels[2:5, 2:5] = 255
                Image.fromarray(pixels).save(mask)
                paths.append(str(image))
                masks.append(CPUArray(pixels > 0))
                records.append(dict(img_path=image.name, mask_path=mask.name,
                                    cls_name="sample", anomaly=label))
            (root / "meta.json").write_text(json.dumps(dict(test=dict(sample=records))), encoding="utf-8")
            maps = np.random.default_rng(4).random((4, 8, 8)).astype(np.float32)
            maps[2:, 2:5, 2:5] += 1
            text = np.array([.12, .25, .81, .7])
            results = dict(cls_names=["sample"] * 4, imgs_masks=masks, anomaly_maps=list(maps),
                           pr_sp=list(text), gt_sp=labels, path=paths)
            for segmentation in (True, False):
                with self.subTest(segmentation=segmentation):
                    output = Path(folder) / str(segmentation)
                    output.mkdir()
                    args = SimpleNamespace(dataset="DTD", data_path=str(root), save_path=str(output),
                                           image_size=8, common_evaluation_size=9,
                                           TEST_For_BESTSEGMENTATION=segmentation,
                                           six_metrics_only=True, skip_visualizations=True,
                                           checkpoint_path="unused.pth", alpha=.5)
                    native_maps = gaussian_filter(maps, sigma=6, axes=(1, 2)) if segmentation else maps
                    maximum = native_maps.max(axis=(1, 2))
                    normalize = lambda values: (values - values.min()) / (values.max() - values.min() + 1e-6)
                    expected = .5 * normalize(text) + .5 * normalize(maximum)
                    with patch.object(metric, "cal_pro_score", side_effect=AssertionError("PRO must be skipped")), \
                         patch.object(metric, "visualization", side_effect=AssertionError("No full visual dump")):
                        metric.calcuate_metric_pixel(results, ["sample"], logging.getLogger("bridge"),
                                                     alpha=.5, sigm=6, args=args)
                    with (output / "common_image_scores.csv").open(encoding="utf-8-sig", newline="") as stream:
                        actual = np.array([float(row["Image Score"]) for row in csv.DictReader(stream)])
                    np.testing.assert_array_equal(actual, expected)
                    self.assertTrue((output / "results_DTD.csv").is_file())
                    self.assertTrue((output / "common_metrics.csv").is_file())
                    self.assertFalse((output / "imgs").exists())


if __name__ == "__main__":
    unittest.main()
