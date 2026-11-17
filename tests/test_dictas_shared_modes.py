"""CPU numerical comparison with the unchanged DictAS forward."""

from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
DICTAS = ROOT / "Reference/DictAS"
sys.path.insert(0, str(DICTAS))
from models.DictAS import MyDictionary
from models.utils import BESTSEGMENTATION
from shared_modes import dictas_shared_maps, mode_args


def base_args(dataset="SDD", shot=1):
    return SimpleNamespace(dataset=dataset, k_shot=shot, features_list=[6, 12, 18, 24],
                           scale_list=[1, 3], sigm=6, alpha=.5)


def independent_maps(model, query, references, args, size):
    old_args = model.args
    try:
        model.args = args
        maps, _ = model(query, references, mode="test")
        maps = [F.interpolate(value.unsqueeze(1), size=size, mode="bilinear",
                              align_corners=True).squeeze() for value in maps]
        result = torch.mean(torch.stack(maps, dim=0), dim=0)
        return result.unsqueeze(0) if len(result.shape) == 2 else result
    finally:
        model.args = old_args


class SharedInferenceNumerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def model_and_tokens(self, dataset, shot=1, batch=1):
        torch.manual_seed(123)
        model = MyDictionary(dict(vision_cfg=dict(width=16), embed_dim=8), base_args(dataset, shot)).eval()
        configs = {"seg": mode_args(model.args, True), "cls": mode_args(model.args, False)}
        count = len(configs["seg"].features_list)
        raw_query = [torch.randn(batch, 9, 16) for _ in range(count)]
        references = [torch.randn(shot, 9, 16) for _ in range(count)]
        with torch.no_grad():
            query = [model.Value_Generator(value) for value in raw_query]
        return model, query, references, configs

    def test_modes_match_independent_forward_all_seven_datasets_and_shots(self):
        for dataset in ("Visa", "BTAD", "MPDD", "SDD", "DTD", "part_glass", "mvtec"):
            for shot in (1, 2, 4):
                with self.subTest(dataset=dataset, shot=shot):
                    model, query, references, configs = self.model_and_tokens(dataset, shot)
                    old_args = deepcopy(vars(model.args))
                    with torch.no_grad():
                        expected = {name: independent_maps(model, query, references, args, 11)
                                    for name, args in configs.items()}
                        actual, stats = dictas_shared_maps(model, query, references, configs, 11)
                    for mode in configs:
                        torch.testing.assert_close(actual[mode], expected[mode], rtol=0, atol=0)
                    self.assertEqual(vars(model.args), old_args)
                    self.assertLess(stats["lookup_calls"], stats["independent_lookup_calls"])
                    self.assertEqual(stats["reused_lookup_calls"], len(query) * len(configs["cls"].scale_list))

    def test_preserve_original_single_query_batch_limitation(self):
        model, query, references, configs = self.model_and_tokens("SDD", 4, batch=2)
        with torch.no_grad(), self.assertRaises(RuntimeError):
            independent_maps(model, query, references, configs["seg"], 7)
        with self.assertRaisesRegex(ValueError, "batch_size=1"):
            dictas_shared_maps(model, query, references, configs, 7)

    def test_one_lookup_per_unique_layer_scale_and_modes_keep_scale_order(self):
        model, query, references, configs = self.model_and_tokens("SDD", 2)
        configs["seg"].scale_list = [3, 1]
        with patch.object(model, "Lookup", wraps=model.Lookup) as lookup:
            actual, stats = dictas_shared_maps(model, query, references, configs, 5)
        self.assertEqual(lookup.call_count, 8)
        self.assertEqual(stats, dict(lookup_calls=8, independent_lookup_calls=12, reused_lookup_calls=4))
        with torch.no_grad():
            expected = independent_maps(model, query, references, configs["seg"], 5)
        torch.testing.assert_close(actual["seg"], expected, rtol=0, atol=0)

    def test_reject_training_model_and_incompatible_mode_inputs(self):
        model, query, references, configs = self.model_and_tokens("SDD")
        model.train()
        with self.assertRaisesRegex(ValueError, "eval"):
            dictas_shared_maps(model, query, references, configs, 5)
        model.eval()
        configs["cls"].features_list = [6, 12]
        with self.assertRaisesRegex(ValueError, "same selected"):
            dictas_shared_maps(model, query, references, configs, 5)

    def test_mode_settings_are_isolated_and_match_official_defaults(self):
        for dataset in ("visa", "BTAD", "MPDD", "SDD", "DTD", "part_glass", "mvtec"):
            base = base_args(dataset)
            base.scale_list = [1]  # Mimic a caller previously modified by cls.
            before = deepcopy(vars(base))
            for segmentation in (False, True):
                actual = mode_args(base, segmentation)
                expected = base_args(dataset)
                expected.TEST_For_BESTSEGMENTATION = segmentation
                features = BESTSEGMENTATION(expected, [""])
                self.assertEqual(actual.features_list, features)
                self.assertEqual(actual.scale_list, expected.scale_list)
                self.assertEqual(actual.sigm, expected.sigm)
                actual.scale_list.append(7)
            self.assertEqual(vars(base), before)
        with self.assertRaisesRegex(ValueError, "1/2/4"):
            mode_args(base_args("mvtec", 8), True, "screw")


if __name__ == "__main__":
    unittest.main()
