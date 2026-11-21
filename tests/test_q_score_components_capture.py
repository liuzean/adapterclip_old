"""CPU tests for observation of the existing frozen O15 score computation."""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'models_test'))
from q_score_components_capture import ComponentCapture, COMPONENT_FIELDS


def fake_path(*, keyword_calls=False, include_p_path=False):
    """Three distinct native paths expose capture of the wrong donor branch."""
    import torch
    original_pq, candidate_pq, p_pq = object(), object(), object()
    calls = {'infer': 0, 'route': 0, 'predict': 0}

    def infer_batch(config, features, patches, prompt_features, prompt_patches,
                    textual, visual, pq, learned_text, paths):
        calls['infer'] += 1
        if pq is candidate_pq:
            branch = dict(VA=torch.tensor([.70, .60]), TA=torch.tensor([.50, .40]),
                          PQA=torch.tensor([.90, .80]))
            maximum = torch.tensor([.30, .20])
        elif pq is p_pq:
            branch = {name: torch.tensor([.95, .85]) for name in ('VA', 'TA', 'PQA')}
            maximum = torch.tensor([.99, .98])
        else:
            branch = {name: torch.tensor([.05, .15]) for name in ('VA', 'TA', 'PQA')}
            maximum = torch.tensor([.10, .20])
        native = torch.stack(list(branch.values())).mean(0)
        maps = {'baseline': torch.zeros(2, 2, 2)}
        return ({'baseline': torch.ones(2, 2, 2)}, maps,
                {'baseline': native / 2}, {'baseline': maximum / 2},
                branch, native, {'ALIGN': maps['baseline'], 'maximum': maximum})

    def route_outputs(old, maps, scores, fixed, extra, global_logits, local_logits, sigma):
        calls['route'] += 1
        maximum = extra['maximum']
        se = 2 * fixed * maximum / (fixed + maximum)
        return old, maps, {'G0_L1': se}, dict(G0=fixed, G1=fixed + .1,
                                            L0_Max=maximum / 2, L1_Max=maximum)

    inference = SimpleNamespace(infer_batch=infer_batch)
    routing = SimpleNamespace(route_outputs=route_outputs)

    class Donor:
        def __init__(self):
            self.candidate_pq = candidate_pq
            self.last_result = None
            self.raise_after_routing = False
            self.tamper_score = False
            self.skip_candidate = False

        def predict(self, features, patches, pf, pp, paths):
            calls['predict'] += 1
            outcomes = []
            pqs = [original_pq, original_pq]
            if include_p_path:
                pqs.append(p_pq)
            if not self.skip_candidate:
                pqs.append(candidate_pq)
            for pq in pqs:
                arguments = dict(config=None, features=features, patches=patches,
                    prompt_features=pf, prompt_patches=pp, textual=None, visual=None,
                    pq=pq, learned_text=None, paths=paths)
                if keyword_calls:
                    result = inference.infer_batch(**arguments)
                else:
                    result = inference.infer_batch(*arguments.values())
                raw, maps, scores, _, _, native, extra = result
                route_args = dict(old=raw, maps=maps, scores=scores, fixed=native,
                    extra=extra, global_logits=None, local_logits=None, sigma=4)
                route = (routing.route_outputs(**route_args) if keyword_calls
                         else routing.route_outputs(*route_args.values()))
                outcomes.append((route, native))
            if self.raise_after_routing:
                raise RuntimeError('Fake donor stopped after real routing.')
            route, native = outcomes[-1]
            final = .75 * route[2]['G0_L1'] + .25 * native
            if self.tamper_score:
                final = final + .05
            self.last_result = (dict(K_dual=torch.zeros(2, 2, 2),
                                     O_full=torch.ones(2, 2, 2)),
                                dict(K_dual=torch.tensor([.1, .2]), O_full=final))
            return self.last_result

    donor = Donor()
    arguments = (torch.zeros(2, 4), [torch.ones(2, 3, 4)],
                 torch.zeros(2, 1, 4), [torch.ones(2, 1, 3, 4)],
                 [r'E:\test\one.png', r'E:\test\two.png'])
    return donor, inference, routing, arguments, calls


class ComponentCaptureTests(unittest.TestCase):
    def test_import_is_standard_library_only(self):
        code = ("import sys;sys.path.insert(0,'models_test');"
                "import q_score_components_capture;"
                "assert 'torch' not in sys.modules;assert 'numpy' not in sys.modules;"
                "assert 'fusion_ablation' not in sys.modules")
        result = subprocess.run([sys.executable, '-B', '-c', code], cwd=ROOT,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_observes_candidate_only_and_preserves_original_result_identity(self):
        donor, inference, routing, args, calls = fake_path()
        before = inference.infer_batch, routing.route_outputs
        with ComponentCapture(donor, infer_module=inference, route_module=routing) as capture:
            actual = capture.predict(*args)
            self.assertIs(actual, donor.last_result)
            self.assertIs(actual[0], donor.last_result[0])
            self.assertIs(actual[1], donor.last_result[1])
            rows = capture.take()
            self.assertEqual(len(rows), 2)
            self.assertEqual(calls, dict(infer=3, route=3, predict=1))
            self.assertEqual(rows[0]['Image Path'], args[-1][0])
            for field in COMPONENT_FIELDS:
                self.assertIn(field, rows[0])
            self.assertAlmostEqual(rows[0]['G_VA'], .7, places=6)
            self.assertAlmostEqual(rows[0]['G_TA'], .5, places=6)
            self.assertAlmostEqual(rows[0]['G_PQA'], .9, places=6)
            self.assertAlmostEqual(rows[0]['G0'], .7, places=6)
            self.assertAlmostEqual(rows[0]['L25_Max'], .3, places=6)
            self.assertAlmostEqual(rows[0]['SE25'], .42, places=6)
            self.assertAlmostEqual(rows[0]['Q_final'], .49, places=6)
            self.assertTrue(all(row['Q_ReconstructionPassed'] for row in rows))
            self.assertEqual(capture.take(), [])
        self.assertIs(inference.infer_batch, before[0])
        self.assertIs(routing.route_outputs, before[1])

    def test_keyword_calls_and_extra_P_inference_are_not_misidentified(self):
        donor, inference, routing, args, calls = fake_path(keyword_calls=True, include_p_path=True)
        with ComponentCapture(donor, infer_module=inference, route_module=routing) as capture:
            capture.predict(*args)
            rows = capture.take()
        self.assertEqual(calls, dict(infer=4, route=4, predict=1))
        self.assertAlmostEqual(rows[0]['G0'], .7, places=6)
        self.assertAlmostEqual(rows[0]['L25_Max'], .3, places=6)
        self.assertEqual(len(rows), 2)

    def test_tensors_and_random_state_are_not_mutated_by_observation(self):
        import torch
        donor, inference, routing, args, _ = fake_path()
        tensors = [args[0], args[1][0], args[2], args[3][0]]
        copies = [value.clone() for value in tensors]
        versions = [value._version for value in tensors]
        rng = torch.get_rng_state().clone()
        with ComponentCapture(donor, infer_module=inference, route_module=routing) as capture:
            capture.predict(*args)
            capture.take()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(versions, [value._version for value in tensors])
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(tensors, copies)))

    def test_metadata_merge_checks_identity_and_retains_truth_and_raw_values(self):
        donor, inference, routing, args, _ = fake_path()
        metadata = [dict(Category='product', Label=i, Dataset='BTAD', Shot=2, Seed=10,
                         **{'Image Path': path.replace('\\', '/')})
                    for i, path in enumerate(args[-1])]
        with ComponentCapture(donor, infer_module=inference, route_module=routing) as capture:
            capture.predict(*args)
            with self.assertRaisesRegex(ValueError, 'count'):
                capture.take(metadata[:1])
            wrong = [dict(metadata[1]), dict(metadata[0])]
            with self.assertRaisesRegex(ValueError, 'identity/order'):
                capture.take(wrong)
            collision = [dict(row, G0=0.0) for row in metadata]
            with self.assertRaisesRegex(ValueError, 'overwrite'):
                capture.take(collision)
            merged = capture.take(metadata)
            self.assertEqual([row['Label'] for row in merged], [0, 1])
            self.assertEqual([row['Shot'] for row in merged], [2, 2])
            self.assertAlmostEqual(merged[0]['G0'], .7, places=6)

    def test_context_restores_functions_on_prediction_exception(self):
        donor, inference, routing, args, _ = fake_path()
        donor.raise_after_routing = True
        original = inference.infer_batch, routing.route_outputs
        capture = ComponentCapture(donor, infer_module=inference, route_module=routing)
        with self.assertRaisesRegex(RuntimeError, 'stopped'):
            with capture:
                capture.predict(*args)
        self.assertIs(inference.infer_batch, original[0])
        self.assertIs(routing.route_outputs, original[1])
        self.assertEqual(capture.take(), [])

    def test_wrong_final_score_fails_instead_of_reporting_reconstructed_as_actual(self):
        donor, inference, routing, args, _ = fake_path()
        donor.tamper_score = True
        with ComponentCapture(donor, infer_module=inference, route_module=routing) as capture:
            with self.assertRaisesRegex(ValueError, 'Actual Q image score differs'):
                capture.predict(*args)
            self.assertEqual(capture.take(), [])

    def test_missing_candidate_path_is_a_failure(self):
        donor, inference, routing, args, _ = fake_path()
        donor.skip_candidate = True
        with ComponentCapture(donor, infer_module=inference, route_module=routing) as capture:
            with self.assertRaisesRegex(ValueError, 'was not observed'):
                capture.predict(*args)

    def test_empty_or_outside_context_calls_do_not_start_donor(self):
        donor, inference, routing, args, calls = fake_path()
        capture = ComponentCapture(donor, infer_module=inference, route_module=routing)
        with self.assertRaisesRegex(RuntimeError, 'context manager'):
            capture.predict(*args)
        with capture:
            with self.assertRaisesRegex(ValueError, 'empty'):
                capture.predict(*args[:-1], [])
        self.assertEqual(calls['predict'], 0)


if __name__ == '__main__':
    unittest.main()
