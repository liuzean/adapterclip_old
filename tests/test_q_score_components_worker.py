"""CPU integration of the real Q diagnostic worker and both metric protocols.

Only model loading/feature providers are synthetic. The historical baseline,
actual Q router, capture, category evaluation, reports, and artifact checks run.
"""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'models_test'), str(ROOT / 'tests')]

from test_q_score_components_capture import fake_path


class ComponentWorkerTests(unittest.TestCase):
    def test_real_worker_preserves_Q_and_writes_verified_complete_round(self):
        import numpy as np
        import torch
        from PIL import Image
        import h_inference
        import pqa_training_routes_test as evaluation
        import q_score_components as entry
        import q_score_components_capture as capture_module
        from fusion_ablation_utils import read_csv, read_json, write_csv
        from pqa_cra_p_dual_output import PredictionRouter
        from pqa_cra_p_dual_utils import ALIASES, CONDITIONS
        from q_score_components_capture import ComponentCapture
        from q_score_components_utils import ROUND_FILES, ROUND_FLAGS, verified_round
        from rma_utils import digest

        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder).resolve()
            data, history = base / 'dataset', base / 'history'
            data.mkdir(); history.mkdir()
            relative = ['product/test/good/n.png', 'product/test/defect/a.png']
            mask_path = data / 'product/ground_truth/defect/a.png'
            mask_path.parent.mkdir(parents=True)
            mask = np.asarray([[0, 255], [0, 0]], dtype=np.uint8)
            Image.fromarray(mask).save(mask_path)
            paths = []
            records = []
            manifest = []
            for index, name in enumerate(relative):
                image = data / name
                image.parent.mkdir(parents=True, exist_ok=True)
                Image.new('RGB', (2, 2)).save(image)
                paths.append(str(image))
                records.append(dict(cls_name='product', anomaly=index, img_path=name,
                    mask_path='product/ground_truth/defect/a.png' if index else ''))
                manifest.append(dict(Category='product', **{'Image Path': str(image),
                    'Sample Type': 'Anomaly' if index else 'Normal'}))
            (data / 'meta.json').write_text(json.dumps(dict(test=dict(product=records))), encoding='utf-8')
            references = [dict(Category='product', **{'Image Path': paths[0]})]
            write_csv(history / 'references.csv', list(references[0]), references)
            write_csv(history / 'sample_manifest.csv', list(manifest[0]), manifest)

            donor, inference, routing, _, calls = fake_path()
            base_predict = donor.predict
            def predict_donor(*arguments):
                _, scores = base_predict(*arguments)
                # Real historical F1max also needs nonconstant map thresholds.
                maps = dict(K_dual=torch.tensor([[[.1, .2], [.1, .1]],
                                                 [[.3, .7], [.3, .3]]]),
                            O_full=torch.tensor([[[.15, .25], [.15, .15]],
                                                 [[.35, .75], [.35, .35]]]))
                donor.last_result = maps, scores
                return donor.last_result
            donor.predict = predict_donor
            state_tensor = torch.tensor([1.])
            closed = []
            donor.set_training = lambda enabled: None
            donor.candidate_state = lambda: dict(weight=state_tensor)
            donor.check_integrity = lambda: None
            donor.close = lambda: closed.append('donor')

            class Engine:
                def set_training(self, enabled):
                    pass

                def candidate_state(self):
                    return dict(weight=state_tensor)

                def check_integrity(self):
                    pass

                def close(self):
                    closed.append('engine')

                def predict(self, features, patches, pf, pp, image_paths):
                    # P inference runs while the observer context is installed,
                    # but outside observer.predict; it must not add O rows.
                    result = inference.infer_batch(None, features, patches, pf, pp,
                        None, None, object(), None, image_paths)
                    raw, maps, scores, _, _, native, extra = result
                    routing.route_outputs(raw, maps, scores, native, extra, None, None, 4)
                    return torch.tensor([[[.1, .1], [.1, .1]],
                                         [[.2, .8], [.2, .2]]]), torch.tensor([.2, .8])

            engine = Engine()
            encoded = []

            class Encoder:
                def encode_image(self, images, levels, DPAM_layer):
                    encoded.append(len(images))
                    return torch.zeros(2, 4), [torch.ones(2, 3, 4)]

            config = SimpleNamespace(test_data_path=str(data), image_size=2,
                                     features_list=[6, 12, 18, 24])
            state = SimpleNamespace(device='cpu', config=config, model=Encoder(),
                memory=({'product': torch.zeros(1, 4)},
                        {'product': [torch.ones(1, 3, 4)]}),
                loader=[dict(img=torch.zeros(2, 3, 2, 2),
                    img_mask=torch.tensor(np.stack([np.zeros((2, 2)), mask > 0]))[:, None],
                    anomaly=torch.tensor([0, 1]), cls_name=['product', 'product'], img_path=paths)])
            p_history = [dict(Category='product', Label=index, **{'Image Path': name},
                              route_full=float(score), route_dual=float(score))
                         for index, (name, score) in enumerate(zip(paths, torch.tensor([.2, .8])))]
            with patch.object(evaluation, 'cleanup', lambda: None):
                historical_router = PredictionRouter(engine, donor, p_history, manifest)
                evaluation._evaluate(state, state.loader, history, manifest,
                    historical_router, CONDITIONS, aliases=ALIASES, common_evaluation=True)
            source_hashes = {name: digest(history / name) for name in
                ('references.csv', 'sample_manifest.csv', 'metrics_combined.csv',
                 'common_metrics.csv', 'image_scores.csv')}
            original_functions = inference.infer_batch, routing.route_outputs
            session = base / 'session'
            output = session / 'BTAD' / '1shot_seed10'
            inputs = dict(history=history, manifest=manifest, config=dict(seed=10))
            key = 'BTAD/1'
            job = dict(q_folder=str(history), queries=2, dataset='BTAD', shot=1)
            source = dict(reference_run='unused', dual_run='unused', p_weight={},
                donor_weight={}, source_plans=dict(p={}),
                jobs={key: dict(p_folder=str(history))})
            plan = dict(jobs={key: job}, source_q_plan=source, num_workers=0)
            args = SimpleNamespace(_dataset='BTAD', _shot=1, _output=str(output))
            observer_factory = lambda value: ComponentCapture(value,
                infer_module=inference, route_module=routing)
            with ExitStack() as stack:
                stack.enter_context(patch.object(entry, 'verify_plan', lambda plan: None))
                stack.enter_context(patch.object(entry, 'target_inputs',
                    lambda *args: (inputs, None, None, None, None)))
                stack.enter_context(patch.object(entry, 'cleanup', lambda: None))
                stack.enter_context(patch.object(evaluation, 'cleanup', lambda: None))
                stack.enter_context(patch.object(h_inference, 'load_model', lambda *args: state))
                stack.enter_context(patch.object(evaluation, '_load_candidate', lambda *args: engine))
                stack.enter_context(patch.object(evaluation, '_load_reference_donor', lambda *args: donor))
                stack.enter_context(patch.object(capture_module, 'ComponentCapture', observer_factory))
                entry.worker(args, session, plan)

            status = read_json(output / 'run_status.json')
            self.assertTrue(status['complete'])
            self.assertTrue(all(status[name] for name in ROUND_FLAGS))
            self.assertEqual(status['processed_queries'], 2)
            self.assertEqual(set(status['artifact_sha256']), set(ROUND_FILES))
            verified_round(output, job)
            components = read_csv(output / 'score_components.csv')
            self.assertEqual(len(components), 2)
            self.assertAlmostEqual(float(components[0]['G0']), .7, places=6)
            self.assertAlmostEqual(float(components[0]['Q_final']), .49, places=6)
            self.assertEqual([int(row['Label']) for row in components], [0, 1])
            self.assertTrue(all(row['Passed'] == 'True' for row in
                read_csv(output / 'component_metric_parity_checks.csv')))
            self.assertTrue(all(abs(float(row['DeltaPP'])) < 1e-9 for row in
                read_csv(output / 'six_metric_checks.csv')))
            self.assertTrue(read_csv(output / 'fpr_fnr_by_product.csv'))
            self.assertEqual(encoded, [2, 2])  # One encoding per query batch per run.
            self.assertEqual(calls['predict'], 2)  # One donor call, no diagnostic rerun.
            self.assertEqual(calls['infer'], 8)  # 3 donor paths + 1 P path, twice.
            self.assertIs(inference.infer_batch, original_functions[0])
            self.assertIs(routing.route_outputs, original_functions[1])
            self.assertEqual(sorted(closed), ['donor', 'engine'])
            for name, sha in source_hashes.items():
                self.assertEqual(digest(history / name), sha)


if __name__ == '__main__':
    unittest.main()
