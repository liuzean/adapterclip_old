"""Contracts that prevent incomplete or mismatched six-metric paper tables."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('prepare_q_paper_comparison', ROOT / 'models_test/prepare_q_paper_comparison.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class PaperComparisonTests(unittest.TestCase):
    def a_fixture(self):
        """A complete single-job fixture; tests patch the declared grid itself."""
        parent = ROOT / 'results/prepare_q_paper_comparison_development/unit_temp'
        parent.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        run = directory / 'A_seed10'
        folder = run / 'Visa/1shot_seed10'
        folder.mkdir(parents=True)
        checkpoint, pretrained = directory / 'original_A.pth', directory / 'CLIP.pt'
        checkpoint.write_bytes(b'original A three adapter checkpoint')
        pretrained.write_bytes(b'OpenAI CLIP pretrained')
        options = dict(dataset='visa', test_data_path=str(directory / 'Visa'),
            pretrained_model=str(pretrained), checkpoint_path=str(checkpoint),
            features_list=[6,12,18,24],batch_size=8,image_size=518,n_ctx=12,
            seed=10,sigma=4,k_shots=1,visual_learner=True,textual_learner=True,
            pq_learner=True,pq_context=True,fusion_type='average_mean',vl_reduction=4,pq_mid_dim=128)
        references = [dict(Category='product', **{'Image Path':str(directory/'normal_reference.png')})]
        scores = [dict(Category='product', **{'Image Path':str(directory/f'query{label}.png')},
                       Label=label,Score=.1 if not label else .9) for label in (0,1)]
        manifest = [dict(Category=r['Category'], **{'Image Path':r['Image Path']},
                         **{'Sample Type':'Anomaly' if r['Label'] else 'Normal'}) for r in scores]
        common = [dict(Category=c,Condition='original_A',**{field:90. for field in MODULE.FIELDS})
                  for c in ('product','Mean')]
        native = [{k:v for k,v in row.items() if k!='Condition'} for row in common]
        checks = [dict(Category=c,Metric=field,DeltaPP=0.,Passed=True)
                  for c in ('product','Mean') for field in MODULE.FIELDS]
        protocol = dict(format='adaptclip-dictas-common-evaluation-v1',
            dataset_root=options['test_data_path'],metadata=str(directory/'Visa/meta.json'),
            evaluation_size=518,metric_scale='0-100',conditions=['original_A'],
            localization='complete map',ground_truth='original metadata mask',
            AUROC='roc_auc_score',AP='sklearn.metrics.average_precision_score',
            F1max='max F1',pixel_aggregation='pool category pixels',sample_count=2,same_inference=True)
        for name,rows in (('references.csv',references),('sample_manifest.csv',manifest),
            ('image_scores.csv',scores),('common_metrics.csv',common),('six_metrics.csv',native),
            ('six_metric_checks.csv',checks),('image_decisions.csv',scores),
            ('fpr_fnr_by_product.csv',[dict(Category='product',FPR=0.,FNR=0.)])):
            MODULE.write_csv(folder/name,rows)
        def dump(path,value):path.write_text(json.dumps(value),encoding='utf-8')
        dump(folder/'experiment_config.json',options)
        dump(folder/'common_evaluation.json',protocol)
        artifacts = {path.name:MODULE.digest(path) for path in folder.iterdir()}
        dump(folder/'run_status.json',dict(complete=True,six_metric_parity_passed=True,
            common_evaluation_passed=True,queries=2,artifact_sha256=artifacts))
        for name in ('six_metrics.csv','six_metric_checks.csv','fpr_fnr_by_product.csv',
                     'common_metrics.csv','image_scores.csv'):
            MODULE.write_csv(run/name,[dict(marker='summary artifact')])
        for name in ('diagnostic_protocol.json','evaluation_protocols.json'):
            dump(run/name,dict(marker='summary protocol'))
        hashes = {str(path):MODULE.digest(path) for path in (checkpoint,pretrained)}
        plan = dict(format='original-A-independent-weighted-error-v2',seed=10,
            jobs={'Visa/1':dict(options=options)},input_sha256=hashes)
        dump(run/'campaign_config.json',plan)
        summaries = {path.name:MODULE.digest(path) for path in run.iterdir() if path.is_file()
                     and path.name!='campaign_config.json'}
        state = dict(complete=True,completed_jobs=['Visa/1'],job_results={'Visa/1':str(folder)},
                     summary_sha256=summaries)
        dump(run/'run_status.json',state)
        def checked(path,expected=None):
            actual = MODULE.digest(path)
            if expected is not None and actual!=expected:raise ValueError('Saved artifact fingerprint differs')
        return run,plan,state,options,references,scores,protocol,checked

    def test_valid_metrics_allow_roundoff_without_clipping(self):
        row = {f: 100.00000000000003 for f in MODULE.FIELDS}
        self.assertTrue(MODULE.valid_metrics(row))
        self.assertEqual(row['I-AP'], 100.00000000000003)
        row['I-AP'] = 100.01
        self.assertFalse(MODULE.valid_metrics(row))
        row['I-AP'] = float('nan')
        self.assertFalse(MODULE.valid_metrics(row))

    def test_missing_dataset_never_produces_six_dataset_average(self):
        rows = [dict(Method='Q', Dataset=d, Shot=s, Category='Mean',
                     **{f: 90.0 for f in MODULE.FIELDS})
                for d in MODULE.DATASETS for s in MODULE.SHOTS]
        MODULE.comparisons(rows)
        with self.assertRaises(ValueError):
            MODULE.comparisons(rows[:-1])

    def test_query_labels_are_part_of_identity(self):
        row = {'Category': '01', 'Image Path': str(ROOT / 'sample.png'), 'Label': '0'}
        normal = MODULE.query_identity([row], 'BTAD')
        abnormal = MODULE.query_identity([dict(row, Label='1')], 'BTAD')
        self.assertNotEqual(normal, abnormal)
        with self.assertRaises(ValueError):
            MODULE.query_identity([row, row], 'BTAD')

    def test_reference_aliases_keep_within_product_order(self):
        rows = [dict(Category='metal1', **{'Image Path': str(ROOT / name)})
                for name in ('a.png', 'b.png')]
        raw = [dict(row, Category='01') for row in rows]
        self.assertEqual(MODULE.reference_identity(rows, 'BTAD'),
                         MODULE.reference_identity(raw, 'BTAD'))
        self.assertNotEqual(MODULE.reference_identity(rows, 'BTAD'),
                            MODULE.reference_identity(list(reversed(raw)), 'BTAD'))

    def test_A_complete_campaign_and_round_join_actual_common_metrics(self):
        run,plan,state,options,refs,scores,protocol,checked = self.a_fixture()
        with patch.object(MODULE,'DATASETS',('Visa',)),patch.object(MODULE,'SHOTS',(1,)):
            loaded = MODULE.checked_a_campaign(run,checked)
        self.assertEqual(loaded,(run,plan,state))
        rows,audit = MODULE.checked_a_round(run,plan,state,'Visa/1',options,
            dict(input_sha256=plan['input_sha256']),MODULE.reference_identity(refs,'Visa'),
            MODULE.query_identity(scores,'Visa'),protocol,('product','Mean'),checked)
        self.assertEqual({row['Method'] for row in rows},{'original_A'})
        self.assertEqual({row['Category'] for row in rows},{'product','Mean'})
        self.assertTrue(audit['SameCommonEvaluator'])
        self.assertEqual(rows[-1]['I-AP'],90.)

    def test_A_incomplete_or_old_campaign_cannot_enter_complete_paper_table(self):
        run,plan,state,_,_,_,_,checked = self.a_fixture()
        for change in (dict(complete=False),dict(completed_jobs=[])):
            (run/'run_status.json').write_text(json.dumps(dict(state,**change)),encoding='utf-8')
            with patch.object(MODULE,'DATASETS',('Visa',)),patch.object(MODULE,'SHOTS',(1,)):
                with self.assertRaisesRegex(ValueError,'incomplete'):
                    MODULE.checked_a_campaign(run,checked)
        (run/'run_status.json').write_text(json.dumps(state),encoding='utf-8')
        (run/'campaign_config.json').write_text(json.dumps(dict(plan,format='v1')),encoding='utf-8')
        with patch.object(MODULE,'DATASETS',('Visa',)),patch.object(MODULE,'SHOTS',(1,)):
            with self.assertRaisesRegex(ValueError,'old protocol'):MODULE.checked_a_campaign(run,checked)

    def test_A_common_requires_identical_ground_truth_protocol_queries_and_weights(self):
        run,plan,state,options,refs,scores,protocol,checked = self.a_fixture()
        args=(run,plan,state,'Visa/1',options,dict(input_sha256=plan['input_sha256']),
              MODULE.reference_identity(refs,'Visa'),MODULE.query_identity(scores,'Visa'),
              protocol,('product','Mean'),checked)
        changed=list(args);changed[5]=dict(input_sha256={key:'wrong' for key in plan['input_sha256']})
        with self.assertRaisesRegex(ValueError,'weights differ'):MODULE.checked_a_round(*changed)
        changed=list(args);changed[7]=MODULE.query_identity([dict(row,Label=1-int(row['Label'])) for row in scores],'Visa')
        with self.assertRaisesRegex(ValueError,'labels differ'):MODULE.checked_a_round(*changed)
        changed=list(args);changed[8]=dict(protocol,AP='historical PR curve integral')
        with self.assertRaisesRegex(ValueError,'protocol differs'):MODULE.checked_a_round(*changed)

    def test_A_tampered_saved_raw_scores_are_rejected_by_artifact_hash(self):
        run,plan,state,options,refs,scores,protocol,checked = self.a_fixture()
        folder=Path(state['job_results']['Visa/1'])
        MODULE.write_csv(folder/'image_scores.csv',[dict(row,Score=.123) for row in scores])
        with self.assertRaisesRegex(ValueError,'fingerprint differs'):
            MODULE.checked_a_round(run,plan,state,'Visa/1',options,dict(input_sha256=plan['input_sha256']),
                MODULE.reference_identity(refs,'Visa'),MODULE.query_identity(scores,'Visa'),protocol,
                ('product','Mean'),checked)

    def test_A_common_result_is_an_explicit_Q_comparator_in_all_18_conditions(self):
        rows=[dict(Method=method,Dataset=d,Shot=s,Category='Mean',
                   **{f:value for f in MODULE.FIELDS})
              for method,value in (('Q',91.),('original_A',90.))
              for d in MODULE.DATASETS for s in MODULE.SHOTS]
        _,_,gaps,summaries=MODULE.comparisons(rows)
        self.assertEqual(len(gaps),18)
        self.assertEqual({r['Comparator'] for r in summaries},{'original_A'})
        self.assertTrue(all(row['SixMetricAverageDeltaPP']==1. for row in summaries))


if __name__ == '__main__':
    unittest.main()
