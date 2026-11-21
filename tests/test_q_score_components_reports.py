"""CPU contracts for fixed-Q component metrics and image-rank attribution."""
import copy
import math
from pathlib import Path
import subprocess
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'models_test'))
from q_score_components_reports import analyze_scores, DEFAULT_COMPONENTS


def rows(category='sample', labels=(0,0,1,1)):
    values=dict(G0=(.5,.1,.5,.9),L25_Max=(.2,.2,.8,.8),
                SE25=(.8,.2,.7,.7),Q_final=(.2,.8,.7,.7))
    return [dict(Dataset='BTAD',Shot=1,Seed=10,Category=category,
                 **{'Image Path':f'E:/data/{category}/{"good" if not label else "miss"}/{i}.png'},
                 Label=label,**{name:values[name][i] for name in DEFAULT_COMPONENTS})
            for i,label in enumerate(labels)]


class ComponentReportTests(unittest.TestCase):
    def test_import_is_model_and_numeric_dependency_free(self):
        script="import sys;sys.path.insert(0,'models_test');import q_score_components_reports;assert not any(name in sys.modules for name in ('torch','numpy','sklearn'))"
        run=subprocess.run([sys.executable,'-B','-c',script],cwd=ROOT,text=True,capture_output=True)
        self.assertEqual(run.returncode,0,run.stderr)

    def test_all_metrics_match_common_evaluator_without_selecting_a_winner(self):
        from pqa_common_metrics import binary_metrics
        source=rows();before=copy.deepcopy(source);result=analyze_scores(source)
        self.assertEqual(source,before)
        self.assertEqual(set(result),{'components_metrics','macro','decisions','ranking_cases','component_attribution','subtype_metrics'})
        self.assertEqual(len(result['components_metrics']),4)
        self.assertEqual(len(result['decisions']),16)
        self.assertEqual(len(result['ranking_cases']),16)
        self.assertEqual(len(result['component_attribution']),3)
        for metric in result['components_metrics']:
            expected=binary_metrics([r['Label'] for r in source],[r[metric['Component']] for r in source])
            self.assertEqual([metric[f] for f in ('I-AUROC','I-AP','I-F1max')],expected)
            self.assertFalse(metric['ErrorRatesUsedForRetention'])
            self.assertNotIn('Retain',metric)
            self.assertNotIn('Winner',metric)

    def test_tied_pairs_and_two_image_axes_explain_the_auc_delta(self):
        result=analyze_scores(rows())
        pair=next(r for r in result['component_attribution'] if r['Component']=='G0')
        self.assertEqual(pair['TotalPairs'],4)
        self.assertEqual(pair['ComponentErrorPairWeight'],.5)
        self.assertEqual(pair['QErrorPairWeight'],2.)
        self.assertEqual(pair['QNewErrorPairWeight'],2.)
        self.assertEqual(pair['QRepairedPairWeight'],.5)
        self.assertAlmostEqual(pair['ComponentMinusQAUROCPP'],37.5)
        for axis in ('normal','anomaly'):
            selected=[r for r in result['ranking_cases'] if r['Component']=='G0' and r['DecompositionAxis']==axis]
            self.assertAlmostEqual(sum(r['ComponentMinusQAUROCContributionPP'] for r in selected),37.5)
        # Each axis already decomposes every pair; summing axes double-counts.
        self.assertTrue(all('never add both' in r['Note'] for r in result['ranking_cases']))

    def test_product_macro_average_is_not_image_pooling_or_mean_threshold(self):
        first=rows('small')
        second=[]
        for i,label in enumerate([0]*9+[1]):
            second.append(dict(Dataset='BTAD',Shot=1,Seed=10,Category='large',
                **{'Image Path':f'E:/data/large/{"good" if not label else "bad"}/{i}.png'},Label=label,
                G0=.3,L25_Max=.3,SE25=.3,Q_final=.3))
        result=analyze_scores(first+second)
        products=[r for r in result['components_metrics'] if r['Component']=='Q_final']
        avg=next(r for r in result['macro'] if r['Component']=='Q_final')
        for field in ('I-AUROC','I-AP','I-F1max','FPR','FNR','WeightedError'):
            self.assertAlmostEqual(avg[field],sum(r[field] for r in products)/2)
        self.assertEqual(avg['Threshold'],'')
        for field in ('TN','FP','FN','TP','NormalCount','AnomalyCount'):self.assertEqual(avg[field],'')
        self.assertEqual(avg['Category'],'Mean')

    def test_subtype_rows_keep_whole_product_threshold_and_original_scores(self):
        source=rows();source[2]['Image Path']='E:/data/sample/dusty/2.png'
        source[0]['Q_final']=.12345678912345678
        result=analyze_scores(source)
        products={r['Component']:r for r in result['components_metrics']}
        for r in result['subtype_metrics']:
            self.assertEqual(r['Threshold'],products[r['Component']]['Threshold'])
            self.assertEqual(r['NormalCount'],2)
            self.assertEqual(r['AnomalyCount'],1)
        decisions=[r for r in result['decisions'] if r['Component']=='Q_final']
        self.assertEqual(decisions[0]['Score'],source[0]['Q_final'])
        self.assertEqual(decisions[0]['Q_final'],source[0]['Q_final'])
        self.assertEqual({r['Subtype'] for r in result['subtype_metrics']},{'dusty','miss'})

    def test_supports_extra_fixed_components_without_search(self):
        source=rows()
        for r in source:r['VA']=r['G0']
        result=analyze_scores(source,(*DEFAULT_COMPONENTS,'VA'))
        self.assertEqual(len(result['components_metrics']),5)
        self.assertEqual(len(result['component_attribution']),4)
        self.assertEqual({r['Component'] for r in result['macro']},set((*DEFAULT_COMPONENTS,'VA')))

    def test_rejects_mixed_scopes_invalid_data_and_undefined_products(self):
        cases=[]
        data=rows();data[0]['Shot']=2;cases.append(data)
        data=rows();data[0]['G0']=math.nan;cases.append(data)
        data=rows();data[0]['Label']=.5;cases.append(data)
        data=rows();data[0]['Category']='Mean';cases.append(data)
        data=rows();data[0].pop('Seed');cases.append(data)
        data=rows();cases.append(data+[dict(data[0])])
        cases.append(rows(labels=(0,0,0,0)))
        for data in cases:
            with self.subTest(data=data):
                with self.assertRaises(ValueError):analyze_scores(data)
        for fields in [(),('G0','G0','Q_final'),('G0',)]:
            with self.subTest(fields=fields):
                with self.assertRaises(ValueError):analyze_scores(rows(),fields)


if __name__=='__main__':unittest.main()
