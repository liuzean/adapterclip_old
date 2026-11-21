"""CPU observer parity, scheduler interruption/resume and offline error reporting."""
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'models_test'))
import baseline_error_rates as entry
from fusion_ablation_utils import read_csv,read_json
from rma_control_io import write_json


class BaselineEntryTests(unittest.TestCase):
    def setUp(self):
        parent=ROOT/'results/baseline_error_rates_development/unit_temp'
        parent.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name)

    def fixture(self):
        samples=[dict(Category=c,**{'Image Path':str(self.folder/f'{c}_{label}.png')},
                      **{'Sample Type':'Anomaly' if label else 'Normal'})
                 for c in ('p1','p2') for label in (0,1)]
        refs=[dict(Category=c,**{'Image Path':str(self.folder/f'{c}_reference.png')}) for c in ('p1','p2')]
        entry.save_rows(self.folder/'references.csv',refs)
        entry.save_rows(self.folder/'sample_manifest.csv',samples)
        return dict(dataset='Visa',shot=1,history_folder=str(self.folder),categories=['p1','p2'],queries=4),samples,refs

    def test_help_and_parent_import_are_model_free(self):
        code="import sys;sys.path.insert(0,'models_test');import baseline_error_rates;assert 'torch' not in sys.modules;baseline_error_rates.parse_args(['--help'])"
        result=subprocess.run([sys.executable,'-B','-c',code],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('--prepare_existing',result.stdout)

    def test_actual_native_evaluator_six_metrics_and_tensors_stay_unchanged(self):
        import numpy as np
        import torch
        from tools.effecient_metric import Evaluator
        job,samples,_=self.fixture()
        capture=entry.BaselineCapture(job)
        gt=torch.tensor([0,1,0,1])
        masks=torch.tensor([[[0,0],[0,0]],[[0,1],[0,0]],[[0,0],[0,0]],[[1,0],[0,0]]])
        pixels=torch.tensor([[[.1,.2],[.1,.1]],[[.2,.8],[.1,.1]],[[.2,.1],[.1,.2]],[[.9,.1],[.2,.1]]])
        results=dict(cls_names=np.array(['p1','p1','p2','p2']),
            query_paths=np.array([r['Image Path'] for r in samples]),gt_anomalys=gt,
            pr_anomalys=torch.tensor([.2,.9,.3,.8]),gt_masks=masks,pr_masks=pixels)
        before={k:v.clone() if torch.is_tensor(v) else v.copy() for k,v in results.items()}
        raw=Evaluator('cpu',list(entry.FIELDS))
        expected={c:raw.run(results,c) for c in job['categories']}
        observed=capture.evaluator_class(Evaluator)('cpu',list(entry.FIELDS))
        for c in job['categories']:
            self.assertEqual(observed.run(results,c),expected[c])
        decisions,products=entry.summarize_image_scores(capture.scores)
        self.assertEqual(products[-1]['Category'],'AVG')
        self.assertEqual(len(decisions),4)
        for k,v in results.items():
            self.assertTrue(torch.equal(v,before[k]) if torch.is_tensor(v) else np.array_equal(v,before[k]))
        job['original_A_metrics']={c:{f:expected[c][f]*100 for f in entry.FIELDS} for c in job['categories']}
        job['original_A_metrics']['Mean']={f:sum(expected[c][f]*100 for c in job['categories'])/2 for f in entry.FIELDS}
        rows,checks=entry.native_six_metrics(capture)
        self.assertEqual(rows[-1]['Category'],'Mean')
        self.assertTrue(all(r['Passed'] for r in checks))

    def test_original_module_restored_even_when_test_is_interrupted(self):
        job,_,_=self.fixture();capture=entry.BaselineCapture(job)
        class OriginalEvaluator:pass
        def dataset(*args,**kwargs):return object()
        def fail(args):raise KeyboardInterrupt()
        module=SimpleNamespace(Evaluator=OriginalEvaluator,Dataset=dataset,PromptDataset=dataset,
                               setup_seed=lambda seed:None,test=fail)
        before=(module.Evaluator,module.Dataset,module.PromptDataset)
        with self.assertRaises(KeyboardInterrupt):entry.observed_test(module,SimpleNamespace(seed=10),capture)
        self.assertEqual((module.Evaluator,module.Dataset,module.PromptDataset),before)

    def test_reference_and_query_factories_return_original_instances(self):
        job,samples,refs=self.fixture();capture=entry.BaselineCapture(job)
        prompt=SimpleNamespace(root=str(self.folder),prompt_data_all=[dict(cls_name=r['Category'],
            img_path=Path(r['Image Path']).name,anomaly=0) for r in refs])
        query=SimpleNamespace(root=str(self.folder),data_all=[dict(cls_name=r['Category'],
            img_path=Path(r['Image Path']).name,anomaly=int(r['Sample Type']=='Anomaly')) for r in samples])
        self.assertIs(capture.prompt_factory(lambda:prompt)(),prompt)
        self.assertIs(capture.query_factory(lambda:query)(),query)
        query.data_all[0]['anomaly']=1
        with self.assertRaisesRegex(ValueError,'labels differ'):capture.query_factory(lambda:query)()

    def test_native_boundary_roundoff_is_not_misclassified(self):
        job,_,_=self.fixture();capture=entry.BaselineCapture(job)
        capture.metrics=[dict(Category=c,**{f:100+1e-12 for f in entry.FIELDS}) for c in job['categories']]
        capture.scores=[{}]
        job['original_A_metrics']={c:{f:100. for f in entry.FIELDS} for c in [*job['categories'],'Mean']}
        rows,checks=entry.native_six_metrics(capture)
        self.assertTrue(all(row['Passed'] for row in checks))
        self.assertGreater(rows[0]['I-AP'],100.)

    def test_same_inference_common_AP_and_full_precision_scores_are_separate(self):
        import json
        import numpy as np
        import torch
        from PIL import Image
        from pqa_common_metrics import CommonMetrics
        from tools.effecient_metric import Evaluator
        job,samples,_=self.fixture()
        labels=torch.tensor([0,1,0,1])
        masks=torch.tensor([[[0,0],[0,0]],[[0,1],[0,0]],[[0,0],[0,0]],[[1,0],[0,0]]])
        meta={'test':{'p1':[],'p2':[]}}
        for i,row in enumerate(samples):
            image=Path(row['Image Path']);Image.new('RGB',(2,2)).save(image)
            mask=self.folder/(image.stem+'_mask.png')
            Image.fromarray((masks[i].numpy()*255).astype(np.uint8)).save(mask)
            meta['test'][row['Category']].append(dict(cls_name=row['Category'],
                anomaly=int(labels[i]),img_path=image.name,mask_path=mask.name))
        (self.folder/'meta.json').write_text(json.dumps(meta),encoding='utf-8')
        output=self.folder/'common';output.mkdir()
        common=CommonMetrics(self.folder,output,('original_A',),image_size=2)
        raw_scores=torch.tensor([.8327157,.27182818,.71234567,.31415926])
        results=dict(cls_names=np.array(['p1','p1','p2','p2']),
            query_paths=np.array([r['Image Path'] for r in samples]),
            gt_anomalys=labels,pr_anomalys=raw_scores,
            gt_masks=masks,pr_masks=torch.tensor([[[.1,.2],[.1,.1]],[[.2,.8],[.1,.1]],
                                                [[.2,.1],[.1,.2]],[[.9,.1],[.2,.1]]]))
        original_maps=results['pr_masks'].clone();original_scores=raw_scores.clone()
        raw=Evaluator('cpu',list(entry.FIELDS))
        expected={c:raw.run(results,c) for c in job['categories']}
        capture=entry.BaselineCapture(job,common=common,score_output=output/'image_scores.csv')
        observer=capture.evaluator_class(Evaluator)('cpu',list(entry.FIELDS))
        for c in job['categories']:self.assertEqual(observer.run(results,c),expected[c])
        shared=common.finish()
        self.assertEqual(common.sample_count,4)
        self.assertEqual({r['Category'] for r in shared},{'p1','p2','Mean'})
        self.assertTrue(all(r['Condition']=='original_A' for r in shared))
        saved=read_csv(output/'image_scores.csv')
        self.assertEqual(len(saved),4)
        for i,row in enumerate(saved):
            self.assertEqual(float(row['Score']),float(original_scores[i]))
            self.assertEqual(row['Image Path'],samples[i]['Image Path'])
            self.assertEqual(int(row['Label']),int(labels[i]))
        self.assertTrue(torch.equal(results['pr_masks'],original_maps))
        self.assertTrue(torch.equal(raw_scores,original_scores))
        # The new AP definition is saved separately, never silently replacing A.
        self.assertNotAlmostEqual(shared[0]['I-AP'],expected['p1']['I-AP']*100)

    def test_offline_K_Q_export_has_full_scores_macro_AVG_and_no_model_import(self):
        job,samples,_=self.fixture()
        source=[dict(Category=r['Category'],**{'Image Path':r['Image Path']},
                     Label=int(r['Sample Type']=='Anomaly'),K_dual=.8 if r['Sample Type']=='Anomaly' else .1,
                     Q=.7 if r['Sample Type']=='Anomaly' else .2) for r in samples]
        entry.save_rows(self.folder/'image_scores.csv',source)
        plan=dict(jobs={'Visa/1':job},history_run=str(self.folder),input_sha256={})
        with patch.object(entry,'verify_inputs'):
            entry.existing_error_reports(plan,self.folder/'offline')
        rows=read_csv(self.folder/'offline/fpr_fnr_by_product.csv')
        self.assertEqual(len(rows),6)
        self.assertEqual({r['Condition'] for r in rows},{'K_dual','Q'})
        self.assertTrue(all(float(r['FNR'])==0 for r in rows))

    def test_session_summary_preserves_every_full_precision_image_score(self):
        job,samples,_=self.fixture()
        folder=self.folder/'round';folder.mkdir()
        scores=[dict(Dataset='Visa',Shot=1,Seed=10,Category=r['Category'],
                     **{'Image Path':r['Image Path']},Label=int(r['Sample Type']=='Anomaly'),
                     Score=value) for r,value in zip(samples,[.123456789123,.876543219876,.212345678912,.912345678912])]
        native=[dict(Category='Mean',**{f:80. for f in entry.FIELDS})]
        common=[dict(Category='Mean',Condition='original_A',**{f:81. for f in entry.FIELDS})]
        for name,rows in [('image_scores.csv',scores),('six_metrics.csv',native),
                          ('common_metrics.csv',common),('six_metric_checks.csv',[dict(Passed=True)])]:
            entry.save_rows(folder/name,rows)
        _,products=entry.summarize_image_scores(scores)
        entry.save_rows(folder/'fpr_fnr_by_product.csv',products)
        entry.summarize(self.folder,dict(job_results={'Visa/1':str(folder)}))
        saved=read_csv(self.folder/'image_scores.csv')
        self.assertEqual(len(saved),4)
        for a,b in zip(saved,scores):
            self.assertEqual(float(a['Score']),b['Score'])
            self.assertEqual(a['Image Path'],b['Image Path'])
        self.assertEqual(float(read_csv(self.folder/'six_metrics.csv')[0]['I-AP']),80.)
        self.assertEqual(float(read_csv(self.folder/'common_metrics.csv')[0]['I-AP']),81.)

    def test_failure_stops_next_jobs_status_never_starts_model_and_resume_skips_completed(self):
        jobs={f'{dataset}/{shot}':dict(dataset=dataset,shot=shot,queries=4)
              for dataset in ('Visa','BTAD') for shot in (1,2)}
        plan=dict(jobs=jobs)
        called=[]
        result_root=self.folder/'results'
        def child(command):
            key=command[command.index('--_key')+1]
            called.append(key)
            if len(called)==2:raise RuntimeError('simulated child failure')
            out=Path(command[command.index('--_output')+1]);out.mkdir()
            for name in entry.ROUND_FILES:(out/name).write_text('test',encoding='utf-8')
            write_json(out/'run_status.json',dict(complete=True,queries=4,six_metric_parity_passed=True,
                common_evaluation_passed=True,
                artifact_sha256={n:entry.digest(out/n) for n in entry.ROUND_FILES}))
        def summary(session,state):
            for name in entry.SUMMARY_FILES:(session/name).write_text('test',encoding='utf-8')
        with patch.object(entry,'RESULT_ROOT',result_root),patch.object(entry,'preflight',return_value=plan),\
                patch.object(entry,'verify_inputs'),patch.object(entry,'run_child',side_effect=child),\
                patch.object(entry,'summarize',side_effect=summary):
            with self.assertRaisesRegex(RuntimeError,'simulated'):entry.main([])
            session=result_root/'A_seed10';state=read_json(session/'run_status.json')
            self.assertEqual(state['completed_jobs'],['Visa/1'])
            self.assertEqual(state['current'],dict(dataset='Visa',shot=2))
            entry.main(['--status',str(session)])
            self.assertEqual(called,['Visa/1','Visa/2'])
            entry.main(['--resume_from',str(session)])
        self.assertEqual(called,['Visa/1','Visa/2','Visa/2','BTAD/1','BTAD/2'])
        self.assertTrue(read_json(session/'run_status.json')['complete'])


if __name__=='__main__':unittest.main()
