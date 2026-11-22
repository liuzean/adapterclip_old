"""Model-free CLI, tolerance, original loop isolation and donor routing."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import json
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'models_test'))

class GlobalRouteContracts(unittest.TestCase):
    def test_model_free_help_and_training_loop_isolation(self):
        code="import sys;sys.path.insert(0,'models_test');import pqa_cra_joint_train as old;from cra_global_route_train import bound_loop;from cra_global_route_utils import FORMAT;m=bound_loop();assert 'torch' not in sys.modules;assert m.train.__globals__ is m.__dict__;assert m.FORMAT==FORMAT;assert old.FORMAT!=FORMAT;assert old.verify_plan is not m.verify_plan"
        result=subprocess.run([sys.executable,'-B','-X','utf8','-c',code],cwd=ROOT,capture_output=True,text=True,encoding='utf-8')
        self.assertEqual(result.returncode,0,result.stderr)
        for file in ('train_cra_global_route.py','test_cra_global_route.py','cra_global_route_pipeline.py'):
            result=subprocess.run([sys.executable,'-B','-X','utf8',str(ROOT/'models_test'/file),'--help'],cwd=ROOT,capture_output=True,text=True,encoding='utf-8')
            self.assertEqual(result.returncode,0,result.stderr);self.assertIn('--status',result.stdout)

    def test_metric_boundary_tolerance(self):
        from cra_global_route_train import select_source
        rows=[dict(Category='Mean',Condition='O_dual',Shot=s,**{f:100.+1e-12 for f in ('P-AUROC','P-AP','P-F1max')}) for s in (1,2,4)]
        self.assertGreaterEqual(select_source(rows),100.)
        for value in (100.001,float('nan')):
            rows[0]['P-AP']=value
            with self.assertRaises(ValueError):select_source(rows)
        with self.assertRaises(ValueError):select_source(rows[:1])

    def test_round_fingerprints_and_flags(self):
        from cra_global_route_utils import ROUND_FILES,FLAGS,verified_round
        from rma_control_io import write_json
        from rma_utils import digest
        root=ROOT/'results/cra_global_route_development/unit_temp';root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as name:
            folder=Path(name)
            for f in ROUND_FILES:(folder/f).write_text('fixed',encoding='utf-8')
            write_json(folder/'run_status.json',dict(**{f:True for f in FLAGS},processed_queries=2,artifact_sha256={f:digest(folder/f) for f in ROUND_FILES}))
            verified_round(folder,2);(folder/'image_scores.csv').write_text('changed',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'artifact'):verified_round(folder,2)

    def test_comparisons_keep_all_references(self):
        from cra_global_route_utils import comparisons,CONDITIONS,FIELDS
        rows=[dict(Category='sample',Condition=c,**{f:90. for f in FIELDS}) for c in CONDITIONS]
        result=comparisons(rows,[dict(Category='sample',**{f:88. for f in FIELDS})])
        self.assertEqual(len(result),8);self.assertEqual({r['Reference'] for r in result},{'O_full','O_fresh_dual','Q','original_A'})
        self.assertTrue(all(r['Net']==12 for r in result if r['Reference']=='original_A'))

    def test_router_preserves_actual_donor_tensors(self):
        import torch
        from cra_global_route_test import TargetRouter
        paths=['normal.png','defect.png'];normal=torch.tensor([.2,.8]);p_score=torch.tensor([.3,.7])
        def maps(v):return torch.full((2,2,2),v)
        class R:
            def predict(self,*args):return dict(K_dual=maps(.1),O_full=maps(.4)),dict(K_dual=normal,O_full=torch.tensor([.25,.85]))
        class O:
            def predict(self,*args):return maps(.2),normal
        class P:
            def predict(self,*args):return maps(.3),p_score
        manifest=[dict(Category='sample',**{'Image Path':p,'Sample Type':t}) for p,t in zip(paths,('Normal','Anomaly'))]
        old=[dict(Category='sample',**{'Image Path':p},Label=i,K_dual=float(normal[i]),O_full=float(normal[i]),O_fresh_dual=float(normal[i]),route_full=float(p_score[i]),Q=float(normal[i])) for i,p in enumerate(paths)]
        router=TargetRouter(R(),O(),P(),manifest,old);out,scores=router(None,None,None,None,paths)
        self.assertIs(out['Q'],out['P_full']);self.assertIs(out['R_dual'],out['K_dual'])
        self.assertIs(scores['Q'],scores['O_full']);self.assertIs(scores['R_dual'],scores['R_full'])
        self.assertEqual(router.count,2);self.assertTrue(all(r['Passed'] for r in router.checks))
        old[0]['Q']=.99
        with self.assertRaisesRegex(ValueError,'donor score'):TargetRouter(R(),O(),P(),manifest,old)(None,None,None,None,paths)

    def test_worker_real_evaluation_reports_and_all_artifacts_with_cpu_providers(self):
        import torch
        import numpy as np
        from PIL import Image
        import h_inference
        import pqa_training_routes_test as evaluation
        import cra_global_route_test as entry
        from cra_global_route_utils import CONDITIONS,ALIASES,verified_round,ROUND_FILES
        from fusion_ablation_utils import read_csv
        from rma_control_io import write_json
        root=ROOT/'results/cra_global_route_development/unit_temp';root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as temporary,ExitStack() as stack:
            base=Path(temporary);data=base/'data';history=base/'history';history.mkdir();data.mkdir()
            relative=['product/test/good/n.png','product/test/defect/a.png'];manifest=[];records=[]
            mask_path=data/'product/ground_truth/defect/a.png';mask_path.parent.mkdir(parents=True)
            mask=np.array([[255,0],[0,0]],dtype=np.uint8);Image.fromarray(mask).save(mask_path)
            for i,name in enumerate(relative):
                path=data/name;path.parent.mkdir(parents=True,exist_ok=True);Image.new('RGB',(2,2)).save(path)
                manifest.append(dict(Category='product',**{'Image Path':str(path),'Sample Type':'Anomaly' if i else 'Normal'}))
                records.append(dict(cls_name='product',anomaly=i,img_path=name,mask_path='product/ground_truth/defect/a.png' if i else ''))
            (data/'meta.json').write_text(json.dumps(dict(test=dict(product=records))),encoding='utf-8')
            entry.save_rows(history/'references.csv',[dict(Category='product',**{'Image Path':manifest[0]['Image Path']})])
            entry.save_rows(history/'sample_manifest.csv',manifest)
            config=dict(test_data_path=str(data),features_list=[6,12,18,24],image_size=2)
            loader=[dict(img=torch.zeros(2,3,2,2),img_mask=torch.tensor([[[[0.,0.],[0.,0.]]],[[[1.,0.],[0.,0.]]]]),
                anomaly=torch.tensor([0,1]),cls_name=['product','product'],img_path=[r['Image Path'] for r in manifest])]
            state=SimpleNamespace(config=SimpleNamespace(**config),device='cpu',memory=(None,None),loader=loader,
                model=SimpleNamespace(encode_image=lambda *a,**k:(torch.zeros(2,4),[])))
            stack.enter_context(patch('test.prompt_association',lambda *a:(torch.zeros(2,4),[])))
            hmap=torch.tensor([[[.1,.2],[.1,.1]],[[.7,.3],[.2,.1]]]);omap=hmap+.02;pmap=hmap+.03;rmap=hmap+.04
            kscore=torch.tensor([.2,.8]);oscore=torch.tensor([.3,.7]);pscore=torch.tensor([.1,.9]);rscore=torch.tensor([.25,.75])
            closed=[]
            class R:
                local_bypass=SimpleNamespace(completed_calls=0)
                def predict(self,*a):
                    self.local_bypass.completed_calls+=1
                    return dict(K_dual=hmap,O_full=rmap),dict(K_dual=kscore,O_full=rscore)
                def candidate_state(self):return dict(value=torch.tensor([1.]))
                def check_integrity(self):pass
                def close(self):closed.append('R')
            class O:
                def predict(self,*a):return omap,oscore
                def check_integrity(self):pass
                def close(self):closed.append('O')
            class P:
                def predict(self,*a):return pmap,pscore
                def set_training(self,value):pass
                def check_integrity(self):pass
                def close(self):closed.append('P')
            r,o,p=R(),O(),P()
            old=[dict(Category='product',**{'Image Path':item['Image Path']},Label=i,
                K_dual=float(kscore[i]),O_full=float(oscore[i]),O_fresh_dual=float(oscore[i]),
                route_full=float(pscore[i]),Q=float(oscore[i])) for i,item in enumerate(manifest)]
            router=entry.TargetRouter(r,o,p,manifest,old)
            native=evaluation._evaluate(state,loader,history,manifest,router,CONDITIONS,aliases=ALIASES,common_evaluation=True)
            for name in ('metrics_combined.csv','common_metrics.csv'):
                rows=[]
                for item in read_csv(history/name):
                    if item['Condition'] in ('R_full','R_dual'):continue
                    rows.append(dict(item,Condition='route_full' if item['Condition']=='P_full' else item['Condition']))
                entry.save_rows(history/name,rows)
            entry.save_rows(history/'image_scores.csv',old)
            common_a=[dict(item,Condition='original_A') for item in read_csv(history/'common_metrics.csv') if item['Condition']=='Q']
            a=base/'A';a.mkdir();entry.save_rows(a/'common_metrics.csv',common_a)
            a_native=[dict(item,Condition='baseline') for item in native if item['Condition']=='Q']
            inputs=dict(config=config,history=history,manifest=manifest)
            plan=dict(jobs={'BTAD/1':dict(q_folder=str(history),a_folder=str(a),queries=2)},weight={},
                source_q_plan=dict(reference_run='unused',dual_run='unused',source_plans=dict(p={}),donor_weight={}))
            stack.enter_context(patch.object(entry,'verify_plan',lambda p:None))
            stack.enter_context(patch.object(entry,'target_inputs',lambda *a:(inputs,None,None,None,a_native)))
            stack.enter_context(patch.object(h_inference,'load_model',lambda *a:state))
            stack.enter_context(patch.object(evaluation,'_load_candidate',lambda *a:p))
            stack.enter_context(patch.object(entry,'FrozenOPath',lambda *a:o))
            stack.enter_context(patch.object(entry,'load_r',lambda *a:r))
            session=base/'R';output=session/'BTAD/1shot_seed10'
            args=SimpleNamespace(_dataset='BTAD',_shot=1,_output=str(output))
            entry.worker(args,session,plan);verified_round(output,dict(queries=2)['queries'])
            self.assertTrue(all((output/name).exists() for name in ROUND_FILES))
            self.assertEqual(len(read_csv(output/'image_scores.csv')),2)
            self.assertEqual(set(closed),{'R','O','P'})
            self.assertEqual({row['Condition'] for row in read_csv(output/'common_metrics.csv')},set(CONDITIONS))

if __name__=='__main__':unittest.main()
