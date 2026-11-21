"""CPU routing/contracts and resumable process-scheduling regression tests."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'models_test'))
import q_score_components as entry
import q_score_components_utils as helpers
from fusion_ablation_utils import read_json,read_csv
from rma_control_io import write_json


class ComponentEntryTests(unittest.TestCase):
    def setUp(self):
        folder=ROOT/'results/q_score_components_development/unit_temp';folder.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=folder);self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name)

    def test_import_help_is_model_free_and_default_scope_is_six_jobs(self):
        code="import sys;sys.path.insert(0,'models_test');import q_score_components as q;assert 'torch' not in sys.modules;assert q.parse_args([]).datasets==['BTAD','part_glass'];assert q.parse_args([]).shots==[1,2,4];q.parse_args(['--help'])"
        result=subprocess.run([sys.executable,'-B','-c',code],cwd=ROOT,text=True,capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('--dry_run',result.stdout)

    def test_router_records_components_without_changing_Q_outputs(self):
        import torch
        scores={'Q':torch.tensor([.35,.65])};maps={'Q':torch.full((2,2,2),.123)}
        captured=[{'Image Path':str(self.folder/f'{i}.png'),'G0':g,'L25_Max':g,'SE25':g,'Q_final':g}
                  for i,g in enumerate((.35,.65))]
        class Capture:
            def take(self):return captured
        expected=[dict(Category='sample',**{'Image Path':r['Image Path'],'Sample Type':'Normal' if i==0 else 'Anomaly'})
                  for i,r in enumerate(captured)]
        router=entry.DiagnosticRouter(lambda *a:(maps,scores),Capture(),expected,
            [dict(Q=.35),dict(Q=.65)],'BTAD',1)
        result=router(None,None,None,None,[r['Image Path'] for r in captured])
        self.assertIs(result[0],maps);self.assertIs(result[1],scores)
        self.assertEqual(router.count,2)
        self.assertTrue(all(r['Passed'] for r in router.checks))
        self.assertEqual([r['Label'] for r in router.rows],[0,1])
        captured[1]['Q_final']=.7
        router=entry.DiagnosticRouter(lambda *a:(maps,scores),Capture(),expected,
            [dict(Q=.35),dict(Q=.65)],'BTAD',1)
        with self.assertRaisesRegex(ValueError,'reconstruction/parity'):
            router(None,None,None,None,[r['Image Path'] for r in captured])

    def test_six_metric_parity_allows_only_declared_float_tolerance(self):
        old=[dict(Category='sample',Condition='Q',**{f:100. for f in helpers.FIELDS})]
        new=[dict(old[0],**{'I-AP':100.+1e-12})]
        self.assertTrue(all(r['Passed'] for r in helpers.compare_six_metrics(new,old,'common')))
        new[0]['I-AP']=99.
        self.assertFalse(all(r['Passed'] for r in helpers.compare_six_metrics(new,old,'common')))
        with self.assertRaises(ValueError):helpers.compare_six_metrics([],old,'common')

    def test_preflight_keeps_entire_Q_contract_but_selects_only_six_jobs(self):
        q=self.folder/'Q';q.mkdir()
        full={f'{d}/{s}':dict(queries=2) for d in ('Visa','BTAD','MPDD','SDD','DTD','part_glass') for s in (1,2,4)}
        state=dict(job_results={})
        for key in full:
            folder=q/key;folder.mkdir(parents=True)
            write_json(folder/'run_status.json',dict(artifact_sha256={}))
            state['job_results'][key]=str(folder)
        write_json(q/'run_status.json',state);write_json(q/'campaign_config.json',dict(jobs=full))
        with patch.object(helpers,'verify_q_files'),patch.object(helpers,'checked_q_session'),\
                patch.object(helpers,'own_hashes',return_value={}):
            plan=helpers.preflight(q)
        self.assertEqual(len(plan['source_q_plan']['jobs']),18)
        self.assertEqual(list(plan['jobs']),['BTAD/1','BTAD/2','BTAD/4','part_glass/1','part_glass/2','part_glass/4'])

    def test_completed_round_requires_every_flag_and_artifact_hash(self):
        output=self.folder/'round';output.mkdir()
        for name in helpers.ROUND_FILES:(output/name).write_text('fixed',encoding='utf-8')
        state=dict(complete=True,processed_queries=2,**{f:True for f in helpers.ROUND_FLAGS},
                   artifact_sha256={n:helpers.digest(output/n) for n in helpers.ROUND_FILES})
        write_json(output/'run_status.json',state)
        helpers.verified_round(output,dict(queries=2))
        (output/'score_components.csv').write_text('changed',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'artifact changed'):helpers.verified_round(output,dict(queries=2))

    def test_failure_stops_next_job_and_resume_reuses_verified_complete_job(self):
        result_root=self.folder/'results'
        jobs={key:dict(dataset=d,shot=s,queries=2) for key,d,s in [('BTAD/1','BTAD',1),('BTAD/2','BTAD',2),('part_glass/1','part_glass',1)]}
        plan=dict(jobs=jobs)
        calls=[]
        def child(command):
            dataset=command[command.index('--_dataset')+1];shot=command[command.index('--_shot')+1]
            calls.append(dataset+'/'+shot)
            if len(calls)==2:raise RuntimeError('simulated interruption')
            output=Path(command[command.index('--_output')+1]);output.mkdir()
            for name in helpers.ROUND_FILES:(output/name).write_text('fixed',encoding='utf-8')
            write_json(output/'run_status.json',dict(complete=True,processed_queries=2,
                **{f:True for f in helpers.ROUND_FLAGS},artifact_sha256={n:helpers.digest(output/n) for n in helpers.ROUND_FILES}))
        def summarize(folder,state):
            for name in helpers.SUMMARY_FILES:(folder/name).write_text('summary',encoding='utf-8')
        with patch.object(entry,'RESULT_ROOT',result_root),patch.object(entry,'preflight',return_value=plan),\
                patch.object(entry,'verify_plan'),patch.object(entry,'run_child',side_effect=child),\
                patch.object(entry,'summarize',side_effect=summarize):
            with self.assertRaisesRegex(RuntimeError,'simulated'):entry.main([])
            session=result_root/'Q_components_seed10';state=read_json(session/'run_status.json')
            self.assertEqual(state['completed_jobs'],['BTAD/1'])
            self.assertEqual(state['current'],dict(dataset='BTAD',shot=2))
            entry.main(['--status',str(session)])
            self.assertEqual(len(calls),2)
            entry.main(['--resume_from',str(session)])
        self.assertEqual(calls,['BTAD/1','BTAD/2','BTAD/2','part_glass/1'])
        self.assertTrue(read_json(session/'run_status.json')['complete'])


if __name__=='__main__':unittest.main()
