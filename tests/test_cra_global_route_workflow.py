"""CPU failure/status/resume scheduling contracts, using synthetic children."""
from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'models_test'))
from fusion_ablation_utils import read_json
from rma_control_io import write_json

class GlobalRouteWorkflowTests(unittest.TestCase):
    def setUp(self):
        root=ROOT/'results/cra_global_route_development/unit_temp';root.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=root);self.addCleanup(self.temp.cleanup);self.folder=Path(self.temp.name)
        self.stack=ExitStack();self.addCleanup(self.stack.close)
    def bind(self,module,name,value):self.stack.enter_context(patch.object(module,name,value))

    def test_pipeline_resume_skips_verified_training(self):
        import cra_global_route_pipeline as entry
        parent=self.folder/'pipeline';train=self.folder/'train';test=self.folder/'test'
        for name,value in (('PIPE_ROOT',parent),('TRAIN_ROOT',train),('TEST_ROOT',test)):self.bind(entry,name,value)
        self.bind(entry,'training_plan',lambda:(None,None,None,dict(input_sha256={})))
        self.bind(entry,'reference_plan',lambda:dict(jobs={'Visa/1':dict(queries=2)},input_sha256={}))
        self.bind(entry,'verify_plan',lambda p:None);self.bind(entry,'checked_training',lambda p:(None,None,dict(sha256='selected')))
        self.bind(entry,'checked_testing',lambda p:(dict(training_run=str(train/'actual'),weight=dict(sha256='selected')),None))
        calls=[];fail=[True]
        def child(command):
            phase='train' if 'train_cra_global_route.py' in command[2] else 'test';calls.append(phase)
            folder=(train if phase=='train' else test)/'actual';folder.mkdir(parents=True,exist_ok=True)
            write_json(Path(command[command.index('--_progress_file')+1]),dict(session=str(folder)))
            write_json(folder/'run_status.json',dict(complete=False,current=dict(dataset='BTAD',shot=2)))
            if phase=='test' and fail[0]:raise RuntimeError('synthetic failure')
            write_json(folder/'run_status.json',dict(complete=True))
        self.bind(entry,'run_child',child)
        with self.assertRaisesRegex(RuntimeError,'synthetic'):entry.main([])
        session=next(parent.iterdir());state=read_json(session/'run_status.json')
        self.assertEqual(state['current'],'test');self.assertEqual(state['completed'],['train'])
        entry.main(['--status',str(session)]);self.assertEqual(calls,['train','test'])
        fail[0]=False;entry.main(['--resume_from',str(session)])
        self.assertEqual(calls,['train','test','test']);self.assertTrue(read_json(session/'run_status.json')['complete'])

    def test_target_resume_skips_finished_round_and_keeps_partial_attempt(self):
        import cra_global_route_test as entry
        from cra_global_route_utils import ROUND_FILES,SUMMARY_FILES,FLAGS
        from rma_utils import digest
        root=self.folder/'target';jobs={f'BTAD/{s}':dict(dataset='BTAD',shot=s,queries=2) for s in (1,2,4)}
        self.bind(entry,'TEST_ROOT',root);self.bind(entry,'target_plan',lambda p:dict(jobs=jobs));self.bind(entry,'verify_plan',lambda p:None)
        self.bind(entry,'checked_testing',lambda p:None)
        self.bind(entry,'summarize',lambda folder,state:[(folder/n).write_text('summary',encoding='utf-8') for n in SUMMARY_FILES])
        calls=[];fail=[True];clean=[];self.bind(entry,'cleanup',lambda:clean.append(True))
        def child(command):
            shot=int(command[command.index('--_shot')+1]);calls.append(shot)
            output=Path(command[command.index('--_output')+1]);output.mkdir()
            if shot==2 and fail[0]:raise RuntimeError('synthetic shot2 failure')
            for name in ROUND_FILES:(output/name).write_text('fixed',encoding='utf-8')
            write_json(output/'run_status.json',dict(**{f:True for f in FLAGS},processed_queries=2,artifact_sha256={n:digest(output/n) for n in ROUND_FILES}))
        self.bind(entry,'run_child',child)
        with self.assertRaisesRegex(RuntimeError,'shot2'):entry.main([])
        session=next(root.iterdir());self.assertEqual(calls,[1,2]);self.assertEqual(read_json(session/'run_status.json')['current'],dict(dataset='BTAD',shot=2))
        entry.main(['--status',str(session)]);self.assertEqual(calls,[1,2])
        fail[0]=False;entry.main(['--resume_from',str(session)])
        self.assertEqual(calls,[1,2,2,4]);self.assertEqual(len(clean),4);self.assertTrue(read_json(session/'run_status.json')['complete'])
        self.assertTrue((session/'BTAD/2shot_seed10').exists());self.assertTrue((session/'BTAD/2shot_seed10_run02').exists())

if __name__=='__main__':unittest.main()
