"""Synthetic process receipts test sequencing and recovery without models."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'models_test'))

import pqa_training_routes_workflow as workflow
import pqa_training_routes_utils as contracts
from pqa_training_routes_utils import ENTRY_POINTS,SETTINGS,FIELDS,select_source


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf-8')


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        base=ROOT/'results/pqa_training_routes_development/20261118/unit_temp'
        base.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.session=self.root/'sequence'
        self.session.mkdir()

    def test_source_selection_ignores_image_scores(self):
        rows=[dict(Category='Mean',Condition='candidate',Shot=shot,
                   **{field:80. if field.startswith('P-') else 1. for field in FIELDS})
              for shot in (1,2,4)]
        self.assertEqual(select_source(rows),80.)
        for row in rows:
            for field in FIELDS[:3]:
                row[field]=99.
        self.assertEqual(select_source(rows),80.)
        with self.assertRaises(ValueError):
            select_source(rows[:-1])

    def test_four_stage_failure_stops_then_resumes_exact_sessions(self):
        calls=[]
        cleanups=[]
        failed=False
        entry_lookup={value:(route,phase) for route,entries in ENTRY_POINTS.items()
                      for phase,value in entries.items()}

        def child(command):
            nonlocal failed
            route,phase=entry_lookup[Path(command[2]).name]
            calls.append((route,phase))
            receipt=Path(command[command.index('--_progress_file')+1])
            if '--resume_from' in command:
                folder=Path(command[command.index('--resume_from')+1])
            else:
                folder=self.root/'results'/Path(ENTRY_POINTS[route][phase]).stem/'one_run'
                folder.mkdir(parents=True)
                plan={'route':route}
                if phase=='test':
                    plan['training_run']=command[command.index('--training_run')+1]
                    plan['weight']={'sha256':route}
                write(folder/'campaign_config.json',plan)
            write(receipt,dict(session=str(folder)))
            write(folder/'run_status.json',dict(complete=False,current=dict(dataset='Visa',shot=2)))
            if (route,phase)==('head_control','test') and not failed:
                failed=True
                raise RuntimeError('synthetic interruption')
            write(folder/'run_status.json',dict(complete=True,current=None))

        def checked_train(folder,route):
            self.assertTrue(json.loads((folder/'run_status.json').read_text())['complete'])
            return {},{},dict(sha256=route)

        def checked_test(folder,route):
            self.assertTrue(json.loads((folder/'run_status.json').read_text())['complete'])
            return json.loads((folder/'campaign_config.json').read_text()),{}

        plan=dict(sequence=dict(stages=list(workflow.STAGES),datasets=list(workflow.DATASETS),
                                shots=list(workflow.SHOTS),seed=10))
        state=dict(complete=False,phase='created',current=None,completed=[])
        with patch.multiple(workflow,ROOT=self.root,verify_plan=lambda p:None,
            checked_training=checked_train,checked_testing=checked_test,
            run_child=child,cleanup=lambda:cleanups.append(True)):
            with self.assertRaisesRegex(RuntimeError,'synthetic interruption'):
                workflow.execute(self.session,plan,state)
            self.assertEqual(state['current'],'head_control_test')
            self.assertEqual(state['completed'],['head_control_train'])
            self.assertEqual(calls,[('head_control','train'),('head_control','test')])
            workflow.execute(self.session,plan,state)
        self.assertTrue(state['complete'])
        self.assertEqual(state['completed'],list(workflow.STAGES))
        self.assertEqual(calls,[('head_control','train'),('head_control','test'),
                                ('head_control','test'),('five_scratch','train'),('five_scratch','test')])
        self.assertEqual(len(cleanups),len(calls))

    def test_invalid_completed_prefix_is_rejected(self):
        plan=dict(sequence=dict(stages=list(workflow.STAGES),datasets=list(workflow.DATASETS),
                                shots=list(workflow.SHOTS),seed=10))
        state=dict(completed=['five_scratch_train'])
        with self.assertRaisesRegex(ValueError,'ordered sequence prefix'):
            workflow.execute(self.session,plan,state)

    def test_summary_reports_both_evaluators_and_actual_frozen_comparators(self):
        from fusion_ablation_utils import write_csv,read_json,read_csv
        jobs={}
        for dataset in workflow.DATASETS:
            for shot in workflow.SHOTS:
                folder=self.root/dataset/str(shot)
                folder.mkdir(parents=True)
                jobs[f'{dataset}/{shot}']=str(folder)
                metrics=[dict(Category=category,Condition=condition,**{field:80. for field in FIELDS})
                    for category in ('example','Mean') for condition in contracts.CONDITIONS]
                deltas=[dict(Category=category,Condition=condition,Comparator='O_fresh_dual',
                    **{field:1. for field in FIELDS},ImageNet=3.,PixelNet=3.,Net=6.)
                    for category in ('example','Mean') for condition in ('route_full','route_dual')]
                for name,rows in (('metrics_combined.csv',metrics),('common_metrics.csv',metrics),
                    ('deltas.csv',deltas),('common_deltas.csv',deltas)):
                    write_csv(folder/name,list(rows[0]),rows)
        contracts.summarize_testing(self.session,dict(job_results=jobs))
        for prefix in ('','common_'):
            report=read_json(self.session/(prefix+'retention_summary.json'))
            self.assertEqual({row['Comparator'] for row in report['results']},{'O_fresh_dual'})
            self.assertTrue(all(row['Retain'] and row['PassingShots']==3 for row in report['results']))
            self.assertIn('named frozen K/O outputs',report['note'])
            self.assertEqual(len(read_csv(self.session/(prefix+'metrics_summary.csv'))),90)
        self.assertTrue(all((self.session/name).is_file() for name in contracts.TEST_SUMMARIES))


if __name__=='__main__':
    unittest.main()
