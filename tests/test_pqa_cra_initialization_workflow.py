"""CPU/stdlib contracts for O scheduling, dual evaluation summaries and recovery."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'models_test'))

from fusion_ablation_utils import read_csv,read_json,write_csv
from pqa_cra_joint_utils import (
    CONDITIONS,DATASETS,ENTRY_POINTS,FIELDS,SHOTS,compare_common,summarize,
)
import pqa_cra_joint_workflow as workflow


def common_rows():
    rows=[]
    for category in ('toy','Mean'):
        for condition in CONDITIONS:
            values={field:80. for field in FIELDS}
            if condition in ('O_dual','O_full'):
                values.update({field:81. for field in FIELDS[3:]})
            if condition=='O_full':
                values.update({field:82. for field in FIELDS[:3]})
            rows.append(dict(Category=category,Condition=condition,**values))
    return rows


def check_common_comparison_excludes_historical_original_A():
    rows=compare_common(common_rows(),['toy'])
    assert {row['Comparator'] for row in rows}=={'K_dual','K_original_local','O_dual'}
    assert all(row['Comparator']!='original_A' for row in rows)
    assert all(row['Net']==3 for row in rows if row['Condition']=='O_dual')


def check_common_comparison_rejects_broken_fixed_image_or_pixel_identity(case):
    rows=common_rows()
    next(row for row in rows if row['Condition']=='O_dual')['I-AP']=79.
    with case.assertRaisesRegex(ValueError,'frozen K image'):
        compare_common(rows,['toy'])
    rows=common_rows()
    next(row for row in rows if row['Condition']=='O_full')['P-AP']=79.
    with case.assertRaisesRegex(ValueError,'identical pixel'):
        compare_common(rows,['toy'])


def check_summary_preserves_both_evaluator_families(tmp_path):
    state={'job_results':{}}
    for dataset in DATASETS:
        for shot in SHOTS:
            folder=tmp_path/dataset/str(shot);folder.mkdir(parents=True)
            table=common_rows();differences=compare_common(table,['toy'])
            for name,rows in (('metrics_combined.csv',table),('common_metrics.csv',table),
                              ('deltas.csv',differences),('common_deltas.csv',differences)):
                write_csv(folder/name,list(rows[0]),rows)
            state['job_results'][f'{dataset}/{shot}']=str(folder)
    summarize(tmp_path,state)
    for prefix in ('','common_'):
        rows=read_csv(tmp_path/(prefix+'metrics_summary.csv'))
        assert len(rows)==18*len(CONDITIONS)
        summary=read_json(tmp_path/(prefix+'retention_summary.json'))
        assert all(row['PassingShots']==3 and row['Retain'] for row in summary['results'])
    protocol=read_json(tmp_path/'evaluation_protocols.json')
    assert 'average_precision_score' in protocol['common']
    assert 'historical evaluator only' in protocol['source_selection']


def check_warm_then_fresh_stops_at_failed_stage_and_resumes_in_order(case,tmp_path):
    """Fake child processes exercise receipts/order; no model or torch is used."""
    calls=[];cleanups=[];failed_once=False

    def child(command):
        nonlocal failed_once
        name=Path(command[2]).name;calls.append(name)
        if name==ENTRY_POINTS['joint']['test'] and not failed_once:
            failed_once=True
            raise RuntimeError('synthetic test failure')

    def comparison(left,right,output):
        (output/'comparison.txt').write_text('synthetic completed comparison',encoding='utf-8')

    stubs=dict(_verify_workflow_plan=lambda *args:None,verify_plan=lambda *args:None,
        _child_session=lambda *args:None,verified_stage=lambda session,stage:tmp_path/'children'/stage,
        cleanup=lambda:cleanups.append(True),run_child=child,compare_initializations=comparison)
    state=dict(complete=False,phase='created',current=None,completed=[])
    with patch.multiple(workflow,**stubs):
        with case.assertRaisesRegex(RuntimeError,'synthetic test failure'):
            workflow.execute(tmp_path,{},state,'joint_then_fresh')
        saved=read_json(tmp_path/'run_status.json')
        assert saved['phase']=='stopped' and saved['current']=='joint_test'
        assert saved['completed']==['joint_train']
        assert calls==[ENTRY_POINTS['joint']['train'],ENTRY_POINTS['joint']['test']]
        workflow.execute(tmp_path,{},saved,'joint_then_fresh')
    assert saved['complete'] and saved['current'] is None
    assert saved['completed']==list(workflow.stages_for('joint_then_fresh'))
    assert calls==[ENTRY_POINTS['joint']['train'],ENTRY_POINTS['joint']['test'],
                   ENTRY_POINTS['joint']['test'],ENTRY_POINTS['fresh_joint']['train'],
                   ENTRY_POINTS['fresh_joint']['test']]
    assert len(cleanups)==len(calls)
    assert (Path(saved['comparison_output'])/'comparison.txt').is_file()


class InitializationWorkflowTests(unittest.TestCase):
    def setUp(self):
        base=Path(__file__).resolve().parents[1]/'results/pqa_cra_joint_development/20261117/unit_temp'
        base.mkdir(parents=True,exist_ok=True)
        self.temporary=tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)

    def test_common_comparison_excludes_historical_original_A(self):
        check_common_comparison_excludes_historical_original_A()

    def test_common_comparison_rejects_broken_fixed_image_or_pixel_identity(self):
        check_common_comparison_rejects_broken_fixed_image_or_pixel_identity(self)

    def test_summary_preserves_both_evaluator_families(self):
        check_summary_preserves_both_evaluator_families(self.root)

    def test_failed_stage_stops_and_resumes_in_order(self):
        check_warm_then_fresh_stops_at_failed_stage_and_resumes_in_order(self,self.root)


if __name__=='__main__':
    unittest.main()
