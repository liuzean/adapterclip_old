"""R contracts and read-only historical input checks; model-free imports."""
import math
from pathlib import Path
from types import FunctionType

import pqa_cra_joint_utils as original
from fusion_ablation_utils import read_json,read_csv,write_csv
from rma_control_io import write_json
from rma_utils import digest,FIELDS

ROOT=Path(__file__).resolve().parents[1]
FORMAT='adaptclip-CRA-global-only-full-PQA-heads-R-v1'
ARM='fresh_joint'
SETTINGS=dict(original.SETTINGS)
TRAIN_ROOT=ROOT/'results/train_cra_global_route'
TEST_ROOT=ROOT/'results/test_cra_global_route'
PIPE_ROOT=ROOT/'results/cra_global_route_pipeline'
O_TRAIN=ROOT/'results/train_pqa_cra_fresh/mvtec_seed10'
O_TEST=ROOT/'results/test_pqa_cra_fresh/O_fresh_joint_seed10'
Q_RUN=ROOT/'results/pqa_cra_p_dual_output/Q_seed10'
MODEL_ROUTE=dict(experiment='R',cra='global head only',local='BN(raw match residual)',
    global_path='pool(BN(CRA(raw match residual)))',input_BN='original frozen H14 sharebn',
    trainable='fresh CRA and entire H14-initialized PQA local/global heads',
    direct_comparator='completed O fresh_joint: shared CRA for both heads',
    deployment_comparator='fixed Q: O15 image score and P14 final localization',
    parameter_count_change=0,target_labels_select_weights=False)
CONDITIONS=('K_dual','O_full','O_fresh_dual','P_full','Q','R_full','R_dual')
ALIASES={'O_fresh_dual':('K_dual','O_full'),'Q':('P_full','O_full'),
         'R_dual':('K_dual','R_full')}
NEW_FILES=('cra_global_route_model.py','cra_global_route_utils.py','cra_global_route_train.py',
    'cra_global_route_test.py','train_cra_global_route.py','test_cra_global_route.py',
    'cra_global_route_pipeline.py','README_cra_global_route.md')
TEST_FILES=('test_cra_global_route_model.py','test_cra_global_route_contracts.py','test_cra_global_route_workflow.py')
ROUND_FILES=('experiment_config.json','references.csv','sample_manifest.csv','metrics_combined.csv',
    'image_metrics.csv','pixel_metrics.csv','common_metrics.csv','common_evaluation.json',
    'image_scores.csv','score_checks.csv','donor_checks.csv','historical_deltas.csv','common_deltas.csv',
    'historical_parity_checks.csv','common_parity_checks.csv','fpr_fnr_by_product.csv','image_decisions.csv')
SUMMARY_FILES=('metrics_summary.csv','common_metrics_summary.csv','historical_deltas.csv','common_deltas.csv',
    'historical_retention_by_shot.csv','common_retention_by_shot.csv','retention_summary.json',
    'image_scores.csv','fpr_fnr_by_product.csv','evaluation_protocols.json')
FLAGS=('complete','history_parity_passed','frozen_integrity_passed','candidate_state_unchanged_passed',
       'global_only_routing_passed','dual_evaluation_passed')
TOL=1e-6


def code_hashes():
    return dict(original.code_hashes(),**{str(ROOT/'models_test'/n):digest(ROOT/'models_test'/n) for n in NEW_FILES},
        **{str(ROOT/'tests'/n):digest(ROOT/'tests'/n) for n in TEST_FILES})


def verify_plan(plan):
    if (plan.get('model_route')!=MODEL_ROUTE or plan.get('settings')!=SETTINGS
            or plan.get('arm')!=ARM or plan.get('code_sha256')!=code_hashes()):
        raise ValueError('R implementation/settings changed; do not mix runs.')
    expected=[f'{d}/{s}' for d in original.DATASETS for s in original.SHOTS]
    for field in ('jobs','target_jobs'):
        if field in plan:
            if list(plan[field])!=expected:raise ValueError('R must preserve the six-dataset 1/2/4-shot schedule.')
            for key,spec in plan[field].items():
                d,s=key.split('/')
                if spec.get('dataset')!=d or spec.get('shot')!=int(s) or spec.get('queries',0)<=0:
                    raise ValueError('R target condition metadata changed: '+key)
    if 'source_q_plan' in plan and plan['source_q_plan']!=read_json(Q_RUN/'campaign_config.json'):
        raise ValueError('R fixed Q provider plan changed.')
    for path,sha in plan['input_sha256'].items():
        if digest(path)!=sha:raise ValueError('Locked R input changed: '+path)


def result_root(arm,phase):
    if arm!=ARM or phase not in ('train','test'):raise ValueError('Unknown R entry point.')
    return TRAIN_ROOT if phase=='train' else TEST_ROOT


def select_source(rows):
    selected=[r for r in rows if r['Category']=='Mean' and r['Condition']=='O_dual']
    if sorted(int(r['Shot']) for r in selected)!=[1,2,4]:raise ValueError('Source selection needs all shots.')
    values=[float(r[f]) for r in selected for f in FIELDS[3:]]
    if not all(math.isfinite(v) and -TOL<=v<=100+TOL for v in values):raise ValueError('Invalid source metrics.')
    return sum(values)/len(values)


def training_plan():
    source,split,grouped,base=original.training_plan()
    old,old_state,weight=original.checked_training(O_TRAIN,ARM)
    if split!=read_json(O_TRAIN/'source_split.json') or base['training_settings']!=old['training_settings']:
        raise ValueError('R source split or training recipe differs from O fresh control.')
    paths=[O_TRAIN/n for n in ('campaign_config.json','run_status.json','trainable_scope.json','source_split.json','best.pth')]
    plan=dict(base,experiment='R',arm=ARM,model_route=MODEL_ROUTE,settings=SETTINGS,
        code_sha256=code_hashes(),o_control_weight=weight,
        expected_parameter_count=old_state['trainable_parameters'],
        expected_initial_head_sha=old_state['initial_head_state_sha256'],
        expected_initial_cra_sha=old_state['initial_cra_state_sha256'],
        input_sha256=dict(base['input_sha256'],**{str(p):digest(p) for p in paths}))
    return source,split,grouped,plan


def checked_training(directory):
    # Bind the unchanged O checkpoint audit to R's own paths/protocol. No old
    # module globals are patched and no historical file is edited.
    namespace=dict(vars(original),result_root=result_root,verify_plan=verify_plan,SETTINGS=SETTINGS)
    check=FunctionType(original.checked_training.__code__,namespace)
    plan,state,weight=check(directory,ARM)
    if (plan['expected_parameter_count']!=state['trainable_parameters']
        or plan['expected_initial_head_sha']!=state['initial_head_state_sha256']
        or plan['expected_initial_cra_sha']!=state['initial_cra_state_sha256']
        or state.get('model_route')!=MODEL_ROUTE):raise ValueError('R fairness/route audit failed.')
    return plan,state,weight


def reference_plan():
    from pqa_cra_p_dual_utils import verify_files,checked_session
    qplan,qstate=read_json(Q_RUN/'campaign_config.json'),read_json(Q_RUN/'run_status.json')
    verify_files(qplan);checked_session(Q_RUN,qplan,qstate)
    original.checked_testing(O_TEST,ARM)
    a_run=ROOT/'results/baseline_error_rates/A_seed10'
    a_state=read_json(a_run/'run_status.json')
    if not a_state.get('complete'):raise ValueError('Completed original-A common metrics required.')
    jobs={};paths=[Q_RUN/'campaign_config.json',Q_RUN/'run_status.json',O_TEST/'campaign_config.json',O_TEST/'run_status.json',a_run/'run_status.json']
    for dataset in original.DATASETS:
        for shot in original.SHOTS:
            key=f'{dataset}/{shot}';folder=Path(qstate['job_results'][key])
            a_folder=Path(a_state['job_results'][key]);a_status=read_json(a_folder/'run_status.json')
            if not all(a_status.get(f) is True for f in ('complete','six_metric_parity_passed','common_evaluation_passed')):
                raise ValueError('Original A metrics incomplete: '+key)
            for name,sha in a_status['artifact_sha256'].items():
                if digest(a_folder/name)!=sha:raise ValueError('Original A artifact changed.')
                paths.append(a_folder/name)
            paths.append(a_folder/'run_status.json')
            jobs[key]=dict(dataset=dataset,shot=shot,queries=qplan['jobs'][key]['queries'],q_folder=str(folder),a_folder=str(a_folder))
            status=read_json(folder/'run_status.json');paths.append(folder/'run_status.json')
            paths.extend(folder/name for name in status['artifact_sha256'])
    return dict(jobs=jobs,source_q_plan=qplan,input_sha256={str(p):digest(p) for p in paths})


def target_plan(training_run):
    train,_,weight=checked_training(training_run)
    reference=reference_plan()
    paths=[Path(training_run)/n for n in ('campaign_config.json','run_status.json','best.pth')]
    return dict(train,experiment='R_target',training_run=str(Path(training_run).resolve()),weight=weight,
        train_campaign_sha256=digest(Path(training_run)/'campaign_config.json'),
        jobs=reference['jobs'],source_q_plan=reference['source_q_plan'],
        input_sha256=dict(train['input_sha256'],**reference['input_sha256'],**{str(p):digest(p) for p in paths}))


def verified_round(folder,count):
    folder=Path(folder);status=read_json(folder/'run_status.json')
    if (not all(status.get(f) is True for f in FLAGS) or status.get('processed_queries')!=count
        or set(status.get('artifact_sha256',{}))!=set(ROUND_FILES)):
        raise ValueError('R test round incomplete: '+str(folder))
    for name,sha in status['artifact_sha256'].items():
        if digest(folder/name)!=sha:raise ValueError('R test artifact changed: '+name)


def checked_testing(session):
    session=Path(session).resolve();session.relative_to(TEST_ROOT)
    plan,state=read_json(session/'campaign_config.json'),read_json(session/'run_status.json');verify_plan(plan)
    if (not state.get('complete') or set(state['job_results'])!=set(plan['jobs'])
            or set(state['completed_jobs'])!=set(plan['jobs'])):raise ValueError('R target testing incomplete.')
    for key,folder in state['job_results'].items():
        Path(folder).resolve().relative_to(session);verified_round(folder,plan['jobs'][key]['queries'])
    if set(state.get('summary_sha256',{}))!=set(SUMMARY_FILES):raise ValueError('Missing R test summaries.')
    for name,sha in state['summary_sha256'].items():
        if digest(session/name)!=sha:raise ValueError('R test summary changed.')
    return plan,state


def comparisons(rows,original_rows):
    index={(r['Category'],r['Condition']):r for r in rows}
    old={r['Category']:r for r in original_rows}
    if len(index)!=len(rows) or len(old)!=len(original_rows):raise ValueError('Duplicate R comparison rows.')
    if {r['Category'] for r in rows}!=set(old):raise ValueError('R/original-A category coverage differs.')
    if any(not all(math.isfinite(float(r[f])) and -TOL<=float(r[f])<=100+TOL for f in FIELDS) for r in [*rows,*original_rows]):
        raise ValueError('R comparison contains nonfinite or out-of-range metrics.')
    out=[]
    for category in old:
        for condition in ('R_full','R_dual'):
            for reference in ('O_full','O_fresh_dual','Q','original_A'):
                base=old[category] if reference=='original_A' else index[category,reference]
                diff={f:float(index[category,condition][f])-float(base[f]) for f in FIELDS}
                out.append(dict(Category=category,Condition=condition,Reference=reference,**diff,
                    Net=sum(diff.values()),SixMetricAverageDeltaPP=sum(diff.values())/6))
    return out


def save_rows(path,rows):
    if not rows:raise ValueError('Refuse empty R output: '+str(path))
    write_csv(path,list(rows[0]),rows)
