"""Frozen-Q component diagnostic contracts; imports stay model-free."""
from pathlib import Path

from fusion_ablation_utils import path_key, read_csv, read_json, write_csv
from pqa_cra_p_dual_utils import (
    checked_session as checked_q_session, verify_files as verify_q_files,
    prediction_close, metric_close, NUMERICAL_TOLERANCES,
)
from rma_control_io import write_json
from rma_utils import digest, FIELDS

ROOT=Path(__file__).resolve().parents[1]
TARGETS=('BTAD','part_glass')
SHOTS=(1,2,4)
FORMAT='adaptclip-fixed-Q-score-components-v1'
Q_RUN=ROOT/'results/pqa_cra_p_dual_output/Q_seed10'
RESULT_ROOT=ROOT/'results/q_score_components'
COMPONENTS=('G0','L25_Max','SE25','Q_final')
REPORT_COMPONENTS=('G_VA','G_TA','G_PQA',*COMPONENTS)
NEW_FILES=('models_test/q_score_components.py','models_test/q_score_components_utils.py',
    'models_test/q_score_components_capture.py','models_test/q_score_components_reports.py',
    'models_test/README_q_score_components.md','tests/test_q_score_components.py',
    'tests/test_q_score_components_capture.py','tests/test_q_score_components_reports.py',
    'tests/test_q_score_components_worker.py')
ROUND_FILES=('experiment_config.json','references.csv','sample_manifest.csv',
    'metrics_combined.csv','pixel_metrics.csv','image_metrics.csv','common_metrics.csv',
    'common_evaluation.json','image_scores.csv','score_checks.csv','p_score_checks.csv',
    'routing_checks.csv','six_metric_checks.csv','score_components.csv',
    'component_reconstruction_checks.csv','component_metrics.csv','component_decisions.csv',
    'component_ranking_cases.csv','component_attribution.csv','component_macro.csv',
    'component_subtype_metrics.csv','component_metric_parity_checks.csv',
    'fpr_fnr_by_product.csv','q_image_decisions.csv')
SUMMARY_FILES=('metrics_summary.csv','common_metrics_summary.csv','score_components.csv',
    'component_metrics.csv','component_macro.csv','component_attribution.csv',
    'component_subtype_metrics.csv','fpr_fnr_by_product.csv','six_metric_checks.csv','parity_summary.json',
    'diagnostic_protocol.json')
ROUND_FLAGS=('six_metric_parity_passed','Q_score_parity_passed','P_map_identity_passed',
    'components_reconstructed','component_metric_parity_passed','frozen_integrity_passed',
    'candidate_state_unchanged_passed')
PROTOCOL=dict(scope='BTAD and part_glass, full test queries, dataset first then 1/2/4-shot',
    weights='Exact completed Q: O fresh15 image score, P14 localization, H14 frozen donors',
    score='Q_final = .75*SE25 + .25*G0, SE25 = original harmonic(G0,L25_Max)',
    localization='Unchanged Q/P14 final12.5% map, ALIGN and sigma4; never used to recompute Q image score',
    components=list(COMPONENTS),observed_global_branches=list(REPORT_COMPONENTS[:3]),
    coefficient=.25,score_path_local_fraction=.25,
    deployed_local_fraction=.125,threshold_objective='.8*FNR+.2*FPR per component/product/shot',
    diagnostic_only=True,training=False,parameter_search=False,choose_better_component=False,
    FPR_FNR_auxiliary_only=True,retention_uses_original_six_metrics_only=True,
    shared_CLIP_encoding=True,save_pixel_arrays=False,
    interpretation='Image score components only; do not assign pixel metrics to a scalar component',
    analysis_priority='Overall six-dataset results first; no Q-vs-A/K dataset mean decline reaches .5pp',
    reason_for_scope='Larger external DictAS gaps, not a failed Q retention criterion')


def own_hashes():
    return {str(ROOT/name):digest(ROOT/name) for name in NEW_FILES}


def save_rows(path,rows):
    if not rows:raise ValueError('Cannot save an empty diagnostic table: '+str(path))
    write_csv(path,list(rows[0]),rows)


def preflight(q_run,datasets=TARGETS,shots=SHOTS,workers=0):
    q_run=Path(q_run).resolve()
    source=read_json(q_run/'campaign_config.json');state=read_json(q_run/'run_status.json')
    verify_q_files(source);checked_q_session(q_run,source,state)
    jobs={}
    for dataset in datasets:
        for shot in shots:
            key=f'{dataset}/{shot}'
            folder=Path(state['job_results'][key]).resolve();folder.relative_to(q_run)
            job=source['jobs'][key]
            jobs[key]=dict(queries=job['queries'],q_folder=str(folder),dataset=dataset,shot=shot)
    locked={str(q_run/name):digest(q_run/name) for name in ('campaign_config.json','run_status.json')}
    for job in jobs.values():
        folder=Path(job['q_folder'])
        status=read_json(folder/'run_status.json')
        locked[str(folder/'run_status.json')]=digest(folder/'run_status.json')
        for name,sha in status['artifact_sha256'].items():locked[str(folder/name)]=sha
    return dict(format=FORMAT,protocol=PROTOCOL,q_run=str(q_run),source_q_plan=source,
        datasets=list(datasets),shots=list(shots),seed=10,num_workers=workers,jobs=jobs,
        code_sha256=own_hashes(),input_sha256=locked)


def verify_plan(plan):
    if (plan.get('format')!=FORMAT or plan.get('protocol')!=PROTOCOL or plan.get('seed')!=10
            or plan.get('code_sha256')!=own_hashes()):
        raise ValueError('Frozen-Q diagnostic code or protocol changed; start a new run.')
    expected=[f'{d}/{s}' for d in plan['datasets'] for s in plan['shots']]
    if list(plan['jobs'])!=expected or any(d not in TARGETS for d in plan['datasets']) or any(s not in SHOTS for s in plan['shots']):
        raise ValueError('Diagnostic scope/schedule changed.')
    source=read_json(Path(plan['q_run'])/'campaign_config.json')
    if source!=plan['source_q_plan']:raise ValueError('Completed Q plan changed.')
    verify_q_files(source)
    for name,sha in plan['input_sha256'].items():
        if digest(name)!=sha:raise ValueError('Locked Q diagnostic input changed: '+name)


def compare_six_metrics(actual,old,protocol):
    """Same native predictions must retain every category/condition metric."""
    now={(r['Category'],r['Condition']):r for r in actual}
    previous={(r['Category'],r['Condition']):r for r in old}
    if len(now)!=len(actual) or len(previous)!=len(old) or set(now)!=set(previous):
        raise ValueError('Diagnostic six-metric category/condition coverage changed.')
    checks=[]
    for key,row in now.items():
        for field in FIELDS:
            delta=float(row[field])-float(previous[key][field])
            checks.append(dict(Protocol=protocol,Category=key[0],Condition=key[1],Metric=field,
                               DeltaPP=delta,Passed=abs(delta)<=NUMERICAL_TOLERANCES['historical_metric_atol_pp']))
    return checks


def component_rows(captured,manifest,dataset,shot):
    if len(captured)!=len(manifest):raise ValueError('Component rows do not cover fixed test queries.')
    rows=[]
    for actual,expected in zip(captured,manifest):
        if path_key(actual['Image Path'])!=path_key(expected['Image Path']):
            raise ValueError('Component query order or identity changed.')
        rows.append(dict(actual,Dataset=dataset,Shot=shot,Seed=10,
                         Category=expected['Category'],Label=int(expected['Sample Type']=='Anomaly')))
    return rows


def verified_round(folder,job):
    folder=Path(folder);state=read_json(folder/'run_status.json')
    if (not all(state.get(flag) is True for flag in ('complete',*ROUND_FLAGS))
            or state.get('processed_queries')!=job['queries']
            or set(state.get('artifact_sha256',{}))!=set(ROUND_FILES)):
        raise ValueError('Incomplete frozen-Q diagnostic round: '+str(folder))
    for name,sha in state['artifact_sha256'].items():
        if digest(folder/name)!=sha:raise ValueError('Diagnostic artifact changed: '+str(folder/name))


def summarize(session,state):
    names={
        'metrics_summary.csv':('metrics_combined.csv',True),
        'common_metrics_summary.csv':('common_metrics.csv',True),
        'score_components.csv':('score_components.csv',False),
        'component_metrics.csv':('component_metrics.csv',False),
        'component_macro.csv':('component_macro.csv',False),
        'component_attribution.csv':('component_attribution.csv',False),
        'component_subtype_metrics.csv':('component_subtype_metrics.csv',False),
        'fpr_fnr_by_product.csv':('fpr_fnr_by_product.csv',False),
        'six_metric_checks.csv':('six_metric_checks.csv',False)}
    for filename,(source,means_only) in names.items():
        rows=[]
        for key,raw in state['job_results'].items():
            dataset,shot=key.split('/')
            chosen=read_csv(Path(raw)/source)
            if means_only:chosen=[r for r in chosen if r['Category']=='Mean']
            rows.extend(dict(r,Dataset=dataset,Shot=int(shot),Seed=10) for r in chosen)
        save_rows(Path(session)/filename,rows)
    metric=read_csv(Path(session)/'six_metric_checks.csv')
    routing=[r for raw in state['job_results'].values() for r in read_csv(Path(raw)/'routing_checks.csv')]
    write_json(Path(session)/'parity_summary.json',dict(complete=True,jobs=len(state['job_results']),
        queries=len(routing),max_metric_delta_pp=max(abs(float(r['DeltaPP'])) for r in metric),
        within_inference_Q_P_maps_identical=True,historical_Q_scores_matched=True,
        historical_six_metrics_matched=True,historical_full_pixel_arrays_compared=False,
        training_started=False,parameter_search=False,
        FPR_FNR_used_for_retention=False))
    write_json(Path(session)/'diagnostic_protocol.json',PROTOCOL)
