"""Input records and result checks for the no-CRA control and five-module route."""
import math
from pathlib import Path

from fusion_ablation_utils import read_csv, read_json, write_csv
from pqa_cra_joint_utils import (
    ROOT, H_WEIGHT, REFERENCE_RUN, DUAL_RUN, SETTINGS as O_SETTINGS,
    TEST_EVALUATION, TEST_SUMMARIES, session_lock, retention,
    training_plan as original_training_plan,
    checked_training as checked_o_training,
    checked_testing as checked_o_testing,
    target_inputs,
)
from pqa_cra_fresh_dual_utils import SOURCE_RUN as O_RUN, checked_session as checked_dual_session
from rma_control_io import write_json
from rma_utils import FIELDS, digest
from rma_align_ablation_utils import DATASETS

FORMAT='adaptclip-pqa-training-routes-v1'
ROUTES=('head_control','five_scratch')
SHOTS=(1,2,4)
EXPERIMENTS=dict(head_control='O_no_CRA',five_scratch='P_five_scratch')
ENTRY_POINTS={
    'head_control':dict(train='train_pqa_head_no_cra.py',test='test_pqa_head_no_cra.py'),
    'five_scratch':dict(train='train_five_adapters_scratch.py',test='test_five_adapters_scratch.py'),
}
O_DUAL_RUN=ROOT/'results/pqa_cra_fresh_dual_output/O_fresh_dual_seed10'
CONDITIONS=('K_dual','O_full','O_fresh_dual','route_full','route_dual')
SETTINGS=dict(O_SETTINGS)
for _key in ('trainable_heads','frozen_normalization','main_output','auxiliary_output'):
    SETTINGS.pop(_key,None)
SETTINGS.update(
    selection='candidate source pixel-three category macro, then 1/2/4-shot mean; earliest maximum including epoch0',
    outputs='candidate full score/map and the same score with fixed H14 map',
    common_target_evaluation=True,
)
INITIALIZATIONS={
    'head_control':dict(candidate='H14 PQA complete local/global heads; CRA path disabled',
        trainable='entire local_adapter and global_adapter including their BN',
        frozen='CLIP, VA, TA, RMA, upstream PQA sharebn',
        head_initialization='H14',cra_initialization='disabled'),
    'five_scratch':dict(candidate='OpenAI CLIP frozen; VA/TA/PQA/RMA/CRA all freshly initialized',
        trainable='VA, TA, entire PQA including sharebn and both complete heads, RMA, CRA',
        frozen='CLIP and independent historical output donors',
        head_initialization='fresh',cra_initialization='fresh_zero_gated_seed10'),
}
NEW_FILES=('pqa_training_routes_utils.py','pqa_training_routes_model.py',
    'pqa_training_routes_train.py','pqa_training_routes_test.py','pqa_training_routes_workflow.py',
    'train_pqa_head_no_cra.py','test_pqa_head_no_cra.py',
    'train_five_adapters_scratch.py','test_five_adapters_scratch.py','run_pqa_training_comparisons.py')
ROUND_FILES=('experiment_config.json','references.csv','sample_manifest.csv','metrics_combined.csv',
    'common_metrics.csv','common_evaluation.json','image_scores.csv','history_checks.csv',
    'score_checks.csv','deltas.csv','common_deltas.csv')
NUMERICAL_TOLERANCES=dict(metric_range_atol_pp=1e-6,shared_metric_atol_pp=1e-6,
    historical_metric_atol_pp=.001,prediction_atol=1e-6,prediction_rtol=1e-5)


def valid_metric(value):
    """Accept only finite percentages, allowing rounding at the 0/100 bounds.

    Values are checked without clipping or changing the reported metrics.
    """
    try:
        value=float(value)
    except (TypeError,ValueError,OverflowError):
        return False
    tolerance=NUMERICAL_TOLERANCES['metric_range_atol_pp']
    return math.isfinite(value) and -tolerance<=value<=100+tolerance


def metric_close(left,right):
    """Compare separately aggregated metric percentages, on the 0--100 scale."""
    return (valid_metric(left) and valid_metric(right)
        and math.isclose(float(left),float(right),rel_tol=0.,
                         abs_tol=NUMERICAL_TOLERANCES['shared_metric_atol_pp']))


def prediction_close(left,right):
    """Compare finite native scalar scores, with float32 calculation tolerance."""
    try:
        left,right=float(left),float(right)
    except (TypeError,ValueError,OverflowError):
        return False
    return (math.isfinite(left) and math.isfinite(right)
        and math.isclose(left,right,rel_tol=NUMERICAL_TOLERANCES['prediction_rtol'],
                         abs_tol=NUMERICAL_TOLERANCES['prediction_atol']))


def prediction_tensors_close(left,right):
    """Check recomputed floating predictions; retain strict shape/dtype checks."""
    import torch
    return (left.shape==right.shape and left.dtype==right.dtype
        and bool(torch.isfinite(left).all()) and bool(torch.isfinite(right).all())
        and torch.allclose(left,right,atol=NUMERICAL_TOLERANCES['prediction_atol'],
                           rtol=NUMERICAL_TOLERANCES['prediction_rtol'],equal_nan=False))


def result_root(route,phase):
    return ROOT/'results'/Path(ENTRY_POINTS[route][phase]).stem


def code_hashes():
    from pqa_cra_joint_utils import code_hashes as old_hashes
    return dict(old_hashes(),**{str(ROOT/'models_test'/name):digest(ROOT/'models_test'/name)
                              for name in NEW_FILES})


def verify_plan(plan):
    if plan.get('code_sha256')!=code_hashes():
        raise ValueError('Training-route implementation changed during the campaign.')
    for name,expected in plan['input_sha256'].items():
        if digest(name)!=expected:
            raise ValueError('Training-route recorded input changed: '+name)


def training_plan(route):
    if route not in ROUTES:
        raise ValueError('Unknown training route.')
    source,split,grouped,original=original_training_plan()
    manifest=read_json(H_WEIGHT.parent/'model_manifest.json')
    plan=dict(original,format=FORMAT,experiment=EXPERIMENTS[route],route=route,
        settings=SETTINGS,initialization=INITIALIZATIONS[route],rma_spec=manifest['model_spec'],
        trainable=INITIALIZATIONS[route]['trainable'],
        numerical_tolerances=NUMERICAL_TOLERANCES,
        code_sha256=code_hashes(),source_selection_uses_target_labels=False,
        checkpoint_loading=(
            'H14 initializes the candidate PQA; CRA is disabled; other H14 adapters remain frozen'
            if route=='head_control' else
            'H14 supplies frozen CLIP/data context and historical donors only; all five candidate modules stay fresh'))
    plan.pop('initialization_by_arm',None)
    return source,split,grouped,plan


def select_source(rows):
    selected=[row for row in rows if row['Category']=='Mean' and row['Condition']=='candidate']
    if sorted(int(row['Shot']) for row in selected)!=list(SHOTS):
        raise ValueError('Source selection requires all three reference counts.')
    values=[float(row[field]) for row in selected for field in FIELDS[3:]]
    if not all(valid_metric(value) for value in values):
        raise ValueError('Invalid source pixel selection metrics.')
    return sum(values)/len(values)


def checked_training(directory,route):
    directory=Path(directory).resolve()
    directory.relative_to(result_root(route,'train').resolve())
    plan,state=read_json(directory/'campaign_config.json'),read_json(directory/'run_status.json')
    verify_plan(plan)
    if (plan.get('format')!=FORMAT or plan.get('route')!=route or plan.get('settings')!=SETTINGS
        or plan.get('initialization')!=INITIALIZATIONS[route]
        or plan.get('source_selection_uses_target_labels') is not False):
        raise ValueError('Wrong training route or saved protocol.')
    flags=('complete','frozen_integrity_passed','gradient_checks_passed',
           'epoch0_validation_passed','internal_head_bn_updates_passed')
    if not all(state.get(name) is True for name in flags) or state.get('completed_epochs')!=SETTINGS['epochs']:
        raise ValueError('Training and its integrity checks have not completed.')
    for name,key in (('training_history.csv','training_history_sha256'),
                     ('source_epoch0_metrics.csv','source_baseline_sha256'),
                     ('trainable_scope.json','trainable_scope_sha256')):
        if digest(directory/name)!=state.get(key):
            raise ValueError('Recorded training artifact changed: '+name)
    history=read_csv(directory/'training_history.csv')
    if [int(row['epoch']) for row in history]!=list(range(SETTINGS['epochs']+1)):
        raise ValueError('Incomplete training epoch/source history.')
    if any(not math.isfinite(float(row['validation_score'])) for row in history):
        raise ValueError('Nonfinite source selection history.')
    best=max(history,key=lambda row:float(row['validation_score']))
    weight=directory/'best.pth'
    if (state.get('best_epoch')!=int(best['epoch']) or state.get('best_score')!=float(best['validation_score'])
        or Path(state['selected_checkpoint']).resolve()!=weight
        or digest(weight)!=state['selected_checkpoint_sha256']):
        raise ValueError('Selected checkpoint is not the earliest source maximum.')
    scope=read_json(directory/'trainable_scope.json')
    if (scope.get('initial_state_sha256')!=state.get('initial_state_sha256')
        or scope.get('initialization')!=INITIALIZATIONS[route]
        or scope.get('full_local_head') is not True or scope.get('full_global_head') is not True
        or scope.get('full_five_modules')!=(route=='five_scratch')
        or scope.get('cra_trainable')!=(route=='five_scratch')
        or scope.get('sharebn_frozen')!=(route=='head_control')
        or scope.get('initial_head_state_sha256')!=state.get('initial_head_state_sha256')):
        raise ValueError('Training initialization and scope records differ.')
    return plan,state,dict(path=str(weight),sha256=digest(weight),epoch=state['best_epoch'],
        route=route,campaign_sha256=digest(directory/'campaign_config.json'),
        initial_state_sha256=state['initial_state_sha256'],
        initial_head_state_sha256=state['initial_head_state_sha256'],initialization=plan['initialization'])


def target_preflight():
    o_plan,o_state=checked_o_testing(O_RUN,'fresh_joint')
    _,_,donor_weight=checked_o_training(o_plan['training_run'],'fresh_joint')
    dual_plan,dual_state=read_json(O_DUAL_RUN/'campaign_config.json'),read_json(O_DUAL_RUN/'run_status.json')
    checked_dual_session(O_DUAL_RUN,dual_plan,dual_state)
    files=[O_RUN/'campaign_config.json',O_RUN/'run_status.json',
           O_DUAL_RUN/'campaign_config.json',O_DUAL_RUN/'run_status.json']
    jobs={}
    for dataset in DATASETS:
        for shot in SHOTS:
            key=f'{dataset}/{shot}'
            inputs,_,_,_,_=target_inputs(REFERENCE_RUN,DUAL_RUN,dataset,shot)
            source=Path(o_state['job_results'][key])
            dual=Path(dual_state['job_results'][key])
            for folder in (source,dual):
                for name in ('references.csv','sample_manifest.csv'):
                    if read_csv(folder/name)!=read_csv(inputs['history']/name):
                        raise ValueError('Historical benchmark input identities differ.')
                files.extend(folder/name for name in ('run_status.json','experiment_config.json','references.csv',
                    'sample_manifest.csv','metrics_combined.csv','common_metrics.csv','image_scores.csv'))
            files.extend(inputs['history']/name for name in ('experiment_config.json','references.csv',
                'sample_manifest.csv','run_status.json','input_audit.json','metrics_combined.csv','image_scores.csv'))
            files.append(inputs['meta'])
            jobs[key]=dict(queries=len(inputs['manifest']),source_o_folder=str(source),source_dual_folder=str(dual))
    return dict(jobs=jobs,donor_weight=donor_weight,reference_run=str(REFERENCE_RUN),dual_run=str(DUAL_RUN),
        o_run=str(O_RUN),o_dual_run=str(O_DUAL_RUN),
        target_input_sha256={str(path):digest(path) for path in files})


def test_plan(training_run,route):
    train,_,weight=checked_training(training_run,route)
    target=target_preflight()
    files=[Path(training_run)/name for name in ('campaign_config.json','run_status.json',
                                               'best.pth','training_history.csv','trainable_scope.json')]
    return dict(train,experiment=EXPERIMENTS[route]+'_target',training_run=str(Path(training_run).resolve()),
        weight=weight,conditions=CONDITIONS,**{key:value for key,value in target.items() if key!='target_input_sha256'},
        input_sha256=dict(train['input_sha256'],**target['target_input_sha256'],
                          **{str(path):digest(path) for path in files}))


def _metric_index(rows,conditions,classes):
    lookup={(row['Category'],row['Condition']):row for row in rows}
    if len(lookup)!=len(rows) or set(lookup)!={(category,condition) for category in (*classes,'Mean') for condition in conditions}:
        raise ValueError('Incomplete or duplicate metric condition/category coverage.')
    if any(not valid_metric(row[field]) for row in rows for field in FIELDS):
        raise ValueError('Invalid six-metric output.')
    return lookup


def compare_testing(current,historical,original_A,classes,protocol):
    table=_metric_index(current,CONDITIONS,classes)
    old=_metric_index(historical['o'],('K_dual','K_original_local','O_dual','O_full'),classes)
    dual=_metric_index(historical['dual'],('K_dual','O_full','O_fresh_dual'),classes)
    baseline={row['Category']:row for row in original_A if row['Condition']=='baseline'}
    checks,differences=[],[]
    for category in (*classes,'Mean'):
        for condition in ('K_dual','O_full','O_fresh_dual'):
            reference=old[category,condition] if condition=='O_full' else dual[category,condition]
            for field in FIELDS:
                change=float(table[category,condition][field])-float(reference[field])
                checks.append(dict(Category=category,Condition=condition,Metric=field,DeltaPP=change,
                    Passed=abs(change)<=NUMERICAL_TOLERANCES['historical_metric_atol_pp']))
        if any(not metric_close(table[category,'route_full'][field],table[category,'route_dual'][field]) for field in FIELDS[:3]):
            raise ValueError('Candidate full/dual image metrics differ.')
        if any(not metric_close(table[category,'route_dual'][field],table[category,'K_dual'][field]) for field in FIELDS[3:]):
            raise ValueError('Candidate dual localization differs from H.')
        for condition in ('route_full','route_dual'):
            references=[(name,table[category,name]) for name in ('K_dual','O_full','O_fresh_dual')]
            if protocol=='historical':
                references.append(('original_A',baseline[category]))
            if condition=='route_full':
                references.append(('route_dual',table[category,'route_dual']))
            for name,reference in references:
                change={field:float(table[category,condition][field])-float(reference[field]) for field in FIELDS}
                differences.append(dict(Category=category,Condition=condition,Comparator=name,**change,
                    ImageNet=sum(change[field] for field in FIELDS[:3]),PixelNet=sum(change[field] for field in FIELDS[3:]),
                    Net=sum(change.values())))
    return checks,differences


def verified_complete_round(folder,count):
    folder=Path(folder)
    status=read_json(folder/'run_status.json')
    flags=('complete','history_parity_passed','frozen_integrity_passed','same_H_map_passed',
           'same_route_score_passed','dual_evaluation_passed','candidate_state_unchanged_passed')
    if not all(status.get(name) is True for name in flags) or status.get('processed_queries')!=count:
        raise ValueError('Incomplete training-route test round.')
    artifacts=status.get('artifact_sha256',{})
    if not set(ROUND_FILES)<=set(artifacts):
        raise ValueError('Missing round artifact fingerprints.')
    for name,expected in artifacts.items():
        if Path(name).name!=name or digest(folder/name)!=expected:
            raise ValueError('Changed round artifact: '+name)


def summarize_testing(session,state):
    values={name:[] for name in ('metrics_combined.csv','common_metrics.csv','deltas.csv','common_deltas.csv')}
    for key,folder in state['job_results'].items():
        dataset,shot=key.split('/')
        for name,rows in values.items():
            rows.extend(dict(Dataset=dataset,Shot=int(shot),**row)
                        for row in read_csv(Path(folder)/name))
    for prefix,source in (('','metrics_combined.csv'),('common_','common_metrics.csv')):
        for filename,rows in (
            ('metrics_summary.csv',[row for row in values[source] if row['Category']=='Mean']),
            ('metrics_by_category.csv',[row for row in values[source] if row['Category']!='Mean']),
            ('deltas_by_category.csv',values['common_deltas.csv' if prefix else 'deltas.csv'])):
            write_csv(session/(prefix+filename),list(rows[0]),rows)
        retention(values['common_deltas.csv' if prefix else 'deltas.csv'],session,prefix=prefix)
        path=session/(prefix+'retention_summary.json')
        report=read_json(path)
        report['note']='Report both candidate outputs and all declines; references are the named frozen K/O outputs and historical original_A only under the historical evaluator; no per-dataset output selection.'
        write_json(path,report)
    write_json(session/'evaluation_protocols.json',TEST_EVALUATION)


def checked_testing(directory,route):
    directory=Path(directory).resolve()
    directory.relative_to(result_root(route,'test').resolve())
    plan,state=read_json(directory/'campaign_config.json'),read_json(directory/'run_status.json')
    verify_plan(plan)
    if (plan.get('route')!=route or state.get('complete') is not True
        or set(state.get('completed_jobs',[]))!=set(plan['jobs'])
        or set(state.get('job_results',{}))!=set(plan['jobs'])):
        raise ValueError('Training-route testing has not completed.')
    for key,folder in state['job_results'].items():
        Path(folder).resolve().relative_to(directory)
        verified_complete_round(folder,plan['jobs'][key]['queries'])
    summaries=state.get('summary_sha256',{})
    if set(summaries)!=set(TEST_SUMMARIES):
        raise ValueError('Incomplete test summaries.')
    for name,expected in summaries.items():
        if digest(directory/name)!=expected:
            raise ValueError('Changed test summary: '+name)
    return plan,state
