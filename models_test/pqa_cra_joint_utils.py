"""Experiment O: full PQA heads versus full heads plus CRA, standard-library contracts."""
import math
from pathlib import Path
from contextlib import contextmanager
import os

from cra_utils import source_plan, checked_checkpoint, code_hashes as inherited_hashes
from cra_dual_output_utils import CRA_SHA
from fusion_ablation_utils import read_json, read_csv, write_csv
from h_inference import WEIGHT_SHA
from pqa_local_control_utils import target_inputs
from rma_align_ablation_utils import DATASETS, metric_index
from rma_control_io import write_json
from rma_utils import FIELDS, digest

ROOT = Path(__file__).resolve().parents[1]
H_WEIGHT = ROOT/'results/train_rma_scratch_new/mvtec_seed10/best.pth'
CRA_WEIGHT = ROOT/'results/train_cra/mvtec_seed10/best.pth'
REFERENCE_RUN = ROOT/'results/rma_score_coordination_inference/experiment_H_inference_seed10'
DUAL_RUN = ROOT/'results/cra_dual_output/K_dual_seed10'
FORMAT = 'adaptclip-pqa-full-heads-cra-v2'
ARMS = ('head_only', 'joint', 'fresh_joint')
SHOTS = (1, 2, 4)
CONDITIONS = ('K_dual', 'K_original_local', 'O_dual', 'O_full')
ENTRY_POINTS = {
    'head_only': dict(train='train_pqa_head_control.py', test='test_pqa_head_control.py'),
    'joint': dict(train='train_pqa_cra_joint.py', test='test_pqa_cra_joint.py'),
    'fresh_joint': dict(train='train_pqa_cra_fresh.py', test='test_pqa_cra_fresh.py'),
}
INITIALIZATIONS = dict(
    head_only='H14 complete PQA heads; frozen copy of the selected CRA9',
    joint='H14 complete PQA heads; selected CRA9 jointly fine-tuned',
    fresh_joint='H14 complete PQA heads; new zero-gated CRA jointly trained from stage epoch1')
TEST_EVALUATION = dict(
    historical='unchanged AdaptCLIP Evaluator: trapezoidal PR area for AP',
    common='sklearn average_precision_score with the DictAS common evaluation definitions',
    evaluation_size=518, image_scores='identical native scores for both evaluators',
    masks='original metadata masks: binarize >0, PIL bilinear resize, then >0.5',
    source_selection='historical evaluator only; unchanged source checkpoint selection')
TEST_SUMMARIES = ('metrics_summary.csv','metrics_by_category.csv','deltas_by_category.csv',
    'retention_by_shot.csv','retention_summary.json','common_metrics_summary.csv',
    'common_metrics_by_category.csv','common_deltas_by_category.csv',
    'common_retention_by_shot.csv','common_retention_summary.json','evaluation_protocols.json')
SETTINGS = dict(seed=10, epochs=15, batch_size=2, accumulation=4, optimizer='adamw',
    learning_rate=.0001, betas=[.9, .999], weight_decay=.0001, gradient_clip=1.,
    num_workers=0, train_reference_shots=[1, 2, 4], fusion_weight=1.,
    train_local_fraction=.25, deploy_local_fraction=.125, sigma=4,
    trainable_heads='entire shared local_adapter and entire shared global_adapter, including internal BN',
    frozen_normalization='original PQA sharebn parameters and buffers',
    loss='unchanged K joint_losses: branch CE/Focal/Dice plus 25% four-branch ALIGN fusion supervision',
    selection='O_dual source pixel-three-metric category macro then 1/2/4-shot mean; earliest maximum including epoch0',
    main_output='original frozen K image score plus adapted 12.5% localization',
    auxiliary_output='adapted .75*SE25+.25*G0 image score plus same adapted 12.5% localization')
NEW_FILES = ('pqa_cra_joint_utils.py', 'pqa_cra_joint_model.py', 'pqa_cra_joint_evaluation.py',
    'pqa_cra_joint_train.py', 'pqa_cra_joint_test.py', 'train_pqa_head_control.py',
    'test_pqa_head_control.py', 'train_pqa_cra_joint.py', 'test_pqa_cra_joint.py',
    'pqa_cra_joint_workflow.py', 'run_pqa_cra_controls.py', 'pqa_cra_joint_pipeline.py',
    'pqa_common_metrics.py', 'train_pqa_cra_fresh.py', 'test_pqa_cra_fresh.py',
    'run_pqa_cra_initializations.py')


def result_root(arm, phase=None):
    if phase is None:
        stems={Path(v).stem for entries in ENTRY_POINTS.values() for v in entries.values()}
        if arm not in stems:raise ValueError('Unknown O entry-point stem.')
        return ROOT/'results'/arm
    return ROOT/'results'/Path(ENTRY_POINTS[arm][phase]).stem


@contextmanager
def session_lock(directory):
    """Hold a nonblocking process lock only on this new O session."""
    path=Path(directory)/'.o_session.lock'
    with path.open('a+b') as handle:
        handle.seek(0,os.SEEK_END)
        if not handle.tell():handle.write(b'0');handle.flush()
        handle.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError('This O session is already in use: '+str(directory)) from error
        try:yield
        finally:
            handle.seek(0)
            if os.name=='nt':
                msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(handle.fileno(),fcntl.LOCK_UN)


def code_hashes():
    return dict(inherited_hashes(), **{str(ROOT/'models_test'/n):digest(ROOT/'models_test'/n) for n in NEW_FILES},
                **{str(ROOT/'models_test/rma_joint_utils.py'):digest(ROOT/'models_test/rma_joint_utils.py')})


def verify_plan(plan):
    if plan['code_sha256'] != code_hashes():
        raise ValueError('Experiment O implementation changed; do not mix campaigns.')
    for path, sha in plan['input_sha256'].items():
        if digest(path) != sha:
            raise ValueError('Locked O input changed: '+path)


def training_plan():
    source, split, grouped, original = source_plan(H_WEIGHT)
    _, status, sha = checked_checkpoint(CRA_WEIGHT)
    if sha != CRA_SHA or status['best_epoch'] != 9:
        raise ValueError('O requires the fixed H14 and CRA9 weights.')
    paths = [CRA_WEIGHT, *(CRA_WEIGHT.parent/n for n in
        ('campaign_config.json','run_status.json','training_history.csv','source_H_metrics.csv'))]
    plan = dict(original, experiment='O', code_sha256=code_hashes(), settings=SETTINGS,
        cra_checkpoint=str(CRA_WEIGHT), cra_checkpoint_sha256=CRA_SHA,
        input_sha256=dict(original['input_sha256'], **{str(p):digest(p) for p in paths}),
        trainable='entire original PQA local/global heads; CRA additionally trainable in joint/fresh_joint',
        initialization_by_arm=INITIALIZATIONS, target_evaluation=TEST_EVALUATION,
        source_selection_uses_target_labels=False)
    return source, split, grouped, plan


def select_source(rows):
    means = [r for r in rows if r['Category']=='Mean' and r['Condition']=='O_dual']
    if sorted(int(r.get('Shot',r.get('shot'))) for r in means) != list(SHOTS):
        raise ValueError('Source selection requires all three shots.')
    values = [float(r[f]) for r in means for f in FIELDS[3:]]
    if not all(math.isfinite(v) and -1e-8<=v<=100+1e-8 for v in values):
        raise ValueError('Nonfinite or out-of-range source metrics.')
    return sum(values)/len(values)


def checked_training(directory, arm):
    directory = Path(directory).resolve()
    directory.relative_to(result_root(arm,'train').resolve())
    plan, state = read_json(directory/'campaign_config.json'), read_json(directory/'run_status.json')
    verify_plan(plan)
    if plan['arm']!=arm or plan['settings']!=SETTINGS:
        raise ValueError('Wrong O arm or settings.')
    if not all(state.get(k) is True for k in
        ('complete','frozen_integrity_passed','gradient_checks_passed','epoch0_identity_passed','internal_head_bn_updates_passed')):
        raise ValueError('O training/checks have not completed.')
    if state.get('completed_epochs')!=15:
        raise ValueError('O requires the completed 15-epoch budget.')
    scope_path=directory/'trainable_scope.json'
    if digest(scope_path)!=state.get('trainable_scope_sha256'):
        raise ValueError('O trainable scope or initial head/CRA record changed.')
    scope=read_json(scope_path)
    initial_fields=('initial_head_state_sha256','initial_cra_state_sha256',
                    'head_initialization','cra_initialization')
    expected_cra='fresh_zero_gated_seed10' if arm=='fresh_joint' else 'selected_CRA9'
    if (any(scope.get(key)!=state.get(key) for key in initial_fields)
        or scope.get('head_initialization')!='H14' or scope.get('cra_initialization')!=expected_cra
        or scope.get('cra_trainable')!=(arm!='head_only')
        or scope.get('initial_state_sha256')!=state.get('initial_state_sha256')):
        raise ValueError('O initialization or trainable scope does not match its arm.')
    if any(not isinstance(state.get(key),str) or len(state[key])!=64
           for key in initial_fields[:2]):
        raise ValueError('Missing O complete-head or CRA initialization fingerprints.')
    history = read_csv(directory/'training_history.csv')
    if ([int(r['epoch']) for r in history]!=list(range(16))
        or digest(directory/'training_history.csv')!=state['training_history_sha256']
        or digest(directory/'source_unadapted_metrics.csv')!=state['source_baseline_sha256']):
        raise ValueError('Missing, edited or incomplete source history.')
    if any(not math.isfinite(float(r['validation_score'])) for r in history):
        raise ValueError('Nonfinite source selection history.')
    best = max(history,key=lambda r:float(r['validation_score']))
    weight = directory/'best.pth'
    if (state['best_epoch']!=int(best['epoch']) or state['best_score']!=float(best['validation_score'])
        or digest(weight)!=state['selected_checkpoint_sha256']
        or Path(state['selected_checkpoint']).resolve()!=weight):
        raise ValueError('Selected weight does not match earliest source maximum.')
    return plan,state,dict(path=str(weight),sha256=digest(weight),epoch=state['best_epoch'],arm=arm,
        campaign_sha256=digest(directory/'campaign_config.json'),initial_state_sha256=state['initial_state_sha256'],
        **{key:state[key] for key in initial_fields})


def test_plan(training_run, arm):
    train, _, weight = checked_training(training_run,arm)
    paths = [Path(training_run)/n for n in ('campaign_config.json','run_status.json','best.pth','training_history.csv')]
    paths.append(DUAL_RUN/'run_status.json')
    jobs = {}
    for dataset in DATASETS:
        for shot in SHOTS:
            inputs, folder, _, _, _ = target_inputs(REFERENCE_RUN,DUAL_RUN,dataset,shot)
            paths += [folder/n for n in ('run_status.json','experiment_config.json','references.csv',
                'sample_manifest.csv','metrics_combined.csv','image_scores.csv')]
            paths += [inputs['history']/n for n in ('experiment_config.json','references.csv','sample_manifest.csv',
                'run_status.json','input_audit.json','metrics_combined.csv','image_scores.csv')]
            paths += [inputs['meta']]
            jobs[f'{dataset}/{shot}'] = dict(queries=len(inputs['manifest']))
    return dict(train,experiment='O_target',training_run=str(Path(training_run).resolve()),
        training_checkpoint_sha256=weight['sha256'],weight=weight,jobs=jobs,
        reference_run=str(REFERENCE_RUN),dual_run=str(DUAL_RUN),
        input_sha256=dict(train['input_sha256'], **{str(p):digest(p) for p in paths}))


def verified_complete(folder, count):
    folder = Path(folder)
    status = read_json(folder/'run_status.json')
    if not all(status.get(k) is True for k in
        ('complete','history_parity_passed','fixed_K_image_passed','frozen_integrity_passed',
         'same_local_maps_passed','dual_evaluation_passed')):
        raise ValueError('Incomplete O test round or failed checks.')
    if status.get('processed_queries')!=count:
        raise ValueError('Incomplete query coverage.')
    required = {'experiment_config.json','references.csv','sample_manifest.csv','metrics_combined.csv',
        'image_scores.csv','history_checks.csv','deltas.csv',
        'common_metrics.csv','common_evaluation.json','common_deltas.csv'}
    artifacts = status.get('artifact_sha256',{})
    if not required <= artifacts.keys(): raise ValueError('Missing O test artifact receipts.')
    for name,sha in artifacts.items():
        if Path(name).name!=name or digest(folder/name)!=sha:
            raise ValueError('Changed O test artifact: '+name)


def checked_testing(directory, arm):
    directory = Path(directory).resolve()
    directory.relative_to(result_root(arm,'test').resolve())
    plan,state = read_json(directory/'campaign_config.json'),read_json(directory/'run_status.json')
    verify_plan(plan)
    if (plan['arm']!=arm or state.get('complete') is not True
        or set(state['completed_jobs'])!=set(plan['jobs']) or set(state['job_results'])!=set(plan['jobs'])):
        raise ValueError('O testing is not fully complete.')
    for key,folder in state['job_results'].items():
        Path(folder).resolve().relative_to(directory)
        verified_complete(folder,plan['jobs'][key]['queries'])
    summaries=state.get('summary_sha256',{})
    if set(summaries)!=set(TEST_SUMMARIES):
        raise ValueError('Missing historical/common O test summary fingerprints.')
    for name,sha in summaries.items():
        if Path(name).name!=name or digest(directory/name)!=sha:
            raise ValueError('O test summary changed.')
    return plan,state


def compare(table, historical, original, classes):
    fresh = metric_index(table,CONDITIONS,classes)
    old = metric_index(historical,('H','K_CRA','K_dual'),classes)
    base = metric_index(original,('baseline','H'),classes)
    checks,deltas = [],[]
    for category in (*classes,'Mean'):
        for condition,donor in (('K_dual','K_dual'),('K_original_local','K_CRA')):
            for metric in FIELDS:
                change = float(fresh[category,condition][metric])-float(old[category,donor][metric])
                checks.append(dict(Category=category,Condition=condition,Metric=metric,DeltaPP=change,
                    Passed=math.isfinite(change) and abs(change)<=.001))
        for metric in FIELDS[:3]:
            if float(fresh[category,'O_dual'][metric])!=float(fresh[category,'K_dual'][metric]):
                raise ValueError('O_dual changed fixed K image metrics.')
        for metric in FIELDS[3:]:
            if float(fresh[category,'O_dual'][metric])!=float(fresh[category,'O_full'][metric]):
                raise ValueError('O output modes have different localization metrics.')
        for condition in ('O_dual','O_full'):
            references = [('K_dual',fresh[category,'K_dual']),
                ('K_original_local',fresh[category,'K_original_local']),('original_A',base[category,'baseline'])]
            if condition=='O_full': references.append(('O_dual',fresh[category,'O_dual']))
            for name,reference in references:
                change = {f:float(fresh[category,condition][f])-float(reference[f]) for f in FIELDS}
                deltas.append(dict(Category=category,Condition=condition,Comparator=name,**change,
                    ImageNet=sum(change[f] for f in FIELDS[:3]),PixelNet=sum(change[f] for f in FIELDS[3:]),Net=sum(change.values())))
    return checks,deltas


def compare_common(table, classes):
    """Compare only common-evaluator rows from the very same inference.

    Historical original-A AP is deliberately excluded: that AP uses PR area,
    whereas these rows use non-interpolated sklearn average precision.
    """
    fresh = metric_index(table, CONDITIONS, classes)
    deltas = []
    for category in (*classes, 'Mean'):
        for field in FIELDS[:3]:
            if float(fresh[category, 'O_dual'][field]) != float(fresh[category, 'K_dual'][field]):
                raise ValueError('Common O_dual metrics changed the frozen K image scores.')
        for field in FIELDS[3:]:
            if float(fresh[category, 'O_dual'][field]) != float(fresh[category, 'O_full'][field]):
                raise ValueError('Common O output modes must have identical pixel metrics.')
        for condition in ('O_dual', 'O_full'):
            references = [('K_dual', fresh[category, 'K_dual']),
                          ('K_original_local', fresh[category, 'K_original_local'])]
            if condition == 'O_full':
                references.append(('O_dual', fresh[category, 'O_dual']))
            for name, reference in references:
                change = {field: float(fresh[category, condition][field]) - float(reference[field])
                          for field in FIELDS}
                deltas.append(dict(Category=category, Condition=condition, Comparator=name, **change,
                    ImageNet=sum(change[field] for field in FIELDS[:3]),
                    PixelNet=sum(change[field] for field in FIELDS[3:]), Net=sum(change.values())))
    return deltas


def retention(rows,output,prefix=''):
    by_shot,overall = [],[]
    for condition,comparator in sorted({(r['Condition'],r['Comparator']) for r in rows}):
        passed=0
        for shot in SHOTS:
            selected=[r for r in rows if r['Condition']==condition and r['Comparator']==comparator
                and int(r['Shot'])==shot and r['Category']=='Mean']
            if len(selected)!=6 or {r['Dataset'] for r in selected}!=set(DATASETS):
                raise ValueError('Cannot judge retention on incomplete six-dataset results.')
            values=[float(r['Net']) for r in selected]
            good,net=sum(v>0 for v in values),sum(values)
            keep=good>=3 and net>0;passed+=int(keep)
            by_shot.append(dict(Condition=condition,Comparator=comparator,Shot=shot,
                PositiveDatasets=good,NetPP=net,Pass=keep))
        overall.append(dict(Condition=condition,Comparator=comparator,PassingShots=passed,Retain=passed>=2))
    write_csv(output/(prefix+'retention_by_shot.csv'),list(by_shot[0]),by_shot)
    write_json(output/(prefix+'retention_summary.json'),dict(results=overall,
        note='Report both modes and declines; full-head control and K_dual are direct references; no per-dataset output selection.'))


def summarize(session,state):
    metrics,differences,common,common_differences=[],[],[],[]
    for key,folder in state['job_results'].items():
        dataset,shot=key.split('/')
        for filename,collection in (('metrics_combined.csv',metrics),('deltas.csv',differences),
                                    ('common_metrics.csv',common),('common_deltas.csv',common_differences)):
            collection.extend(dict(Dataset=dataset,Shot=int(shot),**r) for r in read_csv(Path(folder)/filename))
    for filename,rows in (('metrics_summary.csv',[r for r in metrics if r['Category']=='Mean']),
        ('metrics_by_category.csv',[r for r in metrics if r['Category']!='Mean']),('deltas_by_category.csv',differences)):
        write_csv(session/filename,list(rows[0]),rows)
    retention(differences,session)
    for filename, rows in (
        ('common_metrics_summary.csv', [r for r in common if r['Category']=='Mean']),
        ('common_metrics_by_category.csv', [r for r in common if r['Category']!='Mean']),
        ('common_deltas_by_category.csv', common_differences)):
        write_csv(session/filename, list(rows[0]), rows)
    retention(common_differences,session,prefix='common_')
    write_json(session/'evaluation_protocols.json', TEST_EVALUATION)


def compare_arms(control_test,joint_test,output):
    left,ls=checked_testing(control_test,'head_only')
    right,rs=checked_testing(joint_test,'joint')
    lp,_,lw=checked_training(left['training_run'],'head_only')
    rp,_,rw=checked_training(right['training_run'],'joint')
    if ({k:v for k,v in lp.items() if k!='arm'}!={k:v for k,v in rp.items() if k!='arm'}
        or lw['initial_state_sha256']!=rw['initial_state_sha256']):
        raise ValueError('The two O arms did not share the same initialization and training protocol.')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    _compare_test_tables(left,ls,right,rs,'head_only','joint',output,'joint_minus_head_only.csv')
    write_json(output/'comparison_inputs.json',dict(head_only=str(control_test),joint=str(joint_test),
        head_only_checkpoint=lw,joint_checkpoint=rw,initialization_matched=True,settings=SETTINGS))


def _compare_test_tables(left,ls,right,rs,left_name,right_name,output,filename):
    """Compare both evaluators separately without mixing their AP definitions."""
    if set(left['jobs']) != set(right['jobs']):
        raise ValueError('O comparison target condition coverage differs.')
    for source,prefix in (('metrics_combined.csv',''),('common_metrics.csv','common_')):
        rows=[]
        for key in left['jobs']:
            dataset,shot=key.split('/')
            a={(r['Category'],r['Condition']):r for r in read_csv(Path(ls['job_results'][key])/source)}
            b={(r['Category'],r['Condition']):r for r in read_csv(Path(rs['job_results'][key])/source)}
            if a.keys()!=b.keys():
                raise ValueError('O arm category/condition coverage differs.')
            for (category,condition),row in b.items():
                if condition not in ('O_dual','O_full'):
                    continue
                change={field:float(row[field])-float(a[category,condition][field]) for field in FIELDS}
                rows.append(dict(Dataset=dataset,Shot=int(shot),Category=category,
                    Condition=right_name+'_'+condition,Comparator=left_name+'_'+condition,**change,
                    ImageNet=sum(change[field] for field in FIELDS[:3]),
                    PixelNet=sum(change[field] for field in FIELDS[3:]),Net=sum(change.values())))
        write_csv(output/(prefix+filename),list(rows[0]),rows)
        retention(rows,output,prefix=prefix)


def compare_initializations(joint_test,fresh_test,output):
    """Compare warm CRA9 and new CRA while keeping H14 full-head initialization.

    Both new stages last 15 epochs, but the warm route has an earlier CRA-only
    training stage. This is a comparison of the complete initialization routes,
    not a claim that their accumulated training budgets are equal.
    """
    left,ls=checked_testing(joint_test,'joint')
    right,rs=checked_testing(fresh_test,'fresh_joint')
    lp,_,lw=checked_training(left['training_run'],'joint')
    rp,_,rw=checked_training(right['training_run'],'fresh_joint')
    if {k:v for k,v in lp.items() if k!='arm'}!={k:v for k,v in rp.items() if k!='arm'}:
        raise ValueError('Warm/fresh comparison changed the common source, episodes or settings.')
    scopes=[read_json(Path(plan['training_run'])/'trainable_scope.json') for plan in (left,right)]
    head_hashes=[scope.get('initial_head_state_sha256') for scope in scopes]
    if not all(isinstance(value,str) and len(value)==64 for value in head_hashes) or head_hashes[0]!=head_hashes[1]:
        raise ValueError('Warm/fresh complete PQA heads did not start from the same H14 state.')
    if lw['initial_state_sha256']==rw['initial_state_sha256']:
        raise ValueError('Fresh CRA unexpectedly has the same full initialization as CRA9.')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    _compare_test_tables(left,ls,right,rs,'joint','fresh_joint',output,'fresh_minus_warm.csv')
    write_json(output/'comparison_inputs.json',dict(joint=str(joint_test),fresh_joint=str(fresh_test),
        joint_checkpoint=lw,fresh_joint_checkpoint=rw,heads_initialization_matched=True,
        initial_head_state_sha256=head_hashes[0],settings=SETTINGS,
        fresh_cra='new zero-gated CRA; full PQA heads inherited from H14',
        warm_cra_selected_epoch=9,warm_cra_prior_training_budget=15,
        new_stage_epochs_each=15,total_training_budget_matched=False,
        note='Initialization-route evidence only; both routes retain fixed original K image scores for O_dual.'))
