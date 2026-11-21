"""Original A with separate image-error diagnostics; native test.py stays unchanged.

Default: six datasets, then 1/2/4-shot for each dataset, seed10. Each round
owns a subprocess. Only after native six-metric evaluation finishes do we select
the diagnostic threshold minimizing .8*FNR+.2*FPR for each product. The same
unchanged predictions also receive a separate Q/DictAS common evaluation.
"""
import argparse
from collections import Counter
import importlib.util
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / 'models_test'):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from baseline_error_utils import summarize_image_scores
from fusion_ablation_utils import new_directory, read_csv, read_json, write_csv
from rma_control_io import write_json
from rma_utils import cleanup, digest, run_child

DATASETS = ('Visa', 'BTAD', 'MPDD', 'SDD', 'DTD', 'part_glass')
SHOTS = (1, 2, 4)
FIELDS = ('I-AUROC', 'I-AP', 'I-F1max', 'P-AUROC', 'P-AP', 'P-F1max')
RESULT_ROOT = ROOT / 'results' / Path(__file__).stem
HISTORY = ROOT / 'results/pqa_cra_p_dual_output/Q_seed10'
MODEL_KEYS = ('dataset', 'test_data_path', 'pretrained_model', 'checkpoint_path',
    'features_list', 'batch_size', 'image_size', 'n_ctx', 'seed', 'sigma', 'k_shots',
    'visual_learner', 'textual_learner', 'pq_learner', 'pq_context', 'fusion_type',
    'vl_reduction', 'pq_mid_dim')
ROUND_FILES = ('experiment_config.json', 'references.csv', 'sample_manifest.csv',
    'image_scores.csv', 'image_decisions.csv', 'fpr_fnr_by_product.csv',
    'six_metrics.csv', 'six_metric_checks.csv', 'common_metrics.csv', 'common_evaluation.json')
SUMMARY_FILES = ('six_metrics.csv', 'six_metric_checks.csv', 'fpr_fnr_by_product.csv',
    'common_metrics.csv', 'diagnostic_protocol.json', 'evaluation_protocols.json', 'image_scores.csv')
EVALUATION_PROTOCOLS = dict(
    historical='six_metrics.csv: untouched original Evaluator, including trapezoidal PR-area AP',
    common='common_metrics.csv: same complete scores/maps, sklearn non-interpolated AP; Q/DictAS definitions',
    errors='fpr_fnr_by_product.csv: independent .8*FNR+.2*FPR threshold selection',
    saved_scores='image_scores.csv: full-precision original final continuous image scores, before diagnostic thresholding',
    common_condition='original_A', evaluation_size=518,
    changes_to_native_predictions=False, changes_to_original_six_metrics=False,
    same_inference=True)
THRESHOLD_RULE = dict(objective='.8*FNR+.2*FPR', fnr_weight=.8, fpr_weight=.2,
    scope='per model/dataset/product/shot on known-label test images',
    decision='score >= threshold means anomaly (positive=1)',
    ties='lower FNR, then lower FPR, then largest candidate threshold',
    dataset_average='unweighted product macro mean; do not average thresholds',
    role='offline diagnostic only; no changes to native six metrics or training',
    unknown_images='test-optimal rates do not guarantee rates on unlabeled future images')


def absolute(value):
    value = Path(value).expanduser()
    return (value if value.is_absolute() else ROOT / value).resolve()


def identity(category, path):
    return str(category), os.path.normcase(str(absolute(path)))


def save_rows(path, rows):
    if not rows:
        raise ValueError('Cannot save an empty diagnostic table: ' + str(path))
    write_csv(path, list(rows[0]), rows)


def baseline_source_files():
    """Fingerprint the untouched production inference/evaluation implementation."""
    files = [ROOT / 'test.py']
    for name in ('adaptcliplib', 'dataset', 'tools', 'metrics'):
        files.extend(sorted((ROOT / name).rglob('*.py')))
    return files


def preflight(history, datasets=DATASETS, shots=SHOTS):
    """Resolve original A's exact weights, references and six-metric comparators."""
    history = absolute(history)
    state = read_json(history / 'run_status.json')
    if state.get('complete') is not True:
        raise ValueError('Requires a completed Q run for fixed references and A comparisons.')
    for name, sha in state['summary_sha256'].items():
        if digest(history / name) != sha:
            raise ValueError('Q summary changed: ' + name)
    jobs, locked = {}, {}
    means = read_csv(history / 'metrics_by_category.csv') + read_csv(history / 'metrics_summary.csv')
    deltas = read_csv(history / 'deltas_by_category.csv')
    for dataset in datasets:
        for shot in shots:
            key = f'{dataset}/{shot}'
            folder = Path(state['job_results'][key]).resolve()
            folder.relative_to(history)
            status = read_json(folder / 'run_status.json')
            if not status.get('complete'):
                raise ValueError('Incomplete Q reference round: ' + key)
            for name, sha in status['artifact_sha256'].items():
                if digest(folder / name) != sha:
                    raise ValueError('Q round artifact changed: ' + str(folder / name))
            config = read_json(folder / 'experiment_config.json')
            options = {name: config[name] for name in MODEL_KEYS}
            if (options['seed'] != 10 or options['k_shots'] != shot
                    or any(options[name] is not True for name in
                           ('visual_learner', 'textual_learner', 'pq_learner', 'pq_context'))):
                raise ValueError('Unexpected original-A model protocol: ' + key)
            for name in ('test_data_path', 'pretrained_model', 'checkpoint_path'):
                options[name] = str(absolute(options[name]))
            manifest = read_csv(folder / 'sample_manifest.csv')
            references = read_csv(folder / 'references.csv')
            metadata = read_json(Path(options['test_data_path']) / 'meta.json')
            queries = [row for rows in metadata['test'].values() for row in rows]
            expected_query = [(r['cls_name'], identity(r['cls_name'],
                Path(options['test_data_path']) / r['img_path'])[1], int(r['anomaly'])) for r in queries]
            saved_query = [(r['Category'], identity(r['Category'], r['Image Path'])[1],
                            int(r['Sample Type'] == 'Anomaly')) for r in manifest]
            if expected_query != saved_query or len(set((a,b) for a,b,_ in saved_query)) != len(saved_query):
                raise ValueError('Q query/label ledger differs from full test metadata: ' + key)
            labels = Counter((category,label) for category,_,label in saved_query)
            categories = list(metadata['test'])
            if any(not labels[category,label] for category in categories for label in (0,1)):
                raise ValueError('FPR/FNR require both true labels in every product: ' + key)
            if Counter(r['Category'] for r in references) != Counter({c:shot for c in categories}):
                raise ValueError('Q reference count differs from shots: ' + key)
            q_metrics = {r['Category']:r for r in means if r['Dataset']==dataset
                         and int(r['Shot'])==shot and r['Condition']=='Q'}
            a_deltas = {r['Category']:r for r in deltas if r['Dataset']==dataset
                        and int(r['Shot'])==shot and r['Comparator']=='original_A'}
            if set(q_metrics) != set(categories + ['Mean']) or set(a_deltas) != set(q_metrics):
                raise ValueError('Missing original-A six-metric comparator: ' + key)
            baseline = {c:{f:float(q_metrics[c][f])-float(a_deltas[c][f]) for f in FIELDS}
                        for c in q_metrics}
            jobs[key] = dict(dataset=dataset, shot=shot, options=options,
                history_folder=str(folder), categories=categories, queries=len(manifest),
                original_A_metrics=baseline)
            files = [folder / name for name in ('experiment_config.json','references.csv',
                     'sample_manifest.csv','image_scores.csv')]
            files += [Path(options[name]) for name in ('pretrained_model','checkpoint_path')]
            files += [Path(options['test_data_path']) / 'meta.json']
            for path in files:
                if not path.is_file():
                    raise FileNotFoundError(path)
                if str(path) not in locked:
                    locked[str(path)] = digest(path)
    for path in [*baseline_source_files(), history/'run_status.json',
                 history/'deltas_by_category.csv',history/'metrics_by_category.csv',
                 history/'metrics_summary.csv',Path(__file__),Path(__file__).with_name('baseline_error_utils.py'),
                 Path(__file__).with_name('pqa_common_metrics.py')]:
        locked[str(path)] = digest(path)
    return dict(format='original-A-independent-weighted-error-v2', seed=10,
        datasets=list(datasets),shots=list(shots),history_run=str(history),jobs=jobs,
        six_metrics=list(FIELDS),threshold_rule=THRESHOLD_RULE,evaluation_protocols=EVALUATION_PROTOCOLS,
        historical_metric_atol_pp=.001,input_sha256=locked)


def verify_inputs(plan):
    if (plan.get('format') != 'original-A-independent-weighted-error-v2'
            or plan['threshold_rule'] != THRESHOLD_RULE
            or plan.get('evaluation_protocols') != EVALUATION_PROTOCOLS):
        raise ValueError('Diagnostic protocol changed; start a new run.')
    for name, sha in plan['input_sha256'].items():
        if digest(name) != sha:
            raise ValueError('A locked model, source code or input changed: ' + name)


def plain_list(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu()
    return value.tolist() if hasattr(value, 'tolist') else list(value)


class BaselineCapture:
    """Observe original datasets and evaluator returns without altering predictions."""
    def __init__(self, job, common=None, score_output=None):
        self.job, self.scores, self.metrics = job, None, []
        self.common, self.score_output = common, score_output
        folder = Path(job['history_folder'])
        self.expected_references = read_csv(folder / 'references.csv')
        self.expected_queries = read_csv(folder / 'sample_manifest.csv')
        self.references = self.queries = None

    def prompt_factory(self, original):
        def construct(*args, **kwargs):
            data = original(*args, **kwargs)
            rows = data.prompt_data_all
            if any(int(row['anomaly']) != 0 for row in rows):
                raise ValueError('Original sampler selected a non-normal reference.')
            self.references = [{'Category':r['cls_name'],
                'Image Path':str(Path(data.root)/r['img_path'])} for r in rows]
            if [identity(r['Category'],r['Image Path']) for r in self.references] != [
                    identity(r['Category'],r['Image Path']) for r in self.expected_references]:
                raise ValueError('Original A reference identities differ from Q/K history.')
            return data
        return construct

    def query_factory(self, original):
        def construct(*args, **kwargs):
            data = original(*args, **kwargs)
            self.queries = [{'Category':r['cls_name'],
                'Image Path':str(Path(data.root)/r['img_path']),
                'Sample Type':'Anomaly' if int(r['anomaly']) else 'Normal'} for r in data.data_all]
            actual = [(identity(r['Category'],r['Image Path']),r['Sample Type']) for r in self.queries]
            expected = [(identity(r['Category'],r['Image Path']),r['Sample Type']) for r in self.expected_queries]
            if actual != expected:
                raise ValueError('Original A test sample identities, order or labels differ.')
            return data
        return construct

    def evaluator_class(self, original):
        observer = self
        class CaptureEvaluator(original):
            def run(self, results, cls_name, logger=None):
                # The original evaluator completes all six metrics FIRST.
                values = super().run(results, cls_name, logger)
                if set(values) != set(FIELDS):
                    raise ValueError('Native evaluator returned an unexpected metric set.')
                observer.metrics.append(dict(Category=cls_name,
                    **{name:float(values[name])*100 for name in FIELDS}))
                if observer.scores is None:
                    columns = [plain_list(results[name]) for name in
                               ('cls_names','query_paths','gt_anomalys','pr_anomalys')]
                    if any(len(column)!=observer.job['queries'] for column in columns):
                        raise ValueError('Native image-score coverage differs from test manifest.')
                    observer.scores = [dict(Dataset=observer.job['dataset'],Shot=observer.job['shot'],
                        Seed=10,Category=str(category),**{'Image Path':str(path)},
                        Label=int(label),Score=float(score))
                        for category,path,label,score in zip(*columns)]
                    actual=[(identity(r['Category'],r['Image Path']),r['Label']) for r in observer.scores]
                    expected=[(identity(r['Category'],r['Image Path']),int(r['Sample Type']=='Anomaly'))
                              for r in observer.expected_queries]
                    if actual != expected:
                        raise ValueError('Native image scores do not match fixed query truth labels.')
                    if observer.score_output is not None:
                        # Persist native scores even if a later pixel evaluator fails.
                        save_rows(observer.score_output,observer.scores)
                if observer.common is not None:
                    observer.add_common_category(results,cls_name)
                return values
        return CaptureEvaluator

    def add_common_category(self, results, category):
        """Evaluate an unchanged category after its native six metrics finish.

        Copy only this category's CPU arrays. Never retain GPU tensors, replace
        masks/maps, choose a threshold, or feed common results into native metrics.
        """
        import numpy as np
        selected=results['cls_names']==category
        def array(name,binary=False):
            value=results[name][selected]
            if hasattr(value,'detach'):
                value=value.detach()
                if binary:value=value>.5
                return value.cpu().numpy()
            return np.asarray(value)>.5 if binary else np.asarray(value)
        paths=plain_list(results['query_paths'][selected])
        labels,scores=array('gt_anomalys'),array('pr_anomalys')
        maps,masks=array('pr_masks'),array('gt_masks',binary=True)
        if maps.ndim==4 and maps.shape[1]==1:maps=maps[:,0]
        if masks.ndim==4 and masks.shape[1]==1:masks=masks[:,0]
        self.common.add_category(category,paths,labels,
            [('original_A',maps,scores)],expected_masks=masks)


def observed_test(original, args, capture):
    """Process-local observation only; restore all module attributes on any exit."""
    previous = {name:getattr(original,name) for name in ('Evaluator','Dataset','PromptDataset')}
    try:
        original.Evaluator = capture.evaluator_class(previous['Evaluator'])
        original.Dataset = capture.query_factory(previous['Dataset'])
        original.PromptDataset = capture.prompt_factory(previous['PromptDataset'])
        original.setup_seed(args.seed)
        original.test(args)
    finally:
        for name,value in previous.items():
            setattr(original,name,value)


def native_six_metrics(capture):
    categories = capture.job['categories']
    if [row['Category'] for row in capture.metrics] != categories or capture.scores is None:
        raise ValueError('Native evaluator did not cover every product exactly once.')
    rows = [dict(row) for row in capture.metrics]
    if any(not math.isfinite(row[f]) or not -1e-6 <= row[f] <= 100+1e-6 for row in rows for f in FIELDS):
        raise ValueError('Nonfinite or invalid native metric; floating boundary tolerance is 1e-6 pp.')
    rows.append(dict(Category='Mean',**{f:sum(r[f] for r in rows)/len(rows) for f in FIELDS}))
    checks=[]
    for row in rows:
        for field in FIELDS:
            expected=capture.job['original_A_metrics'][row['Category']][field]
            delta=row[field]-expected
            checks.append(dict(Category=row['Category'],Metric=field,Actual=row[field],
                HistoricalOriginalA=expected,DeltaPP=delta,Passed=abs(delta)<=.001))
    return rows,checks


def worker(session, plan, key, output):
    output.mkdir(parents=True,exist_ok=False)
    job=plan['jobs'][key]
    status=dict(complete=False,dataset=job['dataset'],shot=job['shot'],phase='initializing')
    write_json(output/'run_status.json',status)
    try:
        verify_inputs(plan)
        from pqa_common_metrics import CommonMetrics
        spec=importlib.util.spec_from_file_location('_original_A_for_error_diagnostics',ROOT/'test.py')
        original=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        args=SimpleNamespace(**job['options'],save_path=str(output/'native'),eval_metrics=list(FIELDS),class_name=None)
        write_json(output/'experiment_config.json',dict(vars(args),threshold_rule=THRESHOLD_RULE,
            output_only=True,history_folder=job['history_folder'],native_entry=str(ROOT/'test.py'),
            evaluation_protocols=EVALUATION_PROTOCOLS))
        if args.image_size != 518:
            raise ValueError('Original A common comparison requires the locked 518 evaluation grid.')
        common=CommonMetrics(args.test_data_path,output,('original_A',),image_size=518)
        capture=BaselineCapture(job,common=common,score_output=output/'image_scores.csv')
        status.update(phase='native_inference_and_six_metrics')
        write_json(output/'run_status.json',status)
        observed_test(original,args,capture)
        status.update(phase='independent_error_statistics')
        write_json(output/'run_status.json',status)
        native,checks=native_six_metrics(capture)
        save_rows(output/'six_metrics.csv',native)
        save_rows(output/'six_metric_checks.csv',checks)
        save_rows(output/'image_scores.csv',capture.scores)
        common.finish()
        definition=read_json(output/'common_evaluation.json')
        definition.update(historical_metrics='six_metrics.csv retains the original Evaluator, including PR-integral AP',
                          original_native_entry=str(ROOT/'test.py'))
        write_json(output/'common_evaluation.json',definition)
        save_rows(output/'references.csv',capture.references)
        save_rows(output/'sample_manifest.csv',capture.queries)
        decisions,products=summarize_image_scores(capture.scores)
        save_rows(output/'image_decisions.csv',decisions)
        save_rows(output/'fpr_fnr_by_product.csv',products)
        if not all(row['Passed'] for row in checks):
            raise ValueError('A six-metric historical parity check failed; saved diagnostics for inspection.')
        verify_inputs(plan)
        status.update(complete=True,phase='completed',queries=len(capture.scores),
            references_match=True,queries_match=True,six_metric_parity_passed=True,common_evaluation_passed=True,
            artifact_sha256={name:digest(output/name) for name in ROUND_FILES})
        write_json(output/'run_status.json',status)
    except BaseException as error:
        status.update(complete=False,error=str(error) or type(error).__name__)
        write_json(output/'run_status.json',status)
        raise
    finally:
        cleanup()


def verified_round(folder, job):
    folder=Path(folder)
    status=read_json(folder/'run_status.json')
    if (not status.get('complete') or not status.get('six_metric_parity_passed')
            or not status.get('common_evaluation_passed')
            or status.get('queries') != job['queries'] or set(status.get('artifact_sha256',{}))!=set(ROUND_FILES)):
        raise ValueError('Original A diagnostic round is incomplete: '+str(folder))
    for name,sha in status['artifact_sha256'].items():
        if digest(folder/name)!=sha:
            raise ValueError('Saved diagnostic artifact changed: '+str(folder/name))


def summarize(session,state):
    for filename in ('six_metrics.csv','six_metric_checks.csv','fpr_fnr_by_product.csv',
                     'common_metrics.csv','image_scores.csv'):
        rows=[]
        for key,folder in state['job_results'].items():
            dataset,shot=key.split('/')
            rows.extend(dict(row,Dataset=dataset,Shot=int(shot),Seed=10)
                        for row in read_csv(Path(folder)/filename))
        save_rows(session/filename,rows)
    write_json(session/'diagnostic_protocol.json',THRESHOLD_RULE)
    write_json(session/'evaluation_protocols.json',EVALUATION_PROTOCOLS)


def existing_error_reports(plan,session):
    """Offline K/Q statistics from their saved native scores; no model imports."""
    verify_inputs(plan)
    session.mkdir(parents=True,exist_ok=True)
    all_products=[]
    for key,job in plan['jobs'].items():
        source=read_csv(Path(job['history_folder'])/'image_scores.csv')
        for condition in ('K_dual','Q'):
            rows=[dict(Dataset=job['dataset'],Shot=job['shot'],Seed=10,Condition=condition,
                Category=r['Category'],**{'Image Path':r['Image Path']},Label=int(r['Label']),
                Score=float(r[condition])) for r in source]
            decisions,products=summarize_image_scores(rows)
            folder=session/condition/job['dataset']/f"{job['shot']}shot_seed10"
            folder.mkdir(parents=True,exist_ok=False)
            save_rows(folder/'image_scores.csv',rows)
            save_rows(folder/'image_decisions.csv',decisions)
            save_rows(folder/'fpr_fnr_by_product.csv',products)
            all_products.extend(dict(r,Dataset=job['dataset'],Shot=job['shot'],Seed=10,
                                     Condition=condition) for r in products)
    save_rows(session/'fpr_fnr_by_product.csv',all_products)
    write_json(session/'diagnostic_protocol.json',THRESHOLD_RULE)
    write_json(session/'run_status.json',dict(complete=True,mode='offline_K_Q_only',
        original_A_pending=True,history_run=plan['history_run'],conditions=['K_dual','Q'],
        jobs=len(plan['jobs']),input_sha256=plan['input_sha256']))


def parse_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--status',help='Show saved dataset/shot progress only; do not run a model.')
    mode.add_argument('--resume_from',help='Verify completed rounds and resume the saved schedule.')
    mode.add_argument('--dry_run',action='store_true',help='Validate all local paths and preview the schedule.')
    mode.add_argument('--prepare_existing',action='store_true',help='Only compute K/Q error rates from saved scores; no inference.')
    parser.add_argument('--history_run',default=str(HISTORY))
    parser.add_argument('--datasets',choices=DATASETS,nargs='+',default=list(DATASETS))
    parser.add_argument('--shots',type=int,choices=SHOTS,nargs='+',default=list(SHOTS))
    for name in ('session','key','output'):
        parser.add_argument('--_'+name,help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    tokens=sys.argv[1:] if argv is None else argv
    if args.resume_from and any(t.startswith('--') and t.split('=',1)[0]!='--resume_from' for t in tokens):
        parser.error('Resume accepts --resume_from alone; the saved settings remain locked.')
    if len(set(args.datasets))!=len(args.datasets) or len(set(args.shots))!=len(args.shots):
        parser.error('Repeated datasets or shots are not allowed.')
    hidden=[getattr(args,'_'+name) is not None for name in ('session','key','output')]
    if any(hidden) and not all(hidden):
        parser.error('Incomplete internal worker parameters.')
    return args


def main(argv=None):
    args=parse_args(argv)
    if args.status:
        session=absolute(args.status);session.relative_to(RESULT_ROOT)
        state=read_json(session/'run_status.json')
        print('只显示保存进度，不启动模型，也不判断进程是否仍在运行。')
        print('当前数据集/shot：',state.get('current'),'；已完成：',len(state.get('completed_jobs',[])))
        print('完成状态：',state.get('complete'),'；结果目录：',session)
        if state.get('error'):print('错误/中断：',state['error'])
        return
    if args._session:
        session=absolute(args._session);session.relative_to(RESULT_ROOT)
        output=absolute(args._output);output.relative_to(session)
        plan=read_json(session/'campaign_config.json')
        worker(session,plan,args._key,output)
        return
    if args.resume_from:
        session=absolute(args.resume_from);session.relative_to(RESULT_ROOT)
        plan=read_json(session/'campaign_config.json');state=read_json(session/'run_status.json')
    else:
        plan=preflight(args.history_run,args.datasets,args.shots)
        if args.dry_run:
            print('原A：固定原epoch15权重，seed=10；独立统计0.8*FNR+0.2*FPR。')
            for index,key in enumerate(plan['jobs'],1):print(f"[{index}/{len(plan['jobs'])}] {key}")
            print('预检通过；未加载模型，未执行推理，未创建测试结果目录。')
            return
        if args.prepare_existing:
            session=new_directory(RESULT_ROOT,'offline_K_Q_seed10')
            existing_error_reports(plan,session)
            print('K/Q独立误检漏检统计完成；原A待运行：',session)
            return
        session=new_directory(RESULT_ROOT,'A_seed10')
        state=dict(complete=False,current=None,completed_jobs=[],job_results={})
        write_json(session/'campaign_config.json',plan)
        write_json(session/'run_status.json',state)
    try:
        verify_inputs(plan)
        for key,job in plan['jobs'].items():
            state.update(complete=False,current=dict(dataset=job['dataset'],shot=job['shot']))
            previous=state['job_results'].get(key)
            if previous and (Path(previous)/'run_status.json').is_file() and read_json(Path(previous)/'run_status.json').get('complete'):
                Path(previous).resolve().relative_to(session)
                verified_round(previous,job)
                if key not in state['completed_jobs']:state['completed_jobs'].append(key)
                continue
            parent=session/job['dataset'];parent.mkdir(parents=True,exist_ok=True)
            output=parent/f"{job['shot']}shot_seed10"
            number=2
            while output.exists():
                output=parent/f"{job['shot']}shot_seed10_run{number:02d}";number+=1
            state['job_results'][key]=str(output)
            if key in state['completed_jobs']:state['completed_jobs'].remove(key)
            state.pop('error',None)
            write_json(session/'run_status.json',state)
            print(f"原A独立误检漏检统计：{job['dataset']}，{job['shot']}-shot",flush=True)
            try:
                run_child([sys.executable,'-u',str(Path(__file__).resolve()),'--_session',str(session),
                           '--_key',key,'--_output',str(output)])
            finally:
                cleanup()
            verified_round(output,job)
            state['completed_jobs'].append(key)
            write_json(session/'run_status.json',state)
            print('本轮已完成，子进程已退出并释放CPU/GPU资源。',flush=True)
        summarize(session,state)
        verify_inputs(plan)
        state.update(complete=True,current=None,
                     summary_sha256={name:digest(session/name) for name in SUMMARY_FILES})
        state.pop('error',None)
        write_json(session/'run_status.json',state)
        print('原A六数据集独立误检漏检统计完成：',session,flush=True)
    except BaseException as error:
        state.update(complete=False,error=str(error) or type(error).__name__)
        write_json(session/'run_status.json',state)
        print('运行停止，后续条件未启动。当前数据集/shot：',state.get('current'),
              '；总记录：',session,'；错误：',state['error'],flush=True)
        raise


if __name__=='__main__':
    main()
