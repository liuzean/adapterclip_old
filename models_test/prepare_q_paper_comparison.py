r"""Prepare original A/Q/K/official DictAS tables from completed runs only.

No model import, training, inference, download, or historical-file mutation.
Run from the project root: python .\models_test\prepare_q_paper_comparison.py
"""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_Q = ROOT / 'results/pqa_cra_p_dual_output/Q_seed10'
DEFAULT_DICTAS = ROOT / 'Reference/DictAS/results/run_official_comparison/official_K_seed10'
DEFAULT_A = ROOT / 'results/baseline_error_rates/A_seed10'
RESULT_ROOT = ROOT / 'results' / Path(__file__).stem
DATASETS = ('Visa', 'BTAD', 'MPDD', 'SDD', 'DTD', 'part_glass')
SHOTS = (1, 2, 4)
FIELDS = ('I-AUROC', 'I-AP', 'I-F1max', 'P-AUROC', 'P-AP', 'P-F1max')
VARIANTS = ('DictAS_Kref_seg', 'DictAS_Kref_cls',
            'DictAS_Kref222_seg', 'DictAS_Kref222_cls')
A_MODEL_FIELDS = ('dataset', 'test_data_path', 'pretrained_model', 'checkpoint_path',
    'features_list', 'batch_size', 'image_size', 'n_ctx', 'seed', 'sigma', 'k_shots',
    'visual_learner', 'textual_learner', 'pq_learner', 'pq_context', 'fusion_type',
    'vl_reduction', 'pq_mid_dim')
BOUNDARY_ATOL = 1e-6
PARITY_ATOL = .001


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def write_csv(path, rows):
    if not rows:
        raise ValueError('Refuse to save an empty comparison table.')
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def path_key(path):
    return str(Path(path).resolve()).replace('\\', '/').casefold()


def raw_category(dataset, value):
    if dataset == 'BTAD':
        return {'metal1': '01', 'wood': '02', 'metal2': '03'}.get(value, value)
    return value


def valid_metrics(row):
    """Accept harmless float roundoff at 0/100; preserve original values."""
    return all(math.isfinite(float(row[field]))
               and -BOUNDARY_ATOL <= float(row[field]) <= 100 + BOUNDARY_ATOL
               for field in FIELDS)


def metric_index(rows):
    result = {row['Category']: row for row in rows}
    if len(result) != len(rows) or 'Mean' not in result or len(result) < 2:
        raise ValueError('Missing/duplicate product metrics or Mean.')
    if not all(valid_metrics(row) for row in rows):
        raise ValueError('Nonfinite or out-of-range six-metric row.')
    products = [row for row in rows if row['Category'] != 'Mean']
    for field in FIELDS:
        if abs(sum(float(row[field]) for row in products) / len(products)
               - float(result['Mean'][field])) > PARITY_ATOL:
            raise ValueError('Dataset Mean differs from category macro average.')
    return result


def reference_identity(rows, dataset):
    """Preserve within-product reference order, normalizing only known aliases."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[raw_category(dataset, row['Category'])].append(path_key(row['Image Path']))
    if len({path for paths in grouped.values() for path in paths}) != len(rows):
        raise ValueError('Duplicate reference image.')
    return dict(grouped)


def query_identity(rows, dataset):
    result = {}
    for row in rows:
        key = raw_category(dataset, row['Category']), path_key(row['Image Path'])
        label = int(row['Label'])
        if key in result or label not in (0, 1):
            raise ValueError('Duplicate query or invalid ground-truth label.')
        result[key] = label
    return result


def checked_protocol(q, other):
    keys = ('format', 'dataset_root', 'metadata', 'evaluation_size', 'metric_scale',
            'localization', 'ground_truth', 'AUROC', 'AP', 'F1max',
            'pixel_aggregation')
    if any(q[key] != other[key] for key in keys):
        raise ValueError('Common evaluation protocol differs.')
    if q['evaluation_size'] != 518 or 'average_precision_score' not in q['AP']:
        raise ValueError('Requires locked 518 evaluation and non-interpolated AP.')


def resolve_path(value):
    path = Path(value)
    return (path if path.is_absolute() else ROOT / path).resolve()


def checked_a_campaign(a_run, checked):
    """Require complete original-A native/common outputs before paper inclusion.

    Historical PR-area AP is never substituted for the independently computed
    common AP. All 18 rounds must be present even if a partial run has some
    valid rows. Fingerprints include weights, production code and raw scores.
    """
    a_run = Path(a_run).resolve()
    plan, state = (read_json(a_run / name) for name in ('campaign_config.json', 'run_status.json'))
    jobs = {f'{dataset}/{shot}' for dataset in DATASETS for shot in SHOTS}
    if (plan.get('format') != 'original-A-independent-weighted-error-v2'
            or plan.get('seed') != 10 or set(plan.get('jobs', {})) != jobs
            or state.get('complete') is not True
            or set(state.get('job_results', {})) != jobs
            or len(state.get('completed_jobs', [])) != len(jobs)
            or set(state.get('completed_jobs', [])) != jobs):
        raise ValueError('Original A common evaluation is incomplete or uses an old protocol; '
                         'finish baseline_error_rates.py for all six datasets and 1/2/4-shot.')
    required = {'six_metrics.csv', 'six_metric_checks.csv', 'fpr_fnr_by_product.csv',
                'common_metrics.csv', 'diagnostic_protocol.json', 'evaluation_protocols.json',
                'image_scores.csv'}
    if not required <= set(state.get('summary_sha256', {})):
        raise ValueError('Original A lacks common evaluation or full raw-score summary fingerprints.')
    for name in ('campaign_config.json', 'run_status.json'):
        checked(a_run / name)
    for name, expected in state['summary_sha256'].items():
        path = (a_run / name).resolve()
        path.relative_to(a_run)
        checked(path, expected)
    if not plan.get('input_sha256'):
        raise ValueError('Original A lacks locked source and weight fingerprints.')
    for name, expected in plan['input_sha256'].items():
        checked(resolve_path(name), expected)
    return a_run, plan, state


def checked_a_round(a_run, plan, state, job, q_config, q_plan, q_refs, q_queries, q_protocol,
                    q_categories, checked):
    """Read one actual original-A round after enforcing weight/ledger parity."""
    dataset, shot = job.split('/')
    folder = Path(state['job_results'][job]).resolve()
    folder.relative_to(a_run)
    status = read_json(folder / 'run_status.json')
    if (any(status.get(flag) is not True for flag in
            ('complete', 'six_metric_parity_passed', 'common_evaluation_passed'))
            or status.get('queries') != len(q_queries)):
        raise ValueError('Original A round is incomplete or failed parity: ' + job)
    required = {'experiment_config.json', 'references.csv', 'sample_manifest.csv',
                'image_scores.csv', 'image_decisions.csv', 'fpr_fnr_by_product.csv',
                'six_metrics.csv', 'six_metric_checks.csv',
                'common_metrics.csv', 'common_evaluation.json'}
    if not required <= set(status.get('artifact_sha256', {})):
        raise ValueError('Original A round lacks common/native artifacts: ' + job)
    checked(folder / 'run_status.json')
    for name, expected in status['artifact_sha256'].items():
        path = (folder / name).resolve()
        path.relative_to(folder)
        checked(path, expected)
    options = plan['jobs'][job]['options']
    config = read_json(folder / 'experiment_config.json')
    if any(set(A_MODEL_FIELDS) - set(value) for value in (options, config, q_config)):
        raise ValueError('Original A model protocol is missing required fields.')
    for key in A_MODEL_FIELDS:
        if config.get(key) != options.get(key) or config.get(key) != q_config.get(key):
            raise ValueError('Original A model or image protocol differs from locked history: ' + key)
    q_hashes = {path_key(name): sha for name, sha in q_plan['input_sha256'].items()}
    a_hashes = {path_key(name): sha for name, sha in plan['input_sha256'].items()}
    for key in ('checkpoint_path', 'pretrained_model'):
        path = path_key(config[key])
        if path not in q_hashes or a_hashes.get(path) != q_hashes[path]:
            raise ValueError('Original A weights differ from original AdaptCLIP history: ' + key)
        checked(resolve_path(config[key]), q_hashes[path])
    protocol = read_json(folder / 'common_evaluation.json')
    checked_protocol(q_protocol, protocol)
    if (tuple(protocol.get('conditions', ())) != ('original_A',)
            or protocol.get('sample_count') != len(q_queries)
            or protocol.get('same_inference') is not True):
        raise ValueError('Original A common evaluator does not cover its native full inference.')
    if reference_identity(read_csv(folder / 'references.csv'), dataset) != q_refs:
        raise ValueError('Original A normal references or within-product order differ: ' + job)
    scores = read_csv(folder / 'image_scores.csv')
    if (query_identity(scores, dataset) != q_queries
            or any(not math.isfinite(float(row['Score'])) for row in scores)):
        raise ValueError('Original A raw image scores, query identities or labels differ: ' + job)
    manifest = [dict(row, Label=int(row['Sample Type'] == 'Anomaly'))
                for row in read_csv(folder / 'sample_manifest.csv')]
    if query_identity(manifest, dataset) != q_queries:
        raise ValueError('Original A test manifest differs: ' + job)
    table = read_csv(folder / 'common_metrics.csv')
    if any(row.get('Condition') != 'original_A' for row in table):
        raise ValueError('Original A common table contains a different output condition.')
    if set(metric_index(table)) != set(q_categories):
        raise ValueError('Original A category coverage differs from Q.')
    native = metric_index(read_csv(folder / 'six_metrics.csv'))
    if set(native) != set(q_categories):
        raise ValueError('Original A native category coverage differs from Q.')
    checks = read_csv(folder / 'six_metric_checks.csv')
    expected_pairs = {(category, field) for category in q_categories for field in FIELDS}
    if (len(checks) != len(expected_pairs)
            or {(row['Category'], row['Metric']) for row in checks} != expected_pairs
            or any(row['Passed'].lower() != 'true' or not math.isfinite(float(row['DeltaPP']))
                   or abs(float(row['DeltaPP'])) > PARITY_ATOL for row in checks)):
        raise ValueError('Original A native six metrics changed from historical baseline.')
    rows = [dict(Method='original_A', Dataset=dataset, Shot=int(shot), Seed=10,
        ReferenceProtocol='K_fixed_seed10', TrainingSource='mvtec',
        InputSize=518, EvaluationSize=518, Category=row['Category'],
        **{f: float(row[f]) for f in FIELDS}, Source=str(folder / 'common_metrics.csv')) for row in table]
    audit = dict(Dataset=dataset, Shot=int(shot), Variant='original_A',
        Queries=len(q_queries), References=sum(len(v) for v in q_refs.values()),
        SameReferences=True, SameQueriesAndLabels=True, SameCommonEvaluator=True,
        KBridgeMaxMetricDeltaPP='', Source=str(folder))
    return rows, audit


def collect(q_run, dictas_run, a_run=None):
    """Validate complete coverage, saved hashes, protocols and sample identities."""
    q_plan, q_state = (read_json(q_run / name) for name in ('campaign_config.json', 'run_status.json'))
    d_plan, d_state = (read_json(dictas_run / name) for name in ('campaign_config.json', 'run_status.json'))
    jobs = [f'{dataset}/{shot}' for dataset in DATASETS for shot in SHOTS]
    if (q_state.get('complete') is not True or set(q_state.get('job_results', {})) != set(jobs)
            or q_plan.get('seed') != 10 or q_plan['p_weight']['epoch'] != 14
            or q_plan['donor_weight']['epoch'] != 15 or d_state.get('complete') is not True):
        raise ValueError('Requires completed locked Q and official DictAS campaigns.')
    locked = {}

    def checked(path, expected=None):
        value = digest(path)
        if expected is not None and value != expected:
            raise ValueError('Saved artifact fingerprint differs: ' + str(path))
        locked[str(path)] = value

    for directory in (q_run, dictas_run):
        for name in ('campaign_config.json', 'run_status.json'):
            checked(directory / name)
    for name, expected in q_state['summary_sha256'].items():
        checked(q_run / name, expected)
    a_source = checked_a_campaign(a_run, checked) if a_run is not None else None
    rows, historical, audits = [], [], []
    for dataset in DATASETS:
        for shot in SHOTS:
            job = f'{dataset}/{shot}'
            q_folder = Path(q_state['job_results'][job]).resolve()
            q_folder.relative_to(q_run)
            q_status = read_json(q_folder / 'run_status.json')
            if not all(value is True for key, value in q_status.items()
                       if key == 'complete' or key.endswith('_passed')):
                raise ValueError('Q round is incomplete or failed parity: ' + job)
            for name, expected in q_status['artifact_sha256'].items():
                checked(q_folder / name, expected)
            q_refs = reference_identity(read_csv(q_folder / 'references.csv'), dataset)
            q_scores = read_csv(q_folder / 'image_scores.csv')
            q_queries = query_identity(q_scores, dataset)
            q_protocol = read_json(q_folder / 'common_evaluation.json')
            checked(q_folder / 'common_evaluation.json')
            if len(q_queries) != q_status['processed_queries']:
                raise ValueError('Q query coverage differs: ' + job)
            if any(len(refs) != shot for refs in q_refs.values()):
                raise ValueError('Q reference shot count differs: ' + job)
            common = read_csv(q_folder / 'common_metrics.csv')
            q_indices = {}
            for condition, method in (('Q', 'Q'), ('K_dual', 'K_dual')):
                selected = [r for r in common if r['Condition'] == condition]
                q_indices[method] = metric_index(selected)
                for row in selected:
                    rows.append(dict(Method=method, Dataset=dataset, Shot=shot, Seed=10,
                        ReferenceProtocol='K_fixed_seed10', TrainingSource='mvtec',
                        InputSize=518, EvaluationSize=518, Category=row['Category'],
                        **{f: float(row[f]) for f in FIELDS}, Source=str(q_folder / 'common_metrics.csv')))
            if a_source is not None:
                added, audit = checked_a_round(*a_source, job,
                    read_json(q_folder / 'experiment_config.json'), q_plan, q_refs, q_queries,
                    q_protocol, q_indices['Q'], checked)
                rows.extend(added)
                audits.append(audit)
            # Original A remains separate: its old PR-integral AP is not converted.
            original_folder = Path(q_plan['reference_run']) / dataset / f'{shot}shot_seed10'
            original_state = read_json(original_folder / 'run_status.json')
            checked(original_folder / 'metrics_combined.csv',
                    original_state['H_output_sha256']['metrics_combined.csv'])
            for condition, method in (('baseline', 'original_A'), ('H', 'H')):
                selected = [r for r in read_csv(original_folder / 'metrics_combined.csv')
                            if r['Condition'] == condition]
                metric_index(selected)
                for row in selected:
                    historical.append(dict(Method=method, Dataset=dataset, Shot=shot,
                        Category=row['Category'], **{f: float(row[f]) for f in FIELDS},
                        Source=str(original_folder / 'metrics_combined.csv')))
            for condition, method in (('Q', 'Q'), ('K_dual', 'K_dual')):
                for row in read_csv(q_folder / 'metrics_combined.csv'):
                    if row['Condition'] == condition:
                        historical.append(dict(Method=method, Dataset=dataset, Shot=shot,
                            Category=row['Category'], **{f: float(row[f]) for f in FIELDS},
                            Source=str(q_folder / 'metrics_combined.csv')))
            for variant in ('K', *VARIANTS):
                key = f'{job}/{variant}'
                record = d_state['completed'].get(key)
                if record is None or record['role'] != 'common_six':
                    raise ValueError('Missing matched-reference external job: ' + key)
                folder = Path(record['output']).resolve()
                folder.relative_to(dictas_run)
                status = read_json(folder / 'run_status.json')
                if status.get('complete') is not True:
                    raise ValueError('External common job incomplete: ' + key)
                for name, expected in record['artifacts'].items():
                    path = (folder / name).resolve()
                    path.relative_to(dictas_run)
                    checked(path, expected)
                checked_protocol(q_protocol, read_json(folder / 'common_evaluation.json'))
                if reference_identity(read_csv(folder / 'references.csv'), dataset) != q_refs:
                    raise ValueError('Normal reference identity/order differs: ' + key)
                if query_identity(read_csv(folder / 'common_image_scores.csv'), dataset) != q_queries:
                    raise ValueError('Test query identity/label differs: ' + key)
                table = read_csv(folder / 'common_metrics.csv')
                index = metric_index(table)
                if set(index) != set(q_indices['Q']):
                    raise ValueError('External category coverage differs: ' + key)
                config = read_json(folder / 'experiment_config.json')
                expected_seed = 222 if '222' in variant else 10
                if variant == 'K':
                    errors = [abs(float(index[category][f]) - float(q_indices['K_dual'][category][f]))
                              for category in index for f in FIELDS]
                    if max(errors) > PARITY_ATOL:
                        raise ValueError('Historical K bridge differs from Q common K metrics.')
                else:
                    source = 'mvtec' if dataset == 'Visa' else 'visa'
                    if config['seed'] != expected_seed or config['image_size'] != 336:
                        raise ValueError('External input size or seed differs.')
                    expected_weight = d_plan['weights'][source]['path']
                    if path_key(config['checkpoint_path']) != path_key(expected_weight):
                        raise ValueError('Wrong official source-domain checkpoint.')
                    for row in table:
                        rows.append(dict(Method=variant, Dataset=dataset, Shot=shot, Seed=expected_seed,
                            ReferenceProtocol='K_fixed_seed10', TrainingSource=source,
                            InputSize=336, EvaluationSize=518, Category=row['Category'],
                            **{f: float(row[f]) for f in FIELDS}, Source=str(folder / 'common_metrics.csv')))
                audits.append(dict(Dataset=dataset, Shot=shot, Variant=variant,
                    Queries=len(q_queries), References=sum(len(v) for v in q_refs.values()),
                    SameReferences=True, SameQueriesAndLabels=True, SameCommonEvaluator=True,
                    KBridgeMaxMetricDeltaPP=max(errors) if variant == 'K' else '', Source=str(folder)))
    return rows, historical, audits, locked, q_plan


def comparisons(rows):
    """Always compare all 18 conditions and report each mode/seed separately."""
    means = [row for row in rows if row['Category'] == 'Mean']
    index = {(row['Method'], row['Dataset'], row['Shot']): row for row in means}
    methods = tuple(dict.fromkeys(row['Method'] for row in means))
    expected = {(method, dataset, shot) for method in methods for dataset in DATASETS for shot in SHOTS}
    if len(index) != len(means) or set(index) != expected:
        raise ValueError('Incomplete or duplicate six-dataset metric grid.')
    gaps, macro = [], []
    for method in methods:
        for shot in SHOTS:
            selected = [index[method, dataset, shot] for dataset in DATASETS]
            macro.append(dict(Method=method, Shot=shot,
                **{f: sum(float(row[f]) for row in selected) / 6 for f in FIELDS}))
            if method == 'Q':
                continue
            for dataset in DATASETS:
                ours, other = index['Q', dataset, shot], index[method, dataset, shot]
                change = {f: float(ours[f]) - float(other[f]) for f in FIELDS}
                gaps.append(dict(Comparator=method, Dataset=dataset, Shot=shot, **change,
                    ImageNet=sum(change[f] for f in FIELDS[:3]),
                    PixelNet=sum(change[f] for f in FIELDS[3:]), Net=sum(change.values()),
                    SixMetricAverageDeltaPP=sum(change.values()) / 6))
    summaries = []
    for method in methods:
        if method == 'Q':
            continue
        for shot in SHOTS:
            selected = [row for row in gaps if row['Comparator'] == method and row['Shot'] == shot]
            summaries.append(dict(Comparator=method, Shot=shot,
                **{f: sum(row[f] for row in selected) / 6 for f in FIELDS},
                SixMetricAverageDeltaPP=sum(row['Net'] for row in selected) / 36,
                PositiveDatasets=sum(row['Net'] > 0 for row in selected),
                NegativeDatasets=sum(row['Net'] < 0 for row in selected),
                Note=('Same common evaluation, MVTec source and 518 input' if method in ('original_A','K_dual')
                      else 'Same evaluation protocol; source-domain training and input resolutions differ')))
    return means, macro, gaps, summaries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--q_run', default=str(DEFAULT_Q))
    parser.add_argument('--dictas_run', default=str(DEFAULT_DICTAS))
    parser.add_argument('--a_run', help='Completed baseline_error_rates.py v2 run; '
                        'auto-use results/baseline_error_rates/A_seed10 when present.')
    args = parser.parse_args(argv)
    q_run, d_run = resolve_path(args.q_run), resolve_path(args.dictas_run)
    a_candidate = resolve_path(args.a_run) if args.a_run is not None else DEFAULT_A
    onsite = a_candidate if args.a_run is not None or a_candidate.exists() else None
    rows, historical, audit, locked, q_plan = collect(q_run, d_run, a_run=onsite)
    has_a = any(row['Method'] == 'original_A' for row in rows)
    means, macro, gaps, summaries = comparisons(rows)
    historical_means = [r for r in historical if r['Category'] == 'Mean']
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    output = RESULT_ROOT / ('Q_locked_seed10_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(exist_ok=False)
    for name, values in (('common_metrics_by_category.csv', rows), ('common_metrics_by_dataset.csv', means),
                         ('common_six_dataset_means.csv', macro), ('Q_minus_comparators_by_dataset.csv', gaps),
                         ('Q_minus_comparators_six_dataset_mean.csv', summaries),
                         ('historical_internal_metrics_by_category.csv', historical),
                         ('historical_internal_metrics_by_dataset.csv', historical_means),
                         ('identity_and_protocol_checks.csv', audit)):
        write_csv(output / name, values)
    notes = dict(complete=has_a, available_methods_complete=True,
        original_A_common_included=has_a, pending_methods=[] if has_a else ['original_A'],
        preparation_only=True, inference_or_training_started=False,
        datasets=DATASETS, shots=SHOTS, metrics=FIELDS, metric_scale='0-100 percentage points',
        common_AP='sklearn average_precision_score; no historical PR-integral AP substitution',
        historical_AP='original trapezoidal PR area; kept in separate internal tables',
        reference_protocol='K fixed seed10 identities and within-product order for all methods, including DictAS seed222',
        source_training='Original A/Q/K: MVTec; official DictAS: MVTec for VisA, VisA for the other five targets',
        model_input_sizes=dict(original_A=518, Q=518, K_dual=518, DictAS=336), evaluation_size=518,
        model_selection='No target condition chooses among DictAS cls/seg or seeds; every mode is reported separately',
        source_q_run=str(q_run), source_dictas_run=str(d_run),
        source_A_run=str(onsite) if onsite is not None else None,
        Q_output_definition=q_plan['output_definition'],
        external_published_numbers_included=False, inference_repeated=False,
        gaps=['Source training is not identical across methods.',
              'Q is a post-observation combination and uses O/P adapter parameter sets.',
              'Single K reference ledger does not establish reference or training-seed stability.',
              *([] if has_a else ['Original A common metrics are pending; run baseline_error_rates.py before claiming a complete baseline comparison.']),
              'These are local official-weight results on accepted local splits, not copied paper table results.'],
        input_sha256=locked, script_sha256=digest(__file__))
    (output / 'protocol_and_sources.json').write_text(json.dumps(notes, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# 固定Q同协议六指标对照', '',
        ('已纳入原A、Q、K及官方DictAS权重结果，原A共同六指标来自同一次原生推理的独立评价。'
         if has_a else '当前整理Q、K及官方DictAS已有结果，原A共同评价仍待补齐，本表不是完整的最终基线对照。')
        + '没有启动训练或推理。', '',
        '共同评价使用518网格、原始元数据掩码和非插值AP；参考图身份、产品内顺序、测试图片与标签逐项核对。'
        'DictAS分类与分割模式分别报告，seed222也使用K的同一批seed10参考图。', '',
        '## Q相对各参照的六集六指标平均差', '',
        '单位为百分点；括号表示六指标差值总和为正的数据集数量。', '',
        '| 参照 | 1-shot | 2-shot | 4-shot |', '|---|---:|---:|---:|']
    for method in (*(['original_A'] if has_a else []), 'K_dual', *VARIANTS):
        selected = [row for row in summaries if row['Comparator'] == method]
        lines.append('| ' + method + ' | ' + ' | '.join(
            f"{row['SixMetricAverageDeltaPP']:+.3f}（{row['PositiveDatasets']}/6）" for row in selected) + ' |')
    lines += ['', '## 解释边界', '',
        '这里统一的是目标域评价、参考图和查询；训练源域并不完全相同。原A/Q/K均来自MVTec训练，'
        'DictAS按官方权重设置：测VisA用MVTec训练，测其余五集用VisA训练。输入尺寸原A/Q/K为518，DictAS为336。', '',
        '原A与H的历史PR曲线积分AP单独列在historical_internal开头的表里，不能与common表的非插值AP混算。'
        + ('本次原A共同评价另有原始逐图分数、完整参考图台账及原生六指标一致性核对。'
           if has_a else '原A完成baseline_error_rates.py后，重新运行本脚本即可补入，未捏造或转换历史AP。'), '',
        '此处是本地官方权重、共同参考图、约定本地划分的重测表，不是论文原表。'
        '分类模式与分割模式没有按数据集挑优，也没有把两种模式的优势指标拼成一行。', '',
        'Q相对DictAS的逐指标差值见Q_minus_comparators_six_dataset_mean.csv；逐数据集差值见'
        'Q_minus_comparators_by_dataset.csv。全部六项指标、正负变化均保留。', '',
        '运行指令：python .\\models_test\\prepare_q_paper_comparison.py。每次生成新的时间编号目录。']
    (output / 'comparison_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(dict(output=str(output), checked_jobs=len(audit),
        locked_files=len(locked), original_A_common_included=has_a,
        complete_baseline_comparison=has_a, common_dataset_rows=len(means), summary=summaries), ensure_ascii=False))
    return output


if __name__ == '__main__':
    main()
