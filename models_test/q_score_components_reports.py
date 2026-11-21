"""Saved-score reports for the fixed Q scoring path, without choosing outputs.

The scheduler can import this module without loading NumPy, sklearn or PyTorch.
Calling ``analyze_scores`` evaluates existing image-score components; it never
loads a model, changes predictions, searches mixing weights or selects a winner.
All metric/error rates and AUROC contributions are in percentage points.
"""
import math
import ntpath
from collections import defaultdict

from baseline_error_utils import summarize_image_scores


DEFAULT_COMPONENTS = ('G0', 'L25_Max', 'SE25', 'Q_final')
IMAGE_FIELDS = ('I-AUROC', 'I-AP', 'I-F1max')
ERROR_FIELDS = ('FPR', 'FNR', 'WeightedError')
COUNT_FIELDS = ('NormalCount', 'AnomalyCount', 'TN', 'FP', 'FN', 'TP')
CONTEXT_FIELDS = ('Dataset', 'Shot', 'Seed')
METRIC_DEFINITION = 'Common image metrics: sklearn AUROC, non-interpolated AP and PR-curve F1max'
ATTRIBUTION_NOTE = ('Anomaly and normal image rows describe two decompositions of the same pairs; '
                    'sum each axis separately, never add both. Ranking association is not an internal-module causal proof.')


def _validated(rows, component_fields):
    """Copy a single dataset/shot/seed table and validate its scalar contracts."""
    fields = tuple(component_fields)
    if (not fields or len(set(fields)) != len(fields)
            or any(not isinstance(field, str) or not field for field in fields)
            or 'Q_final' not in fields):
        raise ValueError('Unique component fields must include the fixed Q_final reference.')
    source = [dict(row) for row in rows]
    if not source:
        raise ValueError('Cannot report an empty Q component score table.')
    required = {*CONTEXT_FIELDS, 'Category', 'Image Path', 'Label', *fields}
    seen = set()
    for row in source:
        if required - set(row):
            raise ValueError('Missing Q component score columns: ' + ', '.join(sorted(required - set(row))))
        if not isinstance(row['Category'], str) or not row['Category'].strip() or row['Category'] in ('AVG', 'Mean'):
            raise ValueError('Product Category must be nonempty and cannot be AVG or Mean.')
        path = str(row['Image Path'])
        if not path.strip():
            raise ValueError('Every tested image needs its original Image Path.')
        identity = (row['Category'], ntpath.normcase(ntpath.normpath(path)))
        if identity in seen:
            raise ValueError('Duplicate product/image in Q diagnostic scores: ' + str(identity))
        seen.add(identity)
        try:
            label = float(row['Label'])
            if not math.isfinite(label) or label not in (0., 1.):
                raise ValueError('Image Label must be binary 0/1.')
            row['Label'] = int(label)
            for field in fields:
                row[field] = float(row[field])
                if not math.isfinite(row[field]):
                    raise ValueError('Q score component must be finite: ' + field)
        except (TypeError, OverflowError) as error:
            raise ValueError('Q labels and score components must be finite numbers.') from error
    for field in CONTEXT_FIELDS:
        if len({str(row[field]) for row in source}) != 1:
            raise ValueError('Report each Dataset/Shot/Seed condition separately: ' + field)
    return source, fields, {field: source[0][field] for field in CONTEXT_FIELDS}


def _pair_errors(labels, values, q_values):
    """Count image-rank errors against Q with bounded normal-image chunks.

    For each normal/anomalous pair an inversion costs 1, equal scores cost .5.
    The returned per-image errors are supplied on each of the two independent
    decomposition axes. Only the small image-score matrix is compared; there
    are no pixel maps. Chunking avoids allocating a whole Nnormal x Nanomaly
    matrix for unusually large categories.
    """
    import numpy as np
    normal = np.flatnonzero(labels == 0)
    anomaly = np.flatnonzero(labels == 1)
    n, p = len(normal), len(anomaly)
    current_normal, q_normal = np.zeros(n), np.zeros(n)
    current_anomaly, q_anomaly = np.zeros(p), np.zeros(p)
    new_errors = repaired = 0.
    for start in range(0, n, 128):
        stop = min(start + 128, n)
        a = values[normal[start:stop], None]
        b = values[anomaly][None, :]
        qa = q_values[normal[start:stop], None]
        qb = q_values[anomaly][None, :]
        error = (a > b).astype(float) + .5 * (a == b)
        q_error = (qa > qb).astype(float) + .5 * (qa == qb)
        current_normal[start:stop] = error.sum(axis=1)
        q_normal[start:stop] = q_error.sum(axis=1)
        current_anomaly += error.sum(axis=0)
        q_anomaly += q_error.sum(axis=0)
        difference = q_error - error
        new_errors += float(np.maximum(difference, 0).sum())
        repaired += float(np.maximum(-difference, 0).sum())
    return dict(normal=normal, anomaly=anomaly,
                current_normal=current_normal, current_anomaly=current_anomaly,
                q_normal=q_normal, q_anomaly=q_anomaly,
                QNewErrorPairWeight=new_errors, QRepairedPairWeight=repaired,
                ComponentErrorPairWeight=float(current_anomaly.sum()),
                QErrorPairWeight=float(q_anomaly.sum()), TotalPairs=n*p)


def analyze_scores(rows, component_fields=DEFAULT_COMPONENTS):
    """Return scalar metric, auxiliary error and ranking tables for fixed Q.

    Args:
        rows: Mappings for exactly one Dataset/Shot/Seed. Each image requires
            Category, Image Path, Label and every requested continuous component.
            Other columns are retained in the per-image decisions table.
        component_fields: Ordered fixed component names, including Q_final.

    Returns a dict of CSV-ready row lists:
        components_metrics: Per-product common image metrics, plus independently
            chosen auxiliary FPR/FNR working points. No winner/retention field.
        macro: One Category=Mean row/component, equal weight per product; blank
            count/threshold cells, never pooled labels or averaged thresholds.
        decisions: All native image-score columns and each component's diagnostic
            Threshold, Prediction and ErrorType. Inputs are not modified.
        ranking_cases: Per-image within-product rank errors, on separate normal
            and anomaly axes, and each component's AUROC contribution versus Q.
        component_attribution: Pairwise inversion changes relative to Q_final.
        subtype_metrics: Each anomalous path-parent subtype against all normal
            product images; FPR/FNR use the whole-product threshold without a
            separately optimized subtype threshold.

    These metrics diagnose fixed outputs only. Errors do not enter the original
    six-metric retention rule. A component with a higher metric is not selected
    for deployment; no labels are used to tune the Q scoring formula.
    """
    source, fields, context = _validated(rows, component_fields)
    import numpy as np
    from pqa_common_metrics import binary_metrics

    groups = {}
    for row in source:
        groups.setdefault(row['Category'], []).append(row)
    result = {name: [] for name in ('components_metrics', 'macro', 'decisions',
                                   'ranking_cases', 'component_attribution', 'subtype_metrics')}
    # This existing independent threshold helper validates both tested classes.
    for component in fields:
        values = [dict(row, Score=row[component]) for row in source]
        decisions, errors = summarize_image_scores(values)
        error_index = {row['Category']: row for row in errors if row['Category'] != 'AVG'}
        decision_index = {(row['Category'], ntpath.normcase(ntpath.normpath(str(row['Image Path'])))): row
                          for row in decisions}
        result['decisions'].extend(dict(row, Component=component,
            ErrorRatesUsedForRetention=False) for row in decisions)
        for category, samples in groups.items():
            labels = np.asarray([row['Label'] for row in samples], dtype=int)
            scores = np.asarray([row[component] for row in samples], dtype=float)
            q_scores = np.asarray([row['Q_final'] for row in samples], dtype=float)
            metric = dict(zip(IMAGE_FIELDS, binary_metrics(labels, scores)))
            counts = _pair_errors(labels, scores, q_scores)
            pair_auc = 100. * (1 - counts['ComponentErrorPairWeight'] / counts['TotalPairs'])
            if not math.isclose(pair_auc, metric['I-AUROC'], abs_tol=1e-8, rel_tol=0.):
                raise ValueError('Independent image-pair AUROC differs from the common evaluator.')
            summary = dict(error_index[category], Component=component, **metric,
                ErrorPairWeight=counts['ComponentErrorPairWeight'], TotalPairs=counts['TotalPairs'],
                MetricDefinition=METRIC_DEFINITION, ErrorRatesUsedForRetention=False)
            result['components_metrics'].append(summary)
            q_auc = 100. * (1 - counts['QErrorPairWeight'] / counts['TotalPairs'])
            if component != 'Q_final':
                net = counts['QNewErrorPairWeight'] - counts['QRepairedPairWeight']
                if not math.isclose(-100 * net / counts['TotalPairs'], q_auc - pair_auc,
                                    abs_tol=1e-8, rel_tol=0.):
                    raise ValueError('New/repaired image pairs do not explain the AUROC delta.')
                result['component_attribution'].append(dict(context, Category=category,
                    Component=component, Reference='Q_final', QAUROC=q_auc, ComponentAUROC=pair_auc,
                    QMinusComponentAUROCPP=q_auc-pair_auc,
                    ComponentMinusQAUROCPP=pair_auc-q_auc,
                    **{key: counts[key] for key in ('QNewErrorPairWeight', 'QRepairedPairWeight',
                        'QErrorPairWeight', 'ComponentErrorPairWeight', 'TotalPairs')},
                    Note='Fixed scoring-component rank comparison; no mixing weight is optimized.'))
            for axis, indices in (('normal', counts['normal']), ('anomaly', counts['anomaly'])):
                denominator = len(counts['anomaly']) if axis == 'normal' else len(counts['normal'])
                error_vector, q_vector = counts['current_'+axis], counts['q_'+axis]
                for position, index in enumerate(indices):
                    row = samples[int(index)]
                    decision = decision_index[category, ntpath.normcase(ntpath.normpath(str(row['Image Path'])))]
                    result['ranking_cases'].append(dict(context, Category=category, Component=component,
                        **{'Image Path': row['Image Path']}, Label=row['Label'],
                        Subtype=ntpath.basename(ntpath.dirname(str(row['Image Path']))),
                        Score=float(scores[index]), DecompositionAxis=axis,
                        OppositeClassCount=denominator, ErrorPairWeight=float(error_vector[position]),
                        QErrorPairWeight=float(q_vector[position]),
                        RankingErrorPct=100*float(error_vector[position])/denominator,
                        ComponentMinusQErrorPairWeight=float(error_vector[position]-q_vector[position]),
                        ComponentMinusQAUROCContributionPP=-100*float(error_vector[position]-q_vector[position])/counts['TotalPairs'],
                        Threshold=decision['Threshold'], Prediction=decision['Prediction'],
                        ErrorType=decision['ErrorType'], Note=ATTRIBUTION_NOTE))
            subtypes = {}
            for index in counts['anomaly']:
                name = ntpath.basename(ntpath.dirname(str(samples[int(index)]['Image Path'])))
                subtypes.setdefault(name, []).append(int(index))
            for subtype, selected in subtypes.items():
                subset = np.r_[counts['normal'], np.asarray(selected, dtype=int)]
                subtype_metric = dict(zip(IMAGE_FIELDS, binary_metrics(labels[subset], scores[subset])))
                threshold = summary['Threshold']
                fn = sum(scores[index] < threshold for index in selected)
                result['subtype_metrics'].append(dict(context, Category=category, Component=component,
                    Subtype=subtype, NormalCount=len(counts['normal']), AnomalyCount=len(selected),
                    **subtype_metric, Threshold=threshold, FN=int(fn), FNR=100*int(fn)/len(selected),
                    FPR=summary['FPR'],
                    Note='Descriptive subtype only; use the whole-product threshold, do not select a subtype-specific threshold.'))
        products = [row for row in result['components_metrics'] if row['Component'] == component]
        avg_errors = errors[-1]
        result['macro'].append(dict(context, Category='Mean', Component=component,
            Threshold='', **{field: '' for field in COUNT_FIELDS},
            **{field: math.fsum(row[field] for row in products) / len(products) for field in IMAGE_FIELDS},
            **{field: avg_errors[field] for field in ERROR_FIELDS},
            FNRWeight=avg_errors['FNRWeight'], FPRWeight=avg_errors['FPRWeight'],
            ThresholdCriterion=avg_errors['ThresholdCriterion'],
            MetricDefinition=METRIC_DEFINITION, ErrorRatesUsedForRetention=False,
            Note='Equal product macro average; thresholds/counts are not averaged or pooled.'))
    return result
