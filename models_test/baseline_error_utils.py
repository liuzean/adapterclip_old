"""Independent image-error diagnostics; never compute or modify the six metrics.

Anomaly is positive (1), normal is negative (0), and score >= threshold predicts
anomaly. Each product selects one *offline, known-label* threshold minimizing
0.8 FNR + 0.2 FPR. This is not a threshold calibrated for unseen images.

All public rates use the 0--100 percentage scale. No score, threshold or rate is
rounded. The standard-library implementation accepts continuous finite scores
outside [0, 1] as well as probability-like scores.
"""
import math
import ntpath
from collections import defaultdict


FNR_WEIGHT = 0.8
FPR_WEIGHT = 0.2
CRITERION = 'min(0.8*FNR+0.2*FPR)'
TIE_RULE = 'lowest FNR, then lowest FPR, then largest candidate threshold'
RATE_FIELDS = ('FPR', 'FNR', 'WeightedError')
COUNT_FIELDS = ('NormalCount', 'AnomalyCount', 'TN', 'FP', 'FN', 'TP')
CONTEXT_FIELDS = ('Dataset', 'Shot', 'Seed')


def _label(value):
    """Accept numeric or CSV 0/1 labels without truncating fractional labels."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('Image Label must be exactly 0 (normal) or 1 (anomaly).') from error
    if not math.isfinite(number) or number not in (0.0, 1.0):
        raise ValueError('Image Label must be exactly 0 (normal) or 1 (anomaly).')
    return int(number)


def _score(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('Image anomaly scores must be finite real numbers.') from error
    if not math.isfinite(number):
        raise ValueError('Image anomaly scores must be finite real numbers.')
    return number


def select_threshold(labels, scores):
    """Return the exact minimum-weighted-error working point for one product.

    Args:
        labels: One-dimensional iterable of 0/1 ground-truth image labels.
        scores: Equally sized iterable of original continuous anomaly scores.

    Returns:
        Dictionary containing Threshold, class counts, TN/FP/FN/TP, FPR/FNR,
        WeightedError, and the fixed weights and criterion. Rates are percent.

    Candidates are distinct observed scores plus nextafter(max_score, +inf),
    so score >= threshold includes tied samples together and both all-positive
    and all-negative decisions are considered. Scores must admit a finite
    successor for the all-negative candidate. Sorting costs O(n log n); the
    descending sweep costs O(n). Inputs are copied and never changed.

    For a fixed product the objective is compared by the integer numerator
    4*FN*Nnormal + FP*Nanomaly (denominator 5*Nnormal*Nanomaly). This prevents
    floating-point rounding from changing the optimum or tie decisions. A tie
    uses lowest FNR, then lowest FPR, then largest candidate threshold.
    """
    y = [_label(value) for value in labels]
    s = [_score(value) for value in scores]
    if not y or len(y) != len(s):
        raise ValueError('Labels and scores must have equal, nonzero lengths.')
    positives = sum(y)
    negatives = len(y) - positives
    if not positives or not negatives:
        raise ValueError('FPR/FNR require both normal and anomalous tested images per product.')
    above_max = math.nextafter(max(s), math.inf)
    if not math.isfinite(above_max):
        raise ValueError('Maximum score must admit a finite larger threshold.')
    fp = tp = 0
    fn, tn = positives, negatives

    def candidate(threshold):
        numerator = 4 * fn * negatives + fp * positives
        key = (numerator, fn, fp, -threshold)
        return key, (threshold, tn, fp, fn, tp)

    best_key, best = candidate(above_max)
    groups = defaultdict(lambda: [0, 0])
    for label, score in zip(y, s):
        groups[score][label] += 1
    for threshold in sorted(groups, reverse=True):
        new_normal, new_anomaly = groups[threshold]
        fp += new_normal
        tn -= new_normal
        tp += new_anomaly
        fn -= new_anomaly
        key, counts = candidate(threshold)
        if key < best_key:
            best_key, best = key, counts
    threshold, tn, fp, fn, tp = best
    fpr, fnr = 100.0 * fp / negatives, 100.0 * fn / positives
    return dict(Threshold=threshold, NormalCount=negatives, AnomalyCount=positives,
                TN=tn, FP=fp, FN=fn, TP=tp, FPR=fpr, FNR=fnr,
                WeightedError=100.0 * best_key[0] / (5 * negatives * positives),
                FNRWeight=FNR_WEIGHT, FPRWeight=FPR_WEIGHT,
                ThresholdCriterion=CRITERION)


def summarize_image_scores(rows, score_field='Score'):
    """Return per-image decisions and per-product plus macro-AVG error rates.

    Each input mapping requires Category, Image Path, Label and score_field.
    Dataset/Shot/Seed and any other columns are retained in per-image output.
    Present Dataset/Shot/Seed fields must have a single value across the call;
    conditions must be summarized separately. Duplicate product/image pairs
    are rejected instead of silently counting one image more than once.

    Returns:
        (image_rows, product_rows). The former preserves input order and adds
        Threshold, Prediction and ErrorType (TN/FP/FN/TP). The latter preserves
        first-seen product order and always ends with Category='AVG'. AVG rates
        are unweighted means of product rates, never a pooled confusion matrix;
        its threshold and count columns are empty strings, even for one product.
        No original metric, score array, or input mapping is mutated.
    """
    source = [dict(row) for row in rows]
    if not source:
        raise ValueError('Cannot summarize an empty image-score table.')
    if not isinstance(score_field, str) or not score_field:
        raise ValueError('score_field must be a nonempty column name.')
    for row in source:
        missing = {'Category', 'Image Path', 'Label', score_field} - set(row)
        if missing:
            raise ValueError('Missing image-score columns: ' + ', '.join(sorted(missing)))
        if not isinstance(row['Category'], str) or not row['Category'].strip():
            raise ValueError('Each image needs a nonempty product Category.')
        if row['Category'] == 'AVG':
            raise ValueError('Product Category AVG is reserved for the dataset macro average.')
        if not str(row['Image Path']).strip():
            raise ValueError('Each image needs a nonempty Image Path.')
    context = {}
    for field in CONTEXT_FIELDS:
        if any(field in row for row in source):
            if any(field not in row for row in source):
                raise ValueError('Every image must share the same condition metadata: ' + field)
            values = {str(row[field]) for row in source}
            if len(values) != 1:
                raise ValueError('Summarize each Dataset/Shot/Seed condition separately: ' + field)
            context[field] = source[0][field]
    groups, seen = {}, set()
    for row in source:
        category, path = str(row['Category']), str(row['Image Path'])
        identity = (category, ntpath.normcase(ntpath.normpath(path)))
        if identity in seen:
            raise ValueError('Duplicate product/image path in tested samples: ' + str(identity))
        seen.add(identity)
        row['Category'] = category
        row['Label'] = _label(row['Label'])
        row[score_field] = _score(row[score_field])
        groups.setdefault(category, []).append(row)
    summaries = {}
    for category, samples in groups.items():
        try:
            summaries[category] = select_threshold(
                (row['Label'] for row in samples), (row[score_field] for row in samples))
        except ValueError as error:
            raise ValueError('Cannot compute error rates for product ' + category + ': ' + str(error)) from error
    image_rows = []
    for row in source:
        threshold = summaries[row['Category']]['Threshold']
        prediction = int(row[score_field] >= threshold)
        error_type = {(0, 0): 'TN', (0, 1): 'FP', (1, 0): 'FN', (1, 1): 'TP'}[row['Label'], prediction]
        image_rows.append(dict(row, Threshold=threshold, Prediction=prediction, ErrorType=error_type))
    product_rows = [dict(context, Category=category, **summary) for category, summary in summaries.items()]
    average = dict(context, Category='AVG', Threshold='', **{field: '' for field in COUNT_FIELDS},
                   **{field: math.fsum(summary[field] for summary in summaries.values()) / len(summaries)
                      for field in RATE_FIELDS},
                   FNRWeight=FNR_WEIGHT, FPRWeight=FPR_WEIGHT, ThresholdCriterion=CRITERION)
    product_rows.append(average)
    return image_rows, product_rows
