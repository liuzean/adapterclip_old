"""Common six-metric evaluation for O, without an ignored Reference dependency.

The metric and original-mask rules deliberately match the completed local
DictAS comparison's ``common_evaluation.py``. Predictions are never recomputed:
one complete category is consumed from the existing historical metric buffer,
then its maps can be released. Only scalar metric rows survive each category.
"""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


FIELDS = ('I-AUROC', 'I-AP', 'I-F1max', 'P-AUROC', 'P-AP', 'P-F1max')


def binary_metrics(labels, scores):
    """Return AUROC, non-interpolated AP and threshold F1max, on scale 0--100."""
    truth, values = np.asarray(labels).reshape(-1), np.asarray(scores).reshape(-1)
    if truth.size != values.size or not truth.size:
        raise ValueError('Binary metric label/score sizes differ or are empty.')
    if not np.isfinite(values).all() or not np.isin(truth, (0, 1)).all():
        raise ValueError('Binary metrics require finite scores and binary labels.')
    if np.unique(truth).size != 2:
        raise ValueError('AUROC is undefined for a single-label category.')
    auroc = roc_auc_score(truth, values)
    ap = average_precision_score(truth, values)
    precision, recall, thresholds = precision_recall_curve(truth, values)
    del thresholds
    denominator = precision + recall
    f1 = np.divide(2 * precision * recall, denominator,
                   out=np.zeros_like(denominator), where=denominator > 0)
    result = (auroc, ap, f1.max())
    if not np.isfinite(result).all():
        raise ValueError('Non-finite common evaluation metric.')
    return [100.0 * float(value) for value in result]


class CommonMetrics:
    """Check original metadata and score one category of final model outputs.

    Args:
        dataset_root: Existing original dataset containing ``meta.json``.
        output: This dataset/shot's new output folder.
        conditions: Fixed output condition names, in order.
        image_size: The common pixel evaluation grid; O uses 518.

    ``add_category`` takes an iterator of (condition, final_maps, native_scores)
    triples so maps for different conditions need not be stacked concurrently.
    Maps have [N,H,W] shape; image scores have [N] shape. A declared pixel alias
    may supply ``None`` maps only after the caller has verified actual map
    equality for every batch. O verifies O_dual/O_full with torch.equal before
    buffering, so their identical pixel metrics need only be computed once.
    """
    def __init__(self, dataset_root, output, conditions, image_size=518):
        if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 1:
            raise ValueError('Evaluation image_size must be a positive integer.')
        self.root, self.output = Path(dataset_root).resolve(), Path(output).resolve()
        self.image_size = image_size
        self.conditions = tuple(conditions)
        if not self.conditions or len(self.conditions) != len(set(self.conditions)):
            raise ValueError('Common evaluation requires unique nonempty conditions.')
        self.meta_path = self.root / 'meta.json'
        meta = json.loads(self.meta_path.read_text(encoding='utf-8-sig'))
        if not isinstance(meta.get('test'), dict) or not meta['test']:
            raise ValueError('Original meta.json must contain a nonempty test mapping.')
        self.categories = tuple(meta['test'])
        self._items, self._category_paths = {}, {}
        for category, records in meta['test'].items():
            if not isinstance(records, list) or not records:
                raise ValueError('Invalid original test category: ' + category)
            keys = set()
            for row in records:
                if row['cls_name'] != category or row['anomaly'] not in (0, 1):
                    raise ValueError('Original metadata category or binary label mismatch.')
                key = self._key(self._path(row['img_path']))
                if key in self._items:
                    raise ValueError('Duplicate image in original test metadata.')
                self._items[key] = (category, int(row['anomaly']), row)
                keys.add(key)
            self._category_paths[category] = keys
        self.rows, self._seen, self._finished, self.sample_count = [], set(), False, 0
        self.output.mkdir(parents=True, exist_ok=True)
        for name in ('common_metrics.csv', 'common_evaluation.json'):
            if (self.output / name).exists():
                raise FileExistsError('Common output already exists: ' + str(self.output / name))

    @staticmethod
    def _key(path):
        return str(path).casefold()

    def _path(self, value):
        path = Path(value).expanduser()
        path = (path if path.is_absolute() else self.root / path).resolve()
        try:
            path.relative_to(self.root)
        except ValueError as error:
            raise ValueError('Image/mask escaped original dataset root: ' + str(path)) from error
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def _mask(self, row, label):
        if not label:
            return np.zeros((self.image_size, self.image_size), dtype=bool)
        with Image.open(self._path(row['mask_path'])) as source:
            binary = (np.asarray(source.convert('L')) > 0).astype(np.uint8) * 255
        resized = Image.fromarray(binary).resize(
            (self.image_size, self.image_size), Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.float32) / 255.0 > .5

    def add_category(self, category, paths, labels, predictions, *, expected_masks,
                     pixel_aliases=None):
        """Add all conditions for exactly one full original metadata category."""
        if self._finished:
            raise RuntimeError('Common evaluation has already finished.')
        if category not in self.categories or category in self._seen:
            raise ValueError('Unknown or already evaluated common category: ' + str(category))
        paths, labels = list(paths), np.asarray(labels)
        count = len(paths)
        if labels.shape != (count,) or not np.isin(labels, (0, 1)).all():
            raise ValueError('Common image labels must be a binary N-vector.')
        keys = [self._key(self._path(path)) for path in paths]
        if len(keys) != len(set(keys)) or set(keys) != self._category_paths[category]:
            raise ValueError('Test paths must cover exactly one complete original category.')
        if len(expected_masks) != count:
            raise ValueError('Model loader mask count differs from original ground truth.')
        masks = np.empty((count, self.image_size, self.image_size), dtype=bool)
        for index, (key, label) in enumerate(zip(keys, labels)):
            original_category, original_label, row = self._items[key]
            if original_category != category or original_label != int(label):
                raise ValueError('Original metadata category or label differs from query.')
            masks[index] = self._mask(row, original_label)
            expected = np.asarray(expected_masks[index])
            if (expected.shape != masks[index].shape or not np.isfinite(expected).all()
                    or not np.array_equal(expected > .5, masks[index])):
                raise ValueError('Model loader masks differ from common original-mask ground truth.')
        aliases, processed, added = dict(pixel_aliases or {}), {}, []
        if any(name not in self.conditions or source not in self.conditions or name == source
               for name, source in aliases.items()):
            raise ValueError('Invalid common pixel metric alias.')
        for name, maps, scores in predictions:
            if name not in self.conditions or name in processed:
                raise ValueError('Duplicate or unexpected common output condition.')
            scores = np.asarray(scores)
            if scores.shape != (count,) or not np.isfinite(scores).all():
                raise ValueError('Native image scores must be a finite N-vector.')
            if name in aliases:
                if maps is not None or aliases[name] not in processed:
                    raise ValueError('Pixel alias requires None maps and an evaluated source condition.')
                pixel = processed[aliases[name]]
            else:
                maps = np.asarray(maps)
                if (maps.ndim != 3 or maps.shape[0] != count or min(maps.shape[1:]) < 1
                        or not np.isfinite(maps).all()):
                    raise ValueError('Final maps must be finite [N,H,W] arrays.')
                if maps.shape[1:] == (self.image_size, self.image_size):
                    aligned = maps
                else:
                    aligned = np.empty(masks.shape, dtype=np.float32)
                    for index, pixel_map in enumerate(maps):
                        aligned[index] = np.asarray(Image.fromarray(pixel_map.astype(np.float32)).resize(
                            (self.image_size, self.image_size), Image.Resampling.BILINEAR))
                if not np.isfinite(aligned).all():
                    raise ValueError('Non-finite evaluation-grid localization map.')
                pixel = binary_metrics(masks, aligned)
                del aligned, maps
            row = dict(Category=category, Condition=name,
                       **dict(zip(FIELDS, binary_metrics(labels, scores) + pixel)))
            processed[name] = pixel
            added.append(row)
        if set(processed) != set(self.conditions):
            raise ValueError('Incomplete common condition coverage.')
        self.rows.extend(added)
        self._seen.add(category)
        self.sample_count += count
        return [dict(row) for row in added]

    def finish(self):
        """Save combined common rows and explicit AP/mask/grid definitions."""
        if self._finished:
            return [dict(row) for row in self.rows]
        if self._seen != set(self.categories):
            raise ValueError('Incomplete common category coverage.')
        for name in self.conditions:
            selected = [row for row in self.rows if row['Condition'] == name]
            means = {field: float(np.mean([row[field] for row in selected])) for field in FIELDS}
            if not np.isfinite(list(means.values())).all():
                raise ValueError('Non-finite common category mean.')
            self.rows.append(dict(Category='Mean', Condition=name, **means))
        temporary = self.output / 'common_metrics.csv.tmp'
        with temporary.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=('Category', 'Condition', *FIELDS))
            writer.writeheader()
            writer.writerows(self.rows)
        temporary.replace(self.output / 'common_metrics.csv')
        definition = dict(format='adaptclip-dictas-common-evaluation-v1',
            dataset_root=str(self.root), metadata=str(self.meta_path), evaluation_size=self.image_size,
            metric_scale='0-100', conditions=self.conditions,
            image_scores='Native complete final model scores from the same inference; image_scores.csv',
            localization='Complete final postprocessed maps; PIL float32 bilinear resize only if grid differs',
            ground_truth='Original meta.json mask: PIL L -> >0 -> uint8*255 -> PIL L bilinear resize -> /255 >0.5; normal all zero',
            AUROC='sklearn.metrics.roc_auc_score',
            AP='sklearn.metrics.average_precision_score (non-interpolated)',
            F1max='max 2*precision*recall/(precision+recall) across sklearn precision_recall_curve thresholds',
            pixel_aggregation='Pool all evaluation-grid pixels within each category',
            Mean='Unweighted arithmetic category macro mean, separately for each metric and condition',
            historical_metrics='metrics_combined.csv retains the original evaluator, including PR-integral AP',
            source_checkpoint_selection='Unchanged historical evaluation; common metrics are target-test outputs only',
            same_inference=True, image_score_file='image_scores.csv', saved_full_maps=False,
            sample_count=self.sample_count, single_label_policy='Fail because AUROC is undefined',
            independent_reference_implementation='Reference/DictAS/common_evaluation.py; not a runtime import')
        (self.output / 'common_evaluation.json').write_text(
            json.dumps(definition, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        self._finished = True
        return [dict(row) for row in self.rows]
