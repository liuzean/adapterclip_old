"""Observe Q's frozen O15 scoring path without changing its computation.

No model package is imported at module load. The observer replaces functions
only inside its process-local context, calls the real donor exactly once, and
returns its original maps/scores objects. P14 localization and historical
implementations remain untouched. Only scalar CPU copies are retained.
"""
from contextlib import ExitStack
import importlib
import math
import ntpath


COMPONENT_FIELDS = ('G_VA', 'G_TA', 'G_PQA', 'G0', 'L25_Max', 'SE25', 'Q_final')
ATOL = 1e-6
RTOL = 1e-5


def _close(left, right):
    return (math.isfinite(left) and math.isfinite(right)
            and math.isclose(left, right, abs_tol=ATOL, rel_tol=RTOL))


def _path_key(value):
    return ntpath.normcase(ntpath.normpath(str(value)))


def _argument(args, kwargs, index, name):
    return args[index] if len(args) > index else kwargs.get(name)


def _vector(value, size, name):
    """Copy a finite [B] tensor/array to Python floats without mutation."""
    shape = getattr(value, 'shape', None)
    if shape is not None and tuple(shape) != (size,):
        raise ValueError(f'{name} must have shape [{size}], got {tuple(shape)}.')
    if hasattr(value, 'detach'):
        value = value.detach().cpu()
    values = value.tolist() if hasattr(value, 'tolist') else list(value)
    if len(values) != size:
        raise ValueError(f'{name} does not cover the complete batch.')
    try:
        values = [float(item) for item in values]
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f'{name} must be a one-dimensional numeric vector.') from error
    if not all(math.isfinite(item) for item in values):
        raise ValueError(f'{name} contains NaN or Inf.')
    return values


class ComponentCapture:
    """Capture native O15 score components for one real donor prediction.

    Usage::

        with ComponentCapture(donor) as capture:
            maps, scores = capture.predict(features, patches, pf, pp, paths)
            rows = capture.take()  # Or take(metadata_rows), in the same order.

    Each row contains Image Path, the seven COMPONENT_FIELDS, the reconstructed
    .75*SE25+.25*G0 value and its delta/pass flag. G_VA/G_TA/G_PQA and G0 come
    from the actual ``infer_batch`` invocation using donor.candidate_pq. L25_Max
    and SE25 come from that invocation's actual ``route_outputs`` result.
    Q_final is the donor's returned complete O_full image score. No score or
    anomaly map is recomputed for inference, and no parameter is selected.

    ``infer_module`` and ``route_module`` allow small CPU test doubles. Production
    callers omit them so existing modules are imported lazily in the worker.
    """
    def __init__(self, donor, *, infer_module=None, route_module=None):
        if not hasattr(donor, 'candidate_pq') or not callable(getattr(donor, 'predict', None)):
            raise TypeError('ComponentCapture requires the actual O15 candidate donor.')
        self.donor = donor
        self._infer_module = infer_module
        self._route_module = route_module
        self._stack = None
        self._running = False
        self._rows = []
        self._paths = ()
        self._candidate = None
        self._batch = None

    def __enter__(self):
        if self._stack is not None:
            raise RuntimeError('This score-component context is already active.')
        from unittest.mock import patch
        infer_module = self._infer_module or importlib.import_module('fusion_ablation')
        route_module = self._route_module or importlib.import_module('rma_output_ablation_utils')
        original_infer, original_route = infer_module.infer_batch, route_module.route_outputs
        stack = ExitStack()
        try:
            stack.enter_context(patch.object(infer_module, 'infer_batch',
                self._observe_infer(original_infer)))
            stack.enter_context(patch.object(route_module, 'route_outputs',
                self._observe_route(original_route)))
        except BaseException:
            stack.close()
            raise
        self._stack = stack
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        stack, self._stack = self._stack, None
        try:
            if stack is not None:
                return stack.__exit__(exc_type, exc_value, traceback)
            return False
        finally:
            self._running = False
            self._candidate = self._batch = None
            self._paths = ()

    def _observe_infer(self, original):
        def observed(*args, **kwargs):
            result = original(*args, **kwargs)
            pq = _argument(args, kwargs, 7, 'pq')
            if not self._running or pq is not self.donor.candidate_pq:
                return result
            if self._candidate is not None:
                raise RuntimeError('O15 candidate infer_batch ran more than once in one prediction.')
            paths = _argument(args, kwargs, 9, 'paths')
            if paths is None or tuple(_path_key(p) for p in paths) != tuple(_path_key(p) for p in self._paths):
                raise ValueError('Observed O15 paths differ from the requested batch order.')
            if len(result) != 7:
                raise ValueError('Unexpected native infer_batch output contract.')
            globals_, native, extra = result[4:7]
            if set(globals_) != {'VA', 'TA', 'PQA'}:
                raise ValueError('Native three-branch global scores are incomplete.')
            size = len(self._paths)
            values = {f'G_{name}': _vector(globals_[name], size, f'G_{name}')
                      for name in ('VA', 'TA', 'PQA')}
            values['G0'] = _vector(native, size, 'G0')
            for index, actual in enumerate(values['G0']):
                mean = sum(values[name][index] for name in ('G_VA', 'G_TA', 'G_PQA')) / 3
                if not _close(mean, actual):
                    raise ValueError('Actual G0 differs from mean(VA,TA,PQA).')
            self._candidate = dict(native_id=id(native), extra_id=id(extra), values=values)
            return result
        return observed

    def _observe_route(self, original):
        def observed(*args, **kwargs):
            result = original(*args, **kwargs)
            candidate = self._candidate
            if not self._running or candidate is None:
                return result
            native = _argument(args, kwargs, 3, 'fixed')
            extra = _argument(args, kwargs, 4, 'extra')
            if id(native) != candidate['native_id'] or id(extra) != candidate['extra_id']:
                return result
            if self._batch is not None:
                raise RuntimeError('O15 candidate route_outputs ran more than once.')
            if len(result) != 4 or set(result[3]) != {'G0', 'G1', 'L0_Max', 'L1_Max'}:
                raise ValueError('Unexpected native route_outputs component contract.')
            values = dict(candidate['values'])
            values['L25_Max'] = _vector(result[3]['L1_Max'], len(self._paths), 'L25_Max')
            values['SE25'] = _vector(result[2]['G0_L1'], len(self._paths), 'SE25')
            routed_g0 = _vector(result[3]['G0'], len(self._paths), 'routed G0')
            if any(not _close(left, right) for left, right in zip(values['G0'], routed_g0)):
                raise ValueError('Routed G0 differs from its actual candidate inference.')
            self._batch = values
            return result
        return observed

    def predict(self, features, patches, pf, pp, paths):
        """Return the original donor output objects and buffer scalar observations."""
        if self._stack is None:
            raise RuntimeError('Use ComponentCapture inside its context manager.')
        if self._running:
            raise RuntimeError('Nested component predictions are not supported.')
        self._paths = tuple(str(path) for path in paths)
        if not self._paths:
            raise ValueError('Cannot capture an empty prediction batch.')
        self._candidate = self._batch = None
        self._running = True
        try:
            result = self.donor.predict(features, patches, pf, pp, paths)
            if self._candidate is None or self._batch is None:
                raise ValueError('The complete actual O15 candidate score path was not observed.')
            values = self._batch
            final = _vector(result[1]['O_full'], len(self._paths), 'Q_final')
            batch_rows = []
            for index, path in enumerate(self._paths):
                reconstructed = .75 * values['SE25'][index] + .25 * values['G0'][index]
                passed = _close(reconstructed, final[index])
                if not passed:
                    raise ValueError('Actual Q image score differs from .75*SE25+.25*G0.')
                batch_rows.append(dict({'Image Path': path},
                    **{name: numbers[index] for name, numbers in values.items()},
                    Q_final=final[index], Q_Reconstructed=reconstructed,
                    Q_ReconstructionDelta=final[index]-reconstructed,
                    Q_ReconstructionPassed=passed))
            self._rows.extend(batch_rows)
            return result
        finally:
            self._running = False
            self._candidate = self._batch = None
            self._paths = ()

    def take(self, metadata_rows=None):
        """Drain captured rows, optionally merge matching per-image metadata.

        Metadata must cover all pending observations in order, with an Image Path
        column. Category/Label/Dataset/Shot/Seed columns are retained untouched.
        Component columns may not be overwritten by metadata.
        """
        rows = [dict(row) for row in self._rows]
        if metadata_rows is not None:
            metadata = [dict(row) for row in metadata_rows]
            if len(metadata) != len(rows):
                raise ValueError('Component metadata count differs from captured images.')
            merged = []
            for expected, actual in zip(metadata, rows):
                if ('Image Path' not in expected
                        or _path_key(expected['Image Path']) != _path_key(actual['Image Path'])):
                    raise ValueError('Component metadata image identity/order differs.')
                if (set(expected) & set(actual)) - {'Image Path'}:
                    raise ValueError('Metadata must not overwrite a native score component.')
                merged.append(dict(expected, **actual))
            rows = merged
        self._rows.clear()
        return rows
