"""Experimental exact NumPy specialization for the pinned Step50 binning path.

Only scikit-learn 1.9.0's exact inspected Python functions are accepted.
The specialization handles finite float64 columns with positive half/unit
weights and the fixed 63-bin grid. All other inputs call the original
function. It never changes a file in the installed scikit-learn package.
This module alone does not resume, write or modify a research checkpoint.
"""
from contextlib import contextmanager
import hashlib
import inspect
import threading

import numpy as np

BIN_SOURCE_SHA = "ab2729a3fe8c8742e42cc69268f51f6289202fe845f486d4e8d0e0a606c3fa51"
WEIGHTED_SOURCE_SHA = "eca427524e95eaff3f210d7581ed1ed98447e825826a83c33d0b244dc89f5274"
BACKEND = "numpy-half-weight-quantiles-v1"


def source_digest(function):
    return hashlib.sha256(inspect.getsource(function).replace("\r\n", "\n").encode()).hexdigest()


def check_sources():
    import sklearn
    from sklearn.ensemble._hist_gradient_boosting import binning
    if sklearn.__version__ != "1.9.0":
        raise ValueError("This experimental check requires the unchanged scikit-learn 1.9.0 installation.")
    observed = dict(sklearn=sklearn.__version__,
                    binning_source_sha256=source_digest(binning._find_binning_thresholds),
                    weighted_source_sha256=source_digest(binning._weighted_percentile))
    if observed["binning_source_sha256"] != BIN_SOURCE_SHA or observed["weighted_source_sha256"] != WEIGHTED_SOURCE_SHA:
        raise ValueError("Installed binning/percentile source differs from the pinned official 1.9.0 functions. No optimization was enabled.")
    return binning, observed


def half_weight_quantiles(array, weights, percentiles):
    """Mirror the native helper's sorting/CDF/arithmetic for half/unit weights.

    Its cumulative sums use exact half-integer weights. Matching the native
    (n,1) sort and transposed-CDF construction also preserves operation order.
    Preconditions are checked by CachedHalfWeightPercentiles below.
    """
    order = np.argsort(array[:, None], axis=0, kind="quicksort")[:, 0]
    values = array[order]
    cdf = np.cumsum(weights[order][None, :], axis=1)[0]
    ranks = percentiles / 100 * cdf[-1]
    indices = np.clip(np.searchsorted(cdf, ranks), 0, len(array) - 1)
    above = cdf[indices] - ranks > np.finfo(np.float64).eps
    next_indices = np.minimum(indices + 1, len(array) - 1)
    return np.where(above, values[indices], (values[indices] + values[next_indices]) / 2)


class CachedHalfWeightPercentiles:
    def __init__(self, original):
        self.original = original
        self.percentiles = np.linspace(0, 100, 64)[1:-1]
        self.positions = {float(value): i for i, value in enumerate(self.percentiles)}
        self.array = self.weights = self.values = None
        self.lock = threading.Lock()
        self.columns = self.hits = self.fallbacks = 0

    def __call__(self, array, sample_weight, percentile_rank=50, average=False, xp=None):
        # The native binning function passes sorted fresh arrays and then requests
        # every scalar percentile without mutating either array. Cache identity
        # is valid for that exact, source-checked call pattern only.
        if xp is not None or not average or np.ndim(percentile_rank) != 0:
            self.fallbacks += 1
            return self.original(array, sample_weight, percentile_rank, average=average, xp=xp)
        position = self.positions.get(float(percentile_rank))
        if position is None:
            self.fallbacks += 1
            return self.original(array, sample_weight, percentile_rank, average=average, xp=xp)
        with self.lock:
            if array is self.array and sample_weight is self.weights:
                self.hits += 1
                return self.values[position]
            eligible = (isinstance(array, np.ndarray) and isinstance(sample_weight, np.ndarray)
                and array.dtype == np.float64 and sample_weight.dtype == np.float64
                and array.ndim == sample_weight.ndim == 1 and array.shape == sample_weight.shape
                and len(array) > 63 and np.isfinite(array).all()
                and np.max(np.abs(array)) < 1e150
                and np.all((sample_weight == .5) | (sample_weight == 1.)))
            if not eligible:
                self.fallbacks += 1
                return self.original(array, sample_weight, percentile_rank, average=average, xp=xp)
            values = half_weight_quantiles(array, sample_weight, self.percentiles)
            self.array, self.weights, self.values = array, sample_weight, values
            self.columns += 1
            return values[position]

    def statistics(self):
        return dict(backend=BACKEND, optimized_columns=self.columns,
                    scalar_cache_hits=self.hits, native_fallback_calls=self.fallbacks)


@contextmanager
def enabled():
    """Enable only inside an isolated technical test or validated worker."""
    binning, _ = check_sources()
    original = binning._weighted_percentile
    cached = CachedHalfWeightPercentiles(original)
    binning._weighted_percentile = cached
    try:
        yield cached
    finally:
        binning._weighted_percentile = original


def numerical_checks():
    binning, sources = check_sources()
    original = binning._weighted_percentile
    rng = np.random.default_rng(20261204)
    ranks = np.linspace(0, 100, 64)[1:-1]
    cases = 0
    threshold_cases = 0
    # Include ties, constants, both sides of the 63-distinct-value transition,
    # half weights, and fallback inputs with zero/general weights or float32.
    for n in (2, 32, 63, 64, 65, 80, 120, 163):
        for kind in ("continuous", "tied", "constant"):
            for weights_kind in ("half", "unit", "general", "zeros"):
                a = rng.normal(size=n)
                if kind == "tied":
                    a = np.round(a, 1)
                elif kind == "constant":
                    a[:] = 2
                weights = rng.choice([.5, 1.], size=n)
                if weights_kind == "unit":
                    weights[:] = 1
                elif weights_kind == "general":
                    weights = rng.uniform(.1, 1.5, n)
                elif weights_kind == "zeros":
                    weights[::3] = 0
                expected = binning._find_binning_thresholds(a, 63, sample_weight=weights)
                with enabled():
                    actual = binning._find_binning_thresholds(a, 63, sample_weight=weights)
                if not np.array_equal(actual, expected, equal_nan=True):
                    raise ValueError("Binning threshold parity failed.")
                threshold_cases += 1
                if n > 63 and weights_kind in ("half", "unit"):
                    expected = original(a, weights, ranks, average=True)
                    actual = half_weight_quantiles(a, weights, ranks)
                    if not np.array_equal(actual, expected):
                        raise ValueError("Half-weight vector percentile parity failed.")
                    cases += 1
    for dtype in (np.float32, np.float64):
        a = rng.normal(size=100).astype(dtype)
        a[::7] = np.nan
        weights = rng.choice([.5, 1.], size=100).astype(dtype)
        expected = binning._find_binning_thresholds(a, 63, sample_weight=weights)
        with enabled():
            actual = binning._find_binning_thresholds(a, 63, sample_weight=weights)
        if not np.array_equal(actual, expected, equal_nan=True):
            raise ValueError("Missing-value/dtype fallback parity failed.")
        threshold_cases += 1
    return dict(sources=sources, threshold_cases=threshold_cases, vector_cases=cases,
                thresholds_bit_exact=True, weighted_percentiles_bit_exact=True,
                general_zero_weight_float32_and_missing_fallbacks_checked=True)
