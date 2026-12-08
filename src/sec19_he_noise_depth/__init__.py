"""Noise budget estimation for homomorphic circuits.

The remaining noise budget of a profiled circuit is governed by the circuit
depth ``d`` and the number of multiplications ``m``.  Profiling shows a
bilinear surface::

    budget(d, m) = b0 + b_d * d + b_m * m + b_dm * d * m

The interaction term ``b_dm * d * m`` (negative in practice) is the "budget
curve bends downward" effect: a model that only uses ``(1, d, m)`` tracks
shallow circuits but systematically overestimates the remaining budget in the
deep, multiplication-heavy corner.  Adding the ``d * m`` term removes that
bias while keeping the serialized model at four coefficients (35 bytes).

The four coefficients are recovered by ordinary least squares from the
profiled samples using only the Python standard library.  Features are
centered and scaled before the normal equations are assembled so the solve
stays well conditioned across wide depth/multiplication ranges; the fitted
coefficients are converted back to physical units for scoring and
serialization.

Serialized format (deterministic, big-endian)::

    HE2 | float64 b0 | float64 b_d | float64 b_m | float64 b_dm

``HE1`` payloads (the original three-coefficient linear format) are still
accepted on deserialization and treated as having a zero interaction term.
"""

import math
import struct

_MAGIC = b"HE2"
_LEGACY_MAGIC = b"HE1"
_TERMS = 4
_COEF_SIZE = 8 * _TERMS
_FORMAT = ">4d"


def _solve(matrix, vector):
    """Solve a dense linear system by Gaussian elimination with pivoting.

    Returns ``None`` when the system is singular (rank deficient).
    """
    size = len(vector)
    aug = [list(matrix[row]) + [float(vector[row])] for row in range(size)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(aug[row][col]))
        pivot_value = aug[pivot][col]
        scale = max(abs(aug[row][col]) for row in range(col, size))
        if abs(pivot_value) <= 1e-14 * max(1.0, scale):
            return None
        aug[col], aug[pivot] = aug[pivot], aug[col]
        divisor = aug[col][col]
        aug[col] = [value / divisor for value in aug[col]]
        for row in range(size):
            if row == col:
                continue
            factor = aug[row][col]
            if factor:
                aug[row] = [left - factor * right for left, right in zip(aug[row], aug[col])]
    return [aug[row][size] for row in range(size)]


def _ols(samples, feature_fn, terms):
    """Least-squares coefficients for ``feature_fn(depth, mults)``."""
    matrix = [[0.0] * terms for _ in range(terms)]
    vector = [0.0] * terms
    for depth, mults, remaining in samples:
        features = feature_fn(float(depth), float(mults))
        y = float(remaining)
        for left in range(terms):
            vector[left] += features[left] * y
            row = matrix[left]
            for right in range(terms):
                row[right] += features[left] * features[right]
    return _solve(matrix, vector)


def _fit_bilinear(samples):
    """Fit the bilinear surface with centered/scaled features.

    Returns four coefficients in physical units
    ``[intercept, depth_coef, mults_coef, cross_coef]``.
    """
    count = len(samples)
    depths = [float(sample[0]) for sample in samples]
    mults = [float(sample[1]) for sample in samples]
    depth_center = sum(depths) / count
    mult_center = sum(mults) / count
    depth_scale = math.sqrt(sum((d - depth_center) ** 2 for d in depths) / count)
    mult_scale = math.sqrt(sum((m - mult_center) ** 2 for m in mults) / count)
    if depth_scale < 1e-12:
        depth_scale = 1.0
    if mult_scale < 1e-12:
        mult_scale = 1.0

    def features(depth, mult):
        x = (depth - depth_center) / depth_scale
        y = (mult - mult_center) / mult_scale
        return (1.0, x, y, x * y)

    scaled = _ols(samples, features, _TERMS)
    if scaled is None:
        return None
    a0, a_depth, a_mults, a_cross = scaled
    # a0 + ad*x + am*y + ac*x*y  ->  b0 + bd*d + bm*m + bdm*d*m
    cross = a_cross / (depth_scale * mult_scale)
    depth_coef = a_depth / depth_scale - a_cross * mult_center / (depth_scale * mult_scale)
    mult_coef = a_mults / mult_scale - a_cross * depth_center / (depth_scale * mult_scale)
    intercept = (
        a0
        - a_depth * depth_center / depth_scale
        - a_mults * mult_center / mult_scale
        + a_cross * depth_center * mult_center / (depth_scale * mult_scale)
    )
    return [float(intercept), float(depth_coef), float(mult_coef), float(cross)]


def _fit_linear(samples):
    """Fallback: the original ``(1, depth, mults)`` linear model."""
    coefficients = _ols(samples, lambda depth, mult: (1.0, depth, mult), 3)
    if coefficients is None:
        return None
    return [float(coefficients[0]), float(coefficients[1]), float(coefficients[2]), 0.0]


def _fit_depth_only(samples):
    """Reduced fallback for profiles that only vary along depth."""
    coefficients = _ols(samples, lambda depth, mult: (1.0, depth), 2)
    if coefficients is None:
        return None
    return [float(coefficients[0]), float(coefficients[1]), 0.0, 0.0]


def _fit_mult_only(samples):
    """Reduced fallback for profiles whose depth is fixed."""
    coefficients = _ols(samples, lambda depth, mult: (1.0, mult), 2)
    if coefficients is None:
        return None
    return [float(coefficients[0]), 0.0, float(coefficients[1]), 0.0]


def fit(samples):
    """Fit a noise-budget model from ``(depth, mults, remaining)`` samples.

    The bilinear model is used whenever the profiled grid identifies its four
    coefficients; simpler lower-order fits are used as fallbacks for
    degenerate inputs so the returned model always scores finite and
    input-responsive values.
    """
    samples = list(samples)
    if not samples:
        return {"coefficients": [0.0, 0.0, 0.0, 0.0]}

    for fitter in (_fit_bilinear, _fit_linear, _fit_depth_only, _fit_mult_only):
        coefficients = fitter(samples)
        if coefficients is not None:
            return {"coefficients": coefficients}
    mean_remaining = sum(float(sample[2]) for sample in samples) / len(samples)
    return {"coefficients": [float(mean_remaining), 0.0, 0.0, 0.0]}


def score(model, queries):
    """Predict remaining noise budget for each ``(depth, mults)`` query."""
    coefficients = list(model["coefficients"])
    while len(coefficients) < _TERMS:
        coefficients.append(0.0)
    intercept, depth_coef, mult_coef, cross_coef = coefficients[:_TERMS]
    predictions = []
    for depth, mults in queries:
        depth = float(depth)
        mults = float(mults)
        value = (
            float(intercept)
            + float(depth_coef) * depth
            + float(mult_coef) * mults
            + float(cross_coef) * depth * mults
        )
        predictions.append(float(value))
    return predictions


def serialize(model):
    """Serialize the model to a deterministic 35-byte byte string."""
    coefficients = list(model["coefficients"])
    while len(coefficients) < _TERMS:
        coefficients.append(0.0)
    return _MAGIC + struct.pack(
        _FORMAT,
        float(coefficients[0]),
        float(coefficients[1]),
        float(coefficients[2]),
        float(coefficients[3]),
    )


def deserialize(data):
    """Restore a model from :func:`serialize` output (also reads ``HE1``)."""
    if data[: len(_MAGIC)] == _MAGIC:
        if len(data) < len(_MAGIC) + _COEF_SIZE:
            raise ValueError("truncated HE2 noise budget model")
        values = struct.unpack(_FORMAT, data[len(_MAGIC): len(_MAGIC) + _COEF_SIZE])
        return {"coefficients": [float(value) for value in values]}
    if data[: len(_LEGACY_MAGIC)] == _LEGACY_MAGIC:
        if len(data) < len(_LEGACY_MAGIC) + 3 * 8:
            raise ValueError("truncated HE1 noise budget model")
        values = struct.unpack(">ddd", data[len(_LEGACY_MAGIC): len(_LEGACY_MAGIC) + 24])
        return {"coefficients": [float(value) for value in values] + [0.0]}
    raise ValueError("unsupported noise budget format")
