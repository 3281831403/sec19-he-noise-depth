"""Noise budget table (initial implementation).

The model keeps one coefficient per axis, describing how the remaining noise
budget falls with circuit depth and with the multiplication count separately.
Small circuits are tracked closely; deep circuits with many multiplications
drift away.
"""

import struct

_MAGIC = b"HE1"
_TERMS = 3


def _solve(matrix, vector):
    size = len(vector)
    aug = [list(matrix[row]) + [float(vector[row])] for row in range(size)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(aug[row][col]))
        if abs(aug[pivot][col]) < 1e-12:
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


def _features(depth, mults):
    return (1.0, float(depth), float(mults))


def fit(samples):
    matrix = [[0.0] * _TERMS for _ in range(_TERMS)]
    vector = [0.0] * _TERMS
    for depth, mults, remaining in samples:
        features = _features(depth, mults)
        y = float(remaining)
        for left in range(_TERMS):
            for right in range(_TERMS):
                matrix[left][right] += features[left] * features[right]
            vector[left] += features[left] * y
    coefficients = _solve(matrix, vector)
    if coefficients is None:
        coefficients = [0.0] * _TERMS
    return {"coefficients": [float(value) for value in coefficients]}


def score(model, queries):
    coefficients = model["coefficients"]
    out = []
    for query in queries:
        features = _features(query[0], query[1])
        out.append(sum(coefficients[i] * features[i] for i in range(_TERMS)))
    return out


def serialize(model):
    coefficients = model["coefficients"]
    return _MAGIC + struct.pack(">ddd", float(coefficients[0]), float(coefficients[1]),
                                float(coefficients[2]))


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported noise budget format")
    values = struct.unpack(">ddd", data[3:27])
    return {"coefficients": [float(value) for value in values]}