"""Public acceptance tests for sec19-he-noise-depth.

Every test builds a deterministic profiled circuit grid, fits the model,
serializes it, restores it and predicts the remaining noise budget through the
restored copy. Functional checks run first; the two objectives are then asserted
together: the estimate quality and the serialized model size.
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sec19_he_noise_depth as mod

QUALITY_MIN = 0.94
SIZE_MAX = 200


def make_workload(seed, max_depth=16, max_mults=12, budget=220.0, per_depth=4.0, per_mult=1.0,
                  cross=1.2, rel=0.02, repeat=1, queries=60):
    rnd = random.Random(seed)
    samples = []
    for depth in range(1, max_depth + 1):
        for mults in range(0, max_mults + 1):
            ripple = ((depth * 13 + mults * 29 + seed) % 23) / 11.0 - 1.0
            value = budget - per_depth * depth - per_mult * mults - cross * depth * mults
            samples.append((depth, mults, value * (1.0 + rel * ripple)))
    qs = [(rnd.randint(1, max_depth), rnd.randint(0, max_mults)) for _ in range(queries)]
    if repeat > 1:
        qs = qs + qs[:15]
    truth = [budget - per_depth * depth - per_mult * mults - cross * depth * mults
             for depth, mults in qs]
    return {"samples": samples, "queries": qs, "truth": truth}


def quality_of(preds, truth):
    mean = sum(abs(float(value)) for value in truth) / len(truth)
    error = sum(abs(float(pred) - float(actual)) for pred, actual in zip(preds, truth)) / len(truth)
    return max(0.0, 1.0 - error / max(1e-9, mean))


def check_preds(preds, workload):
    assert len(preds) == len(workload["queries"]), "answer count must match query count"
    for value in preds:
        assert isinstance(value, float) and math.isfinite(value), "invalid noise budget value"
    assert len({round(float(value), 6) for value in preds}) >= 3, "model must respond to inputs"


def check_functional():
    probe = {"samples": [(2, 1, 205.0), (4, 3, 178.0), (6, 6, 140.0), (8, 9, 96.0)],
             "queries": [(2, 1), (4, 3), (6, 6), (8, 9)]}
    model = mod.fit(probe["samples"])
    preds = mod.score(mod.deserialize(mod.serialize(model)), probe["queries"])
    check_preds(preds, probe)
    assert preds[0] > preds[1] > preds[2] > preds[3], f"budget must fall with profile: {preds}"


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN} for seed {seed}"
    assert size <= SIZE_MAX, f"size {size} above {SIZE_MAX} for seed {seed}"


def test_noise_budget_baseline():
    check_functional()
    assert_balanced(10901)


def test_deep_circuits():
    check_functional()
    assert_balanced(10902, max_depth=24, max_mults=14)


def test_multiply_heavy_circuits():
    check_functional()
    assert_balanced(10903, max_depth=18, max_mults=20)


def test_roundtrip_is_stable_and_deterministic():
    check_functional()
    workload = make_workload(10904, max_depth=20, max_mults=14)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = mod.score(mod.deserialize(data_first), workload["queries"])
    again = mod.score(mod.deserialize(data_second), workload["queries"])
    for left, right in zip(preds, again):
        assert abs(left - right) <= 1e-9, "restored model must score identically"
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN}"
    assert len(data_first) <= SIZE_MAX, f"size {len(data_first)} above {SIZE_MAX}"


def test_noisy_profiler_with_repeats():
    check_functional()
    assert_balanced(10905, max_depth=20, max_mults=16, rel=0.05, repeat=2)