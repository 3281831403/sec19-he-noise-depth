"""Deterministic benchmark for sec19-he-noise-depth.

Runs one profiled circuit grid at the chosen scale, prints the noise budget
estimate quality and the model size, and compares both with the thresholds.
"""

import argparse
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sec19_he_noise_depth as mod

QUALITY_MIN = 0.94
SIZE_MAX = 200

SCENES = {
    "small": {"max_depth": 6, "max_mults": 5},
    "large": {"max_depth": 16, "max_mults": 12},
}


def make_workload(seed, max_depth=16, max_mults=12, budget=220.0, per_depth=4.0, per_mult=1.0,
                  cross=1.2, rel=0.02, queries=60):
    rnd = random.Random(seed)
    samples = []
    for depth in range(1, max_depth + 1):
        for mults in range(0, max_mults + 1):
            ripple = ((depth * 13 + mults * 29 + seed) % 23) / 11.0 - 1.0
            value = budget - per_depth * depth - per_mult * mults - cross * depth * mults
            samples.append((depth, mults, value * (1.0 + rel * ripple)))
    qs = [(rnd.randint(1, max_depth), rnd.randint(0, max_mults)) for _ in range(queries)]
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


def run(scale, seed):
    workload = make_workload(seed, **SCENES[scale])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    size = len(data)
    passed = quality >= QUALITY_MIN and size <= SIZE_MAX
    print("scale=%-5s quality=%.4f (min %.2f) size=%d bytes (max %d) pass=%s"
          % (scale, quality, QUALITY_MIN, size, SIZE_MAX, passed))
    return passed


def main():
    parser = argparse.ArgumentParser(description="run the deterministic benchmark")
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    results = [run(scale, args.seed) for scale in scales]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())