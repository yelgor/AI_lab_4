"""Paired bootstrap comparisons on saved validation predictions."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SEED = 42
SAMPLES = 10_000
COMPARISONS = [
    ("ensemble_validation.csv", "baseline", "ensemble"),
    ("consensus_validation.csv", "baseline", "consensus"),
]


def compare(filename, reference, candidate):
    frame = pd.read_csv(RESULTS / filename, dtype=str, keep_default_na=False)
    if frame.empty or not frame["id"].is_unique or frame["expected"].eq("").any():
        raise ValueError(f"Invalid validation rows in {filename}")

    baseline_correct = frame[reference].ne("") & frame[reference].eq(frame["expected"])
    candidate_correct = frame[candidate].ne("") & frame[candidate].eq(frame["expected"])
    delta = candidate_correct.astype(int).to_numpy() - baseline_correct.astype(int).to_numpy()

    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, len(frame), size=(SAMPLES, len(frame)))
    sampled_differences = delta[indices].mean(axis=1)
    lower, upper = np.quantile(sampled_differences, [0.025, 0.975])

    return {
        "source": filename,
        "reference": reference,
        "candidate": candidate,
        "n": len(frame),
        "reference_correct": int(baseline_correct.sum()),
        "candidate_correct": int(candidate_correct.sum()),
        "improved": int((delta > 0).sum()),
        "regressed": int((delta < 0).sum()),
        "difference": float(delta.mean()),
        "bootstrap_ci_low": float(lower),
        "bootstrap_ci_high": float(upper),
        "bootstrap_positive_fraction": float((sampled_differences > 0).mean()),
        "samples": SAMPLES,
        "seed": SEED,
    }


def main():
    summary = pd.DataFrame(compare(*comparison) for comparison in COMPARISONS)
    path = RESULTS / "bootstrap_summary.csv"
    summary.to_csv(path, index=False, float_format="%.6f")
    print(summary.to_string(index=False))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
