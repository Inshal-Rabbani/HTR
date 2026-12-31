"""Check the archived sample counts, errors, R² gaps and exact rank tests."""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent / "results"


def read(name):
    return pd.read_csv(ROOT / f"{name}.csv", float_precision="round_trip")


def main():
    samples, counts = read("samples"), read("inputs")
    sweep, fixed = read("test1_runs"), read("control_equal_K")
    runs, means = read("test2_runs"), read("encoder_summary")
    correlations = read("spearman")
    assert len(samples) == 23992 and samples.file.is_unique
    assert len(sweep) == 135 and len(fixed) == 18
    assert len(runs) == 225 and len(correlations) == 30
    assert not runs.duplicated(["dataset", "method", "seed", "target_pct"]).any()
    assert runs.groupby(["dataset", "method", "seed"]).error_pct.nunique().eq(1).all()
    np.testing.assert_allclose(runs.gap, runs.R2_top - runs.R2_bottom)
    for row in counts.itertuples():
        part = samples[samples.dataset == row.dataset]
        assert part.split.value_counts().to_dict() == {"train": row.train, "test": row.test}
        assert part.groupby("split").class_id.nunique().eq(row.classes).all()
        for frame, metric in [(sweep, "accuracy_pct"), (fixed, "accuracy_pct"), (runs, "error_pct")]:
            n = frame.loc[frame.dataset == row.dataset, metric] * row.test / 100
            np.testing.assert_allclose(n, n.round())
    for row in means.itertuples():
        subset = runs[(runs.dataset == row.dataset) & (runs.method == row.method)]
        avg = subset.groupby("seed")[["gap", "error_pct"]].mean()
        np.testing.assert_allclose(
            [row.mean_gap, row.sd_gap, row.mean_error, row.sd_error],
            [avg.gap.mean(), avg.gap.std(), avg.error_pct.mean(), avg.error_pct.std()],
        )
    for row in correlations.itertuples():
        subset = runs[runs.method == row.method]
        if row.budget != "Mean gap":
            subset = subset[subset.target_pct == float(row.budget.rstrip("%"))]
        avg = subset.groupby("dataset")[["gap", "error_pct"]].mean()
        assert len(avg) == 3
        rho = spearmanr(avg.gap, avg.error_pct).statistic
        permuted = [spearmanr(avg.gap, p).statistic for p in itertools.permutations(avg.error_pct)]
        exact_p = np.mean(np.abs(permuted) >= abs(rho) - 1e-10)
        np.testing.assert_allclose([rho, exact_p], [row.rho, row.exact_p])
    print("Verified 23,992 samples, 153 classifier fits, 225 R² pairs and 30 rank tests.")


if __name__ == "__main__":
    main()
