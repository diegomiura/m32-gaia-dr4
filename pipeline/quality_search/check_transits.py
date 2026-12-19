"""Independent check of all fitted scan curves and held-visit predictions."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TRANSITS = [
    "ce_scans/output/transits", "pm_scans/output/transits",
    "search150/output/added_transits", "spec_scans/output/transits",
    "quality_search/output/new_transits", "field19/output/angles",
    "search150/output/faint_transits",
]


def read(name):
    return pd.read_csv(ROOT / (name + ".csv"), dtype={"source_id": str, "transit_id": str})


def check_curve(visits, fit):
    visits = visits.sort_values("g_obs_time")
    groups = (visits.g_obs_time.diff().fillna(8) > 1).cumsum().to_numpy()
    assert fit.groups == groups.max() and fit.n == len(visits)
    angle = np.deg2rad(2 * visits.angle.to_numpy())
    y = visits.g_mag.to_numpy()
    design = np.column_stack([np.cos(angle), np.sin(angle), np.ones(len(y))])
    inverse = np.linalg.pinv(design)
    coeff = inverse @ y
    residual = y - design @ coeff
    amplitude = 2 * np.hypot(*coeff[:2])
    r2 = 1 - np.mean(residual**2) / y.var()
    hat = design @ inverse
    held = np.zeros(len(y))
    baseline = np.zeros(len(y))
    # Delete each group algebraically, independently of the original refits.
    for group in range(1, int(fit.groups) + 1):
        idx = np.flatnonzero(groups == group)
        block = np.eye(len(idx)) - hat[np.ix_(idx, idx)]
        held[idx] = np.linalg.solve(block, residual[idx])
        baseline[idx] = y[idx] - (y.sum() - y[idx].sum()) / (len(y) - len(idx))
    score = 1 - (held @ held) / (baseline @ baseline)
    np.testing.assert_allclose(held, y - visits.holdout, rtol=0, atol=1e-7)
    np.testing.assert_allclose(baseline, y - visits.mean_holdout, rtol=0, atol=1e-7)
    return amplitude - fit.amplitude, r2 - fit.R2, score - fit.cv


def main():
    fits = read("quality_search/output/all_fits").set_index("source_id")
    assert fits.index.is_unique
    visits = pd.concat([read(name) for name in TRANSITS], ignore_index=True)
    assert len(visits) == 67431 and len(fits) == 895
    assert visits[["g_obs_time", "g_mag"]].isna().all(axis=1).sum() == 50
    valid = visits.dropna(subset=["g_mag", "g_obs_time"])
    assert len(valid) == 67381 and set(valid.source_id) == set(fits.index)
    assert not valid[["transit_id", "source_id"]].duplicated().any()
    errors = [check_curve(group, fits.loc[sid]) for sid, group in valid.groupby("source_id")]
    worst = np.abs(errors).max(axis=0)
    print("Maximum differences in peak-to-peak range, R² and prediction score:", worst)
    assert np.all(worst < 1e-7), worst


if __name__ == "__main__":
    main()
