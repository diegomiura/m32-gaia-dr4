"""Independent check of transit assignments and fits against the downloaded files."""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.linalg import solve

D = Path(__file__).resolve().parent
P = D / "output"


def read(p):
    return pd.read_csv(p, dtype={"source_id": str, "transit_id": str})


def vectors(ra, dec):
    a, b = np.deg2rad(ra), np.deg2rad(dec)
    return np.column_stack([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)])


def independently_fit(ang, y, times, predict=True):
    # Solve for the three coefficients by normal equations. Remove group
    # contributions to the cross-products for the prediction checks.
    basis = np.exp(2j * np.radians(ang))
    B = np.stack([basis.real, basis.imag, np.ones_like(y)], axis=1)
    xx = B.T @ B
    xy = B.T @ y
    co = solve(xx, xy, assume_a="pos")
    pred = B @ co
    ss = np.sum(np.square(y - y.mean()))
    r2 = 1 - np.sum(np.square(y - pred)) / ss
    if not predict:
        return [2 * np.hypot(co[0], co[1]), r2]
    group = np.r_[0, (np.diff(times) > 1).cumsum()]
    sse = baseline = 0.0
    for k in np.unique(group):
        keep = group == k
        x0 = B[keep]
        y0 = y[keep]
        beta = solve(xx - x0.T @ x0, xy - x0.T @ y0, assume_a="pos")
        sse += np.sum((y0 - x0 @ beta) ** 2)
        baseline += np.sum((y0 - (y.sum() - y0.sum()) / (len(y) - len(y0))) ** 2)
    return [2 * np.hypot(co[0], co[1]), r2, 1 - sse / baseline]


def audit():
    known = read(D.parent / "validation/output/ce_window.csv")
    known = known[known.usable]
    results = read(P / "published_scans.csv")
    visits = read(P / "transits.csv")
    assert list(known.source_id) == list(results.source_id)
    assert len(known) == len(results) == 61
    verify_matches(D, results, visits)


def verify_matches(directory, results, visits, raw_dir=None):
    raw_dir = directory / "raw" if raw_dir is None else raw_dir
    # Reconstruct pointings without using the bounding boxes or coordinates
    # from the matching algorithm. All batches and both fields enter one index.
    scans = pd.concat(
        [
            pd.read_csv(f).rename(columns=lambda k: k[:-1])
            for f in sorted(raw_dir.glob("scan*.csv"))
        ],
        ignore_index=True,
    ).drop_duplicates()
    scans = scans.sort_values("bjd_fov").reset_index(drop=True)
    all_times = scans.bjd_fov.to_numpy()
    xyz = vectors(scans.ra_fov, scans.dec_fov)
    all_visits = 0
    for r in results.itertuples():
        raw = read(raw_dir / f"epoch_{r.source_id}.csv").sort_values("g_obs_time")
        z = visits[visits.source_id == r.source_id]
        assert list(z.transit_id) == list(raw.transit_id)
        raw = raw.dropna(subset=["g_mag", "g_obs_time"])
        v = z[z.reason == "used"]
        assert list(v.transit_id) == list(raw.transit_id)
        np.testing.assert_allclose(v.g_mag, raw.g_mag, atol=1e-8, rtol=0)
        assert len(v) == r.n and v.group.nunique() == r.groups
        pos = vectors([r.gaia_ra], [r.gaia_dec])
        sep = np.sum((xyz - pos) ** 2, axis=1)
        tt = raw.g_obs_time.to_numpy()
        lo, hi = np.searchsorted(all_times, [tt - 120 / 86400, tt + 120 / 86400])
        ix = [a + np.argmin(sep[a:b]) for a, b in zip(lo, hi)]
        angles = scans.scan_angle_fov.to_numpy()[ix] % 180
        np.testing.assert_allclose(angles, v.angle, atol=1e-7, rtol=0)
        # For the one-per-pointing test, identify repeat indices independently.
        counts = raw.g_n_obs.to_numpy()
        unique = np.array(
            [
                j == np.argmax(np.where(np.array(ix) == p, counts, -1))
                for j, p in enumerate(ix)
            ]
        )
        assert r.shared_rows == sum(pd.Series(ix).duplicated(keep=False))
        for mask, suffix in [
            (np.ones(len(v), dtype=bool), ""),
            (counts >= 8, "_8ccd"),
            (unique, "_unique"),
            (raw.g_flux_over_error.to_numpy() >= 20, "_sn20"),
            (tt < 2500, "_early"),
            (tt >= 2500, "_late"),
            (v.fov.to_numpy() == 1, "_fov1"),
            (v.fov.to_numpy() == 2, "_fov2"),
        ]:
            assert mask.sum() == getattr(r, "n" + suffix)
            names = ["amplitude", "R2"] + (
                ["cv"] if suffix in ["", "_8ccd", "_unique"] else []
            )
            if len(names) == 2 and mask.sum() <= 3:
                assert all(pd.isna(getattr(r, k + suffix)) for k in names)
                continue
            fits = independently_fit(
                angles[mask],
                raw.g_mag.to_numpy()[mask],
                tt[mask],
                predict=len(names) == 3,
            )
            np.testing.assert_allclose(
                fits[: len(names)],
                [getattr(r, k + suffix) for k in names],
                atol=1e-8,
                rtol=0,
            )
        all_visits += len(v)
    assert len(visits) == results.n_raw.sum()
    print(
        "Verified source IDs, transit IDs and magnitudes, scan matches, amplitudes, R2 and omitted-group prediction scores for",
        len(results),
        "sources and",
        all_visits,
        "G measurements.",
    )


if __name__ == "__main__":
    audit()
