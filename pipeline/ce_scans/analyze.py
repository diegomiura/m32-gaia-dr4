"""Reproduce field 19 and apply the same unweighted harmonic to the fixed CZ15 sample.

Reads only archived Gaia DR4 data. Run from the project root with Python -B.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from fetch import sample, checked, requests_for_sample, RAW, ROOT, OUT

sys.path.insert(0, str(ROOT))
from field19.angle import design, regression

F19 = ROOT / "field19"


def read_scans(paths):
    frames = []
    for j, path in enumerate(paths, 1):
        f = pd.read_csv(path)
        assert list(f) == [
            n + str(j) for n in ("bjd_fov", "ra_fov", "dec_fov", "scan_angle_fov")
        ]
        f.columns = ["time", "ra", "dec", "angle"]
        f["fov"] = j
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def match(path, scan, source, ra, dec):
    t = (
        pd.read_csv(path, dtype={"source_id": str, "transit_id": str})
        .sort_values("g_obs_time")
        .reset_index(drop=True)
    )
    assert set(t.source_id) == {source} and t.transit_id.is_unique
    assert t.g_mag.dropna().between(0, 40).all()
    t = t[
        [
            "source_id",
            "transit_id",
            "g_obs_time",
            "g_mag",
            "g_n_obs",
            "g_flux_over_error",
            "transit_proc_flags",
        ]
    ].copy()
    # Restore the query box for this object when multiple objects share a TAP response.
    keep = (scan.ra - ra).abs() <= 0.625 / np.cos(np.deg2rad(abs(dec) + 0.625)) + 1e-7
    scan = scan[keep & ((scan.dec - dec).abs() <= 0.6250001)].reset_index(drop=True)
    sep = (
        SkyCoord(scan.ra, scan.dec, unit="deg")
        .separation(SkyCoord(ra, dec, unit="deg"))
        .deg
    )
    time = scan.time.to_numpy()
    t["reason"] = "used"
    t["same_pointing"] = False
    for row in t.itertuples():
        if not np.isfinite(row.g_mag + row.g_obs_time):
            t.loc[row.Index, "reason"] = "missing magnitude or time"
            continue
        dt = abs(time - row.g_obs_time) * 86400
        elig = np.flatnonzero(dt < 120)
        if len(elig) == 0:
            t.loc[row.Index, "reason"] = "no pointing"
            continue
        i = elig[np.argmin(sep[elig])]
        t.loc[row.Index, "pointing_bjd"] = time[i]
        t.loc[row.Index, ["angle", "fov", "dt_s", "sep_deg"]] = [
            scan.angle.iloc[i] % 180,
            scan.fov.iloc[i],
            dt[i],
            sep[i],
        ]
    valid = t.reason == "used"
    t.loc[valid, "same_pointing"] = t[valid].duplicated(
        ["fov", "pointing_bjd"], keep=False
    )
    t.loc[valid, "group"] = (t[valid].g_obs_time.diff().fillna(10) > 1).cumsum()
    return t


def metrics(t):
    d = t[t.reason == "used"].copy()
    ng = d.group.nunique()
    m = dict(
        n_raw=len(t),
        n=len(d),
        groups=ng,
        dm_missing=len(t) - len(d),
        max_dt_s=d.dt_s.max(),
        max_sep_deg=d.sep_deg.max(),
        median_g=d.g_mag.median(),
        angle_span=180 - np.diff(np.r_[np.sort(d.angle), d.angle.min() + 180]).max(),
        status="insufficient rank",
    )
    if len(d) <= 3 or np.linalg.matrix_rank(design(d)) < 3 or d.g_mag.var() == 0:
        return m
    co, pred, r2 = regression(d)
    t.loc[d.index, "fit_mag"] = pred
    m.update(
        a=co[0],
        b=co[1],
        c=co[2],
        amplitude=2 * np.linalg.norm(co[1:]),
        R2=r2,
        rms=d.g_mag.std(ddof=0),
        resid_rms=np.std(d.g_mag - pred),
        condition=np.linalg.cond(design(d)),
        status="fit only",
    )
    delta = []
    for g in d.group.unique():
        training = d[d.group != g]
        hold = d[d.group == g]
        if len(training) <= 3 or np.linalg.matrix_rank(design(training)) < 3:
            return m
        cc = regression(training)[0]
        delta.append(2 * np.linalg.norm(cc[1:]))
        t.loc[hold.index, "holdout"] = design(hold) @ cc
        t.loc[hold.index, "mean_holdout"] = training.g_mag.mean()
    y = t.loc[d.index]
    cv = (
        1 - ((y.g_mag - y.holdout) ** 2).sum() / ((y.g_mag - y.mean_holdout) ** 2).sum()
    )
    m.update(cv=cv, drop_group_min=min(delta), drop_group_max=max(delta), status="ok")
    return m


def analyze(t):
    m = metrics(t)
    # A few pairs of distinct archive rows share one commanded pointing.
    # Check that keeping only the longer record does not drive the comparison.
    m["shared_rows"] = int(t.same_pointing.sum())
    distinct = m
    if m["shared_rows"]:
        once = t[t.reason == "used"].sort_values(
            ["g_n_obs", "g_obs_time"], ascending=[False, True]
        )
        once = (
            once.drop_duplicates(["fov", "pointing_bjd"])
            .sort_values("g_obs_time")
            .copy()
        )
        once["group"] = (once.g_obs_time.diff().fillna(10) > 1).cumsum()
        distinct = metrics(once)
    for k in ("n", "amplitude", "R2", "cv"):
        m[k + "_unique"] = distinct.get(k, np.nan)
    # Same CCD-count check as in the paper, using the same transit matches.
    sub = t[(t.reason == "used") & (t.g_n_obs >= 8)].copy()
    sub["group"] = (sub.g_obs_time.diff().fillna(10) > 1).cumsum()
    z = metrics(sub)
    for k in ("n", "amplitude", "R2", "cv"):
        m[k + "_8ccd"] = z.get(k, np.nan)
    # Retain the other split-sample fits printed by field19/angle.py as well.
    v = t[t.reason == "used"]
    for suffix, mask in [
        ("sn20", v.g_flux_over_error >= 20),
        ("early", v.g_obs_time < 2500),
        ("late", v.g_obs_time >= 2500),
        ("fov1", v.fov == 1),
        ("fov2", v.fov == 2),
    ]:
        box = v[mask]
        m["n_" + suffix] = len(box)
        if (
            len(box) > 3
            and np.linalg.matrix_rank(design(box)) == 3
            and box.g_mag.var() > 0
        ):
            co, _, r2 = regression(box)
            m["amplitude_" + suffix] = 2 * np.linalg.norm(co[1:])
            m["R2_" + suffix] = r2
    return m


def reference():
    g = pd.read_csv(F19 / "raw/gaia.csv", dtype={"source_id": str}).iloc[0]
    s = read_scans([F19 / f"raw/scan{i}.csv" for i in (1, 2)])
    t = match(F19 / "raw/epdata.csv", s, g.source_id, g.ra, g.dec)
    m = analyze(t)
    prev = pd.read_csv(F19 / "output/angles.csv", dtype={"transit_id": str})
    assert list(prev.transit_id) == list(t.transit_id)
    for k in ["angle", "group", "fit_mag", "holdout", "mean_holdout"]:
        np.testing.assert_allclose(t[k], prev[k], rtol=0, atol=1.0e-8)
    prior = pd.read_csv(F19 / "output/scan_comparison.csv").iloc[0]
    for k in ["amplitude", "R2", "cv", "n"]:
        assert np.isclose(prior[k], m[k], rtol=0, atol=1.0e-7)
    return dict(name="SDSS J131123.56+342531.3", source_id=g.source_id, **m)


def summaries(data, ref):
    summary = []
    metrics = [
        "n",
        "groups",
        "amplitude",
        "R2",
        "cv",
        "amplitude_8ccd",
        "R2_8ccd",
        "cv_8ccd",
    ]
    metrics.extend(
        k + "_" + suffix
        for suffix in ["unique", "sn20", "early", "late", "fov1", "fov2"]
        for k in ["amplitude", "R2"]
    )
    for k in metrics:
        d = data[k].dropna()
        summary.append(
            dict(
                metric=k,
                n=len(d),
                min=d.min(),
                p25=d.quantile(0.25),
                median=d.median(),
                p75=d.quantile(0.75),
                max=d.max(),
                field19=ref[k],
                at_least_field19=int((d >= ref[k]).sum()),
            )
        )
    return pd.DataFrame(summary)


def save(d, name):
    d.to_csv(OUT / (name + ".csv"), index=False, float_format="%.12g")


def main():
    OUT.mkdir(exist_ok=True)
    for name, req in requests_for_sample():
        checked(name, req)
    ref = reference()
    sources = sample()
    results, visits = [], []
    for i, r in enumerate(sources):
        if i % 6 == 0:
            scan = read_scans([RAW / f"scan_{i//6:02d}_{j}.csv" for j in (1, 2)])
        sid = r["source_id"]
        t = match(
            RAW / f"epoch_{sid}.csv",
            scan,
            sid,
            float(r["gaia_ra"]),
            float(r["gaia_dec"]),
        )
        one = {
            k: r[k]
            for k in (
                "name",
                "idx",
                "source_id",
                "z",
                "gaia_ra",
                "gaia_dec",
                "phot_g_mean_mag",
                "field",
            )
        }
        one.update(analyze(t))
        results.append(one)
        visits.append(t)
    data = pd.DataFrame(results)
    all_t = pd.concat(visits, ignore_index=True)
    assert data.source_id.nunique() == len(data) == 61
    assert set(data.source_id) == set(all_t.source_id)
    for k in ("amplitude", "R2", "cv"):
        data[k + "_ge_field19"] = data[k] >= ref[k]
    data["both_ge_field19"] = data.amplitude_ge_field19 & data.R2_ge_field19
    data["cv_positive"] = data.cv > 0
    save(data, "published_scans")
    save(all_t, "transits")
    save(pd.DataFrame([ref]), "target")
    stats = summaries(data, ref)
    save(stats, "summary")
    print("Target reproduced. 61 objects:", data.status.value_counts().to_dict())
    print(
        "Eligibility",
        all_t.reason.value_counts().to_dict(),
        "max offsets",
        all_t.dt_s.max(),
        all_t.sep_deg.max(),
    )
    print(stats.round(5).to_string(index=False))
    print(
        "at least both",
        int(data.both_ge_field19.sum()),
        "cv>0",
        int(data.cv_positive.sum()),
        "max cond",
        data.condition.max(),
    )
    print("largest R2 values")
    print(
        data.nlargest(5, "R2")[["name", "n", "groups", "amplitude", "R2", "cv"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
