from pathlib import Path
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.table import Table

HERE = Path(__file__).resolve().parent
RAW, OUT = HERE / "raw", HERE / "output"


def design(d):
    a = np.deg2rad(d.angle.values) * 2
    return np.stack([np.ones_like(a), np.sin(a), np.cos(a)], axis=1)


def regression(d):
    X = design(d)
    y = d.g_mag.values
    c = np.linalg.lstsq(X, y, rcond=None)[0]
    pred = X @ c
    return c, pred, 1 - np.var(y - pred) / np.var(y)


def analyze():
    d = pd.read_csv(RAW / "epdata.csv")
    e = Table.read(RAW / "EPOCH_PHOTOMETRY.fits")
    print(e.colnames[:11], len(e))
    np.testing.assert_allclose(
        np.sort(e["g_mag" if "g_mag" in e.colnames else "G_MAG"]),
        np.sort(d.g_mag),
        atol=2e-5,
    )
    scans = []
    for i in [1, 2]:
        f = pd.read_csv(RAW / f"scan{i}.csv")
        f.columns = ["time", "ra", "dec", "angle"]
        f["fov"] = i
        scans.append(f)
    a = pd.concat(scans, ignore_index=True)
    sep = (
        SkyCoord(a.ra, a.dec, unit="deg")
        .separation(SkyCoord(197.8482064, 34.4253618, unit="deg"))
        .deg
    )
    for idx, x in d.iterrows():
        dt = abs(a.time - x.g_obs_time) * 86400
        # Nearest on-sky tabulated field center within +/- 2 minutes.
        use = dt < 120
        if not use.any():
            continue
        i = np.where(use)[0][sep[use].argmin()]
        d.loc[idx, ["fov", "angle", "sep_deg", "dt_s"]] = [
            a.fov[i],
            a.angle[i] % 180,
            sep[i],
            dt[i],
        ]
    print(d[["dt_s", "sep_deg", "angle"]].describe().round(3))
    ok = d.dropna(subset=["angle", "g_mag"]).copy()
    ok["group"] = (ok.g_obs_time.diff().fillna(10) > 1).cumsum()
    c, y, r2 = regression(ok)
    ok["fit_mag"] = y
    ok["resid"] = ok.g_mag - y
    print(
        "ALL",
        len(ok),
        len(ok.group.unique()),
        "coeff",
        c,
        "peak-to-peak",
        2 * np.linalg.norm(c[1:]),
        "R2",
        r2,
        "RMS",
        ok.g_mag.std(ddof=0),
        ok.resid.std(ddof=0),
    )
    for block in ok.group.unique():
        training = ok[ok.group != block]
        hold = ok[ok.group == block]
        ok.loc[hold.index, "holdout"] = design(hold) @ regression(training)[0]
        ok.loc[hold.index, "mean_holdout"] = training.g_mag.mean()
    print(
        "withheld by visit group",
        1
        - ((ok.g_mag - ok.holdout) ** 2).sum()
        / ((ok.g_mag - ok.mean_holdout) ** 2).sum(),
    )
    for cut in [
        ok.g_n_obs.ge(8),
        ok.g_flux_over_error.ge(20),
        ok.g_obs_time.lt(2500),
        ok.g_obs_time.ge(2500),
        ok.fov == 1,
        ok.fov == 2,
    ]:
        cc, _, rr = regression(ok[cut])
        print("subset", sum(cut), cc.round(4), rr)
    ok.to_csv(OUT / "angles.csv", index=False)
    return ok, c


if __name__ == "__main__":
    analyze()
