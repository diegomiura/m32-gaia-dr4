"""Compare field 19 to nearby high-motion sources and the original catalogs."""
from look import *
from angle import regression
from scipy.stats import spearmanr
import hashlib, json


def verify():
    for f in sorted(RAW.glob("*.json")):
        assert (
            hashlib.sha256(f.with_suffix("").read_bytes()).hexdigest()
            == json.loads(f.read_text())["sha256"]
        ), f.name


def fit(d):
    c, pred, r2 = regression(d)
    held = d.copy()
    for g in d.group.unique():
        training = d[d.group != g]
        a = np.radians(2 * d.loc[d.group == g, "angle"])
        x, y, z = regression(training)[0]
        held.loc[d.group == g, "cv"] = x + y * np.sin(a) + z * np.cos(a)
        held.loc[d.group == g, "mu"] = training.g_mag.mean()
    cv = 1 - ((held.g_mag - held.cv) ** 2).sum() / ((held.g_mag - held.mu) ** 2).sum()
    return dict(
        sid=d.source_id.iloc[0],
        G=d.g_mag.median(),
        n=len(d),
        ng=d.group.nunique(),
        amplitude=2 * np.linalg.norm(c[1:]),
        R2=r2,
        cv=cv,
        sigma=d.g_mag.std(ddof=0),
        resid=(d.g_mag - pred).std(ddof=0),
    )


def epoch_check():
    d = pd.read_csv(OUT / "angles.csv").sort_values("g_obs_time")
    series = [fit(d)]
    for f in sorted(RAW.glob("epoch_*.csv")):
        s = (
            pd.read_csv(f)
            .dropna(subset=["g_mag", "g_obs_time"])
            .sort_values("g_obs_time")
        )
        # Use only close-in-time scans. At offsets <2 arcmin the direction is common to high accuracy.
        x = pd.merge_asof(
            s,
            d[["g_obs_time", "group", "angle"]],
            on="g_obs_time",
            direction="nearest",
            tolerance=30 / 86400,
        ).dropna(subset=["angle"])
        assert len(x) > 35 and x.g_obs_time.is_unique
        series.append(fit(x))
    out = pd.DataFrame(series)
    out.to_csv(OUT / "scan_comparison.csv", index=False, float_format="%.8g")
    print(out.round(3).to_string(index=False))
    return out


def contrasts():
    d = pd.read_csv(HERE.parent / "extension/output/field_audit_26.csv")
    d["x"] = d.phot_g_mean_mag - d.psfMag_r
    d = d[
        d.footprint
        & d.outside_mask
        & d.good_optical
        & d.unique
        & d.reliable.eq(True)
        & d.valid_g.eq(True)
        & d.pm_sig.ge(10)
        & d.psfMag_r.between(18.4847, 20.4847)
        & d.gr.between(0.91254316 - 0.2, 0.91254316 + 0.2)
    ]
    print("field stars", len(d), d.x.describe().round(4).to_dict())
    d[["hostfield", "objID", "psfMag_r", "gr", "x", "pm_sig"]].to_csv(
        OUT / "color_controls.csv", index=False
    )
    print("Distinct comparison SDSS IDs", d.objID.nunique())
    ce = pd.read_csv(HERE.parent / "validation/output/ce_window.csv").query("usable")
    print("CZ15 G-r", (ce.phot_g_mean_mag - ce.psfMag_r).describe().round(3).to_dict())
    return d, ce


def ps1():
    f = [RAW / "detection.csv", *sorted(RAW.glob("ps1*.csv"))]
    a = pd.concat([pd.read_csv(x) for x in f], ignore_index=True)
    a = a[
        (a.psfFluxErr > 0)
        & (a.psfFlux > 10 * a.psfFluxErr)
        & (a.apFlux > 0)
        & (a.psfQfPerfect > 0.9)
        & (a.momentRH > 0)
        & (a.psfMinorFWHM > 0)
        & (a.psfMajorFWHM > 0)
    ].copy()
    a["psfmag"] = -2.5 * np.log10(a.psfFlux / 3631)
    a["apdiff"] = 2.5 * np.log10(a.apFlux / a.psfFlux)
    a["fwhm"] = np.sqrt(a.psfMinorFWHM * a.psfMajorFWHM)
    target = 149311978482031065
    assert not a.duplicated(["imageID", "objID"]).any()
    t = a[a.objID != target]
    print("PS1 comparisons", t.objID.nunique())
    refs = t.groupby("imageID").agg(
        mrh=("momentRH", "median"),
        apref=("apdiff", "median"),
        fwhmref=("fwhm", "median"),
        n=("objID", "size"),
    )
    z = a[a.objID == target].merge(refs[refs.n >= 3], on="imageID")
    z["relative_momentRH"] = z.momentRH / z.mrh
    z["relap"] = z.apdiff - z.apref
    z["band"] = z.filterID.map(dict(enumerate("grizy", 1)))
    z[
        [
            "imageID",
            "band",
            "obsTime",
            "n",
            "fwhmref",
            "psfmag",
            "relative_momentRH",
            "relap",
        ]
    ].to_csv(OUT / "exposures.csv", index=False, float_format="%.10g")
    print(
        "relative momentRH",
        len(z),
        sum(z.relative_momentRH > 1),
        z.relative_momentRH.median(),
        "excess",
        z.relap.median(),
    )
    for b, g in z.groupby("band"):
        print(
            b,
            len(g),
            "relative momentRH %.3f" % g.relative_momentRH.median(),
            "PSF magnitude vs seeing %.3f" % spearmanr(g.fwhmref, g.psfmag).statistic,
        )


def main():
    verify()
    epoch_check()
    contrasts()
    ps1()


if __name__ == "__main__":
    main()
