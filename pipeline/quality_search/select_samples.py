"""Apply the optical and astrometric quality criteria to the full parent catalogs."""
from retrieve import ROOT, OUT, read, frames, additions, host_parent
import pandas as pd
import numpy as np


def save(d, name):
    OUT.mkdir(exist_ok=True)
    d.to_csv(OUT / (name + ".csv"), index=False, float_format="%.14g")


def classify(label, d):
    d = d.copy()
    # Apply the same explicit quality criteria before inspecting the statistics.
    use = (
        d["unique"].eq(True)
        & d.unreliable_g_photometry.eq(False)
        & np.isfinite(d.phot_g_mean_mag)
        & d.unreliable_astrometry.eq(False)
        & d.astrometry_origin.eq("all_source_astrometry")
        & d.astrometric_params.isin([31, 95])
        & d.pmra_pmdec_corr.abs().lt(1)
        & d[["pmra_error", "pmdec_error", "parallax_error"]].gt(0).all(axis=1)
        & np.isfinite(d[["pmra", "pmdec", "parallax", "tentative_parallax_bias"]]).all(
            axis=1
        )
    )
    assert (use == (d["unique"].eq(True) & d.reliable.eq(True))).all()
    if label != "host":
        assert ((use & d.phot_g_mean_mag.le(20.5)) == d.usable).all()
    q = d[use]
    assert q.source_id.is_unique and q.source_id.notna().all()
    err = q[["pmra_error", "pmdec_error"]].to_numpy()
    cov = err[:, :, None] * err[:, None, :]
    cov[:, 0, 1] *= q.pmra_pmdec_corr.to_numpy()
    cov[:, 1, 0] *= q.pmra_pmdec_corr.to_numpy()
    v = q[["pmra", "pmdec"]].to_numpy()
    mu = np.sqrt(np.einsum("ni,nij,nj->n", v, np.linalg.inv(cov), v))
    pi = (q.parallax - q.tentative_parallax_bias) / q.parallax_error
    np.testing.assert_allclose(mu, q.pm_sig, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(pi, q.plx_sig, rtol=1e-6, atol=1e-6)
    d["quality"] = use
    d["low_motion"] = False
    d.loc[use, "low_motion"] = (mu < 5) & (abs(pi) < 5)
    assert (d.low_motion == (use & d.quiet.eq(True))).all()
    d["cohort"] = label
    d["above_old_limit"] = d.phot_g_mean_mag.astype("Float64").gt(20.5)
    if label in ["three", "twelve"]:
        d = d[d["class"].isin(["STAR", "QSO"])].copy()
        assert d.zWarning.eq(0).all()
        for field, t in d.groupby("field"):
            f = (
                "pilot/raw/reference/window/" + field + "_spec"
                if label == "three"
                else "validation/raw/" + field
            )
            path = ROOT / (f + ".csv")
            raw = pd.read_csv(
                path, comment="#", dtype={"specObjID": str}, low_memory=False
            )
            x = t.merge(
                raw, on="specObjID", suffixes=("", "_raw"), validate="one_to_one"
            )
            assert (
                len(x) == len(t)
                and x.zWarning_raw.eq(0).all()
                and x["class"].equals(x.class_raw)
            )
            np.testing.assert_allclose(
                x.specz, x.z if label == "three" else x.specz_raw, atol=1e-8
            )
    return d


def diagnostic(ce, candidates, stars):
    stars = stars[stars.quality & stars["class"].eq("STAR") & stars.fit_pct.notna()]
    rows = []
    for g in pd.concat([ce[ce.quality], candidates], ignore_index=True).itertuples():
        delta = abs(stars.phot_g_mean_mag - g.phot_g_mean_mag)
        ids = (
            delta[(delta <= 0.5) & stars.source_id.ne(g.source_id)]
            .sort_values(kind="stable")
            .index[:40]
        )
        ref = stars.loc[ids]
        assert len(ref) >= 20
        threshold = np.percentile(ref.fit_pct, 95)
        rows.append(
            dict(
                source_id=g.source_id,
                cohort=g.cohort,
                phot_g_mean_mag=g.phot_g_mean_mag,
                poor_fit_pct=g.fit_pct,
                n_ref=len(ref),
                threshold=threshold,
                excess=g.fit_pct > threshold,
                reference_ids=" ".join(ref.source_id),
            )
        )
    v = pd.DataFrame(rows)
    print("Image diagnostic", len(stars), "reference stars")
    print(
        v.groupby("cohort").excess.agg(["size", "sum"]),
        "ties at 0",
        v[v.poor_fit_pct.eq(0) & v.threshold.eq(0)].cohort.value_counts(),
        v.n_ref.min(),
    )
    save(v, "image_fit")


def main():
    data = {key: classify(key, d) for key, d in frames()}
    p = data["host"]
    assert len(p) == 133 and p.specObjID.isna().all()
    assert p.matched.equals(p["unique"]) and p.matched.equals(p.source_id.notna())
    assert p.loc[p.matched & ~p.quality, "unreliable_astrometry"].eq(True).all()
    p["unclassified_reason"] = np.select(
        [~p.matched, p.matched & ~p.quality],
        ["no Gaia match within 1 arcsec", "Gaia astrometry flagged unreliable"],
        default="",
    )
    p["candidate"] = p.low_motion & ~p.spec_conflict & ~p.known
    assert (p.candidate == p.low_motion).all()
    p["outcome"] = np.select(
        [~p.quality, p.pm_sig.ge(5), p.candidate],
        ["unclassified", "proper motion", "candidate"],
        default="other",
    )
    assert p.outcome.value_counts().to_dict() == {
        "proper motion": 111,
        "unclassified": 20,
        "candidate": 2,
    }
    # Stratify after selection. Use observed r, even when extinction correction
    # moves the source across the descriptive boundary at 21 mag.
    faint = p.psfMag_r.ge(21)
    assert faint.sum() == 14 and p.loc[faint, "outcome"].eq("unclassified").all()
    assert p.loc[faint, "matched"].sum() == 1
    print(pd.crosstab(faint, p.unclassified_reason.replace("", "usable")))
    print(pd.crosstab(p.outcome, p.above_old_limit))
    print(
        "Minimum rejected motion",
        p.loc[p.outcome.eq("proper motion"), "pm_sig"].min(),
        "positive parallax",
        (p.quality & p.plx_sig.ge(5)).sum(),
    )
    shared = [
        "source_id",
        "phot_g_mean_mag",
        "gaia_ra",
        "gaia_dec",
        "ref_epoch",
        "unreliable_g_photometry",
        "unreliable_astrometry",
        "astrometry_origin",
        "astrometric_params",
        "pmra",
        "pmdec",
        "pmra_error",
        "pmdec_error",
        "pmra_pmdec_corr",
        "parallax",
        "parallax_error",
        "tentative_parallax_bias",
        "pm_sig",
        "plx_sig",
        "fit_pct",
        "quality",
        "low_motion",
        "above_old_limit",
        "cohort",
    ]
    cols = [
        "hostfield",
        "host_objID",
        "host_z",
        "objID",
        "ra",
        "dec",
        "R_kpc",
        "r0",
        "gr",
        "ri",
        "Mr_if_host",
        "psfWidth_r",
        "gaia_sep_as",
        "known",
        "spec_conflict",
        "outcome",
        "candidate",
    ] + shared
    optical_cols = cols + [
        "psfMag_r",
        "extinction_r",
        "psfMagErr_g",
        "psfMagErr_r",
        "psfMagErr_i",
        "matched",
        "gaia_n2",
        "unique",
        "unclassified_reason",
    ]
    save(p[optical_cols], "optical")
    save(
        p.loc[
            faint,
            [
                "hostfield",
                "objID",
                "ra",
                "dec",
                "R_kpc",
                "psfMag_r",
                "psfMagErr_r",
                "r0",
                "gr",
                "ri",
                "Mr_if_host",
                "matched",
                "gaia_n2",
                "source_id",
                "gaia_sep_as",
                "phot_g_mean_mag",
                "unreliable_astrometry",
                "quality",
                "outcome",
                "unclassified_reason",
            ],
        ],
        "faint_optical",
    )
    a = p[p.candidate].copy().sort_values("hostfield", ascending=False)
    a["r_err"] = a.psfMagErr_r
    a["gr_err"] = np.hypot(a.psfMagErr_g, a.psfMagErr_r)
    a["ri_err"] = np.hypot(a.psfMagErr_r, a.psfMagErr_i)
    a["corrected_parallax"] = a.parallax - a.tentative_parallax_bias
    a["sep_arcsec"] = a.R_kpc / a.scale
    a = a.merge(
        read("paper_review/output/archive_checks")[
            ["source_id", "G_err_formal", "ps1_r_difference"]
        ],
        on="source_id",
        validate="one_to_one",
    )
    assert list(a.hostfield) == [19, 3]
    extra = [
        "r_err",
        "gr_err",
        "ri_err",
        "G_err_formal",
        "corrected_parallax",
        "sep_arcsec",
        "ps1_r_difference",
    ]
    save(a[cols + extra], "candidates")
    print(
        a[
            ["hostfield", "ra", "dec", "r0", "gr", "ri", "pmra", "pmdec"] + extra
        ].to_string(index=False)
    )
    src = host_parent()
    masks = [
        src.parent,
        src.area,
        src.photometry,
        src.optical,
        src.optical & src["unique"],
    ]
    masks += [
        src.objID.isin(p.loc[p[k], "objID"])
        for k in ("quality", "low_motion", "candidate")
    ]
    steps = [
        "parent",
        "footprint and masks",
        "photometry",
        "colors and luminosity",
        "unique match",
        "usable Gaia",
        "motion and parallax",
        "candidate",
    ]
    rows = []
    bright = src.psfMag_r.lt(21)
    for i, (mask, name) in enumerate(zip(masks, steps, strict=True)):
        if i:
            assert not (mask & ~masks[i - 1]).any()
        src.loc[mask, "last_stage"] = name
        rows.append(
            [
                name,
                mask.sum(),
                (mask & src.R_kpc.lt(25)).sum(),
                (mask & bright).sum(),
                (mask & ~bright).sum(),
            ]
        )
    assert src.objID.is_unique and src.hostfield.nunique() == 26
    save(
        src[
            [
                "hostfield",
                "objID",
                "source_id",
                "ra",
                "dec",
                "R_kpc",
                "psfMag_r",
                "last_stage",
            ]
        ],
        "parent",
    )
    save(
        pd.DataFrame(
            rows,
            columns=[
                "step",
                "remaining",
                "inside_25",
                "observed_r_lt_21",
                "observed_r_21_to_22p5",
            ],
        ),
        "selection",
    )
    ce = data["CZ15"]
    assert (
        len(ce),
        ce.matched.sum(),
        ce["unique"].sum(),
        ce.quality.sum(),
        ce.low_motion.sum(),
    ) == (122, 121, 114, 62, 62)
    assert ce.type.eq(3).all()
    save(ce[["name", "z", "type", "matched", "unique"] + shared], "published")
    diagnostic(ce, a, data["three"])
    spec = pd.concat([data["three"], data["twelve"]], ignore_index=True)
    assert spec.specObjID.is_unique and spec.loc[spec.quality, "source_id"].is_unique
    assert len(spec) == 2420 and spec.low_motion.sum() == 720
    save(spec[["specObjID", "class", "specz", "field", "unique"] + shared], "spectra")
    print(spec.groupby(["cohort", "class"])[["quality", "low_motion"]].sum())
    print(spec[spec.low_motion & spec["class"].eq("STAR")].field.value_counts())
    d = pd.concat(
        [
            p.assign(population="host"),
            ce.assign(population="CZ15"),
            spec.assign(population=spec["class"]),
        ],
        ignore_index=True,
    )
    use = (
        d["unique"].eq(True)
        & d.unreliable_g_photometry.eq(False)
        & np.isfinite(d.phot_g_mean_mag)
    )
    d = d[use].copy()
    d["G_bin"] = pd.cut(d.phot_g_mean_mag, [-np.inf, 19.5, 20, 20.5, 21, np.inf])
    bins = (
        d.groupby(["population", "G_bin"], observed=False)
        .agg(
            matched=("source_id", "size"),
            usable=("quality", "sum"),
            pass_astrometry=("low_motion", "sum"),
        )
        .reset_index()
    )
    print(bins.to_string(index=False))
    save(bins, "magnitude_bins")
    keep = d.quality & (d.population.isin(["host", "CZ15"]) | d.low_motion)
    selected = d[keep].copy()
    selected.loc[
        selected.population.eq("host") & selected.low_motion, "population"
    ] = "candidate"
    assert len(selected) == 895 and selected.source_id.is_unique
    more = selected[selected.above_old_limit & selected.population.ne("candidate")]
    assert set(more.source_id) == set(additions().source_id)
    save(
        selected[
            ["population", "specObjID", "field", "hostfield", "R_kpc"] + shared
        ].sort_values(["population", "source_id"]),
        "scan_sample",
    )


if __name__ == "__main__":
    main()
