"""Audit SDSS labels, Gaia eligibility, the comparison samples and the fits."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from spec_fetch import ROOT, HERE, OUT, RAW, sample
from additional import additional
from audit import verify_matches, read


def load(path):
    return pd.read_csv(
        path,
        comment="#",
        dtype={k: str for k in ["source_id", "specObjID", "objID", "transit_id"]},
        low_memory=False,
    )


def check_selection():
    project = ROOT / "validation/output"
    original = load(project / "star_quasar.csv")
    more = load(project / "validation_full.csv")
    assert len(original) == 1228 and original.specObjID.is_unique
    assert len(more) == 3430 and more.specObjID.is_unique
    old = set(load(ROOT / "ce_scans/output/published_scans.csv").source_id)
    old.update(load(ROOT / "pm_scans/output/rejected_scans.csv").source_id)
    old.update(pd.read_csv(ROOT / "field19/output/scan_comparison.csv", dtype=str).sid)
    for frame, source, dirname in [
        (original, sample(), "main"),
        (more, additional(), "appendix"),
    ]:
        # Reconstruct the quality cuts and invert each 2x2 covariance matrix.
        valid = frame.astrometry_origin.eq(
            "all_source_astrometry"
        ) & frame.astrometric_params.isin([31, 95])
        valid &= frame.unreliable_astrometry.eq(False) & (
            frame[["parallax_error", "pmra_error", "pmdec_error"]] > 0
        ).all(axis=1)
        valid &= (
            frame.pmra_pmdec_corr.abs().lt(1)
            & frame.phot_g_mean_mag.between(0, 20.5)
            & frame.unreliable_g_photometry.eq(False)
        )
        valid &= (
            frame.gaia_sep.le(1)
            & frame.gaia_n2.eq(1)
            & ~frame.source_id.duplicated(keep=False)
        )
        assert (valid == frame.usable).all()
        d = frame.loc[valid].copy()
        mat = np.zeros((len(d), 2, 2))
        mat[:, 0, 0] = d.pmra_error**2
        mat[:, 1, 1] = d.pmdec_error**2
        mat[:, 0, 1] = mat[:, 1, 0] = d.pmra_pmdec_corr * d.pmra_error * d.pmdec_error
        v = d[["pmra", "pmdec"]].to_numpy()
        sm = np.sqrt(np.einsum("ni,nij,nj->n", v, np.linalg.inv(mat), v))
        sp = (d.parallax - d.tentative_parallax_bias) / d.parallax_error
        np.testing.assert_allclose(sm, d.pm_sig, atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(sp, d.plx_sig, atol=1e-6, rtol=1e-6)
        keep = (sm < 5) & (abs(sp) < 5)
        assert (d.kept == keep).all()
        selected = d[keep & d["class"].isin(["STAR", "QSO"])]
        assert set(selected.source_id) == {r["source_id"] for r in source}
        assert not (set(selected.source_id) & old)
        for field, sub in selected.groupby("field"):
            f = ROOT / (
                "pilot/raw/reference/window/" + field + "_spec.csv"
                if dirname == "main"
                else "validation/raw/" + field + ".csv"
            )
            raw = load(f)
            t = sub.merge(
                raw, on="specObjID", suffixes=("", "_raw"), validate="one_to_one"
            )
            assert (
                len(t) == len(sub)
                and t.zWarning_raw.eq(0).all()
                and (t["class"] == t.class_raw).all()
            )
            np.testing.assert_allclose(
                t.specz, t.z if dirname == "main" else t.specz_raw, atol=1e-8
            )
        print(
            dirname,
            selected.groupby("class").size().to_dict(),
            "source IDs, spectral classes, redshifts, matches, astrometric statistics and eligibility verified.",
        )


def audit_outputs():
    fits = load(OUT / "spectroscopic_scans.csv")
    transits = load(OUT / "transits.csv")
    stats = load(OUT / "comparison.csv")
    ref = load(ROOT / "ce_scans/output/target.csv").iloc[0]
    assert len(fits) == fits.source_id.nunique() == fits.specObjID.nunique() == 609
    assert set(fits.source_id) == set(transits.source_id)
    for label, rows, folder in [
        ("Table 4", sample(), RAW),
        ("Appendix C", additional(), RAW / "appendix"),
    ]:
        f = fits[fits["sample"] == label]
        t = transits[transits["sample"] == label]
        assert list(f.source_id) == [r["source_id"] for r in rows]
        assert list(f.specObjID) == [r["specObjID"] for r in rows]
        assert list(f["class"]) == [r["class"] for r in rows]
        verify_matches(HERE, f, t, raw_dir=folder)
    for row in stats.itertuples():
        d = fits[fits["class"] == row.spectral_class]
        group = row.cohort.removesuffix(" optical")
        if group != "Combined":
            d = d[d["sample"] == group]
        if row.cohort.endswith(" optical"):
            d = d[d.point_photometry_color]
        if row.magnitude != "all":
            d = d[(d.median_g - ref.median_g).abs() <= 0.5]
        suffix = {
            "all G": "",
            "at least 8 CCDs": "_8ccd",
            "one per pointing": "_unique",
        }[row.method]
        assert len(d) == row.n_fit == row.n_objects
        assert d["n" + suffix].sum() == row.n_transits
        cols = [k + suffix for k in ["amplitude", "R2", "cv"]]
        flags = d[cols].ge(ref[cols].astype(float), axis="columns")
        assert list(flags.sum()) == [row.amplitude_ge, row.R2_ge, row.cv_ge]
        assert flags.iloc[:, :2].all(axis=1).sum() == row.both_ge
        assert flags.all(axis=1).sum() == row.all_three_ge
        assert d[cols[2]].gt(0).sum() == row.cv_positive
    # Reconstruct the point-source and color check from the underlying optical data.
    d = load(OUT / "imaging.csv")
    good = (d.type == 6) & (d["mode"] == 1) & (d.clean == 1) & (d.psfMag_r < 21)
    for band in "gri":
        mag = d["psfMag_" + band] - d["extinction_" + band]
        good &= (
            mag.between(0, 30)
            & (d["psfMagErr_" + band] > 0)
            & (d["psfMagErr_" + band] < 0.15)
        )
    good &= (d.g0 - d.r0).between(0.45, 1.1) & (d.r0 - d.i0).between(0.1, 0.6)
    assert set(d[good].source_id) == set(fits[fits.point_photometry_color].source_id)
    print("Verified all", len(stats), "comparisons and all secondary imaging checks.")


if __name__ == "__main__":
    check_selection()
    if "--selection-only" not in sys.argv:
        audit_outputs()
