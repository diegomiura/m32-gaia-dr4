"""Check the input list, reproduce the fits independently, and test sky motion."""
from pm_fetch import HERE, ROOT, RAW, OUT, sample
from audit import verify_matches, read, vectors
import numpy as np
import pandas as pd


def audit():
    all_sources = read(ROOT / "extension/output/field_audit_26.csv")
    d = all_sources[all_sources.region.eq("host") & all_sources.astrometry_pass]
    assert len(d) == len(set(d.source_id)) == 95 and not d.gaia_pass.any()
    u, v = d.pmra / d.pmra_error, d.pmdec / d.pmdec_error
    rho = d.pmra_pmdec_corr
    sm = np.sqrt((u * u + v * v - 2 * u * v * rho) / (1 - rho * rho))
    np.testing.assert_allclose(sm, d.pm_sig, rtol=1.0e-5)
    assert (sm >= 5).all()
    result = read(OUT / "rejected_scans.csv")
    visits = read(OUT / "transits.csv")
    assert list(result.source_id) == list(d.source_id)
    verify_matches(HERE, result, visits)

    # Independently recompute all primary assignments using positions propagated
    # to each transit, with linear proper motion and no parallax correction.
    # fov1 and fov2 use the same BJD(TCB) - 2455197.5 convention as g_obs_time.
    frames = []
    for file in sorted(RAW.glob("scan*.csv")):
        s = pd.read_csv(file)
        fov = int(file.stem[-1])
        s.columns = ["time", "ra", "dec", "angle"]
        s["fov"] = fov
        frames.append(s)
    scans = (
        pd.concat(frames).drop_duplicates().sort_values("time").reset_index(drop=True)
    )
    t = scans.time.to_numpy()
    xyz = vectors(scans.ra, scans.dec)
    largest_shift = 0.0
    nchange = 0
    for r in d.itertuples():
        z = visits[(visits.reason == "used") & (visits.source_id == r.source_id)]
        # Read time at full precision from the input file for this check.
        phot = (
            read(RAW / f"epoch_{r.source_id}.csv")
            .set_index("transit_id")
            .loc[z.transit_id]
        )
        tt = phot.g_obs_time.to_numpy()
        dt = 2000.0 + (tt + 2455197.5 - 2451545.0) / 365.25 - r.ref_epoch
        shift = dt * np.hypot(r.pmra, r.pmdec) / 1000
        largest_shift = max(largest_shift, np.max(np.abs(shift)))
        aa = r.gaia_ra + dt * r.pmra / 3.6e6 / np.cos(np.radians(r.gaia_dec))
        bb = r.gaia_dec + dt * r.pmdec / 3.6e6
        p = vectors(aa, bb)
        lo, hi = np.searchsorted(t, [tt - 120 / 86400, tt + 120 / 86400])
        ix = [
            a + np.argmin(((xyz[a:b] - pos) ** 2).sum(axis=1))
            for a, b, pos in zip(lo, hi, p)
        ]
        tab = scans.iloc[ix]
        nchange += np.count_nonzero(
            (tab.fov.to_numpy() != z.fov.to_numpy())
            | (np.abs(tab.time.to_numpy() - z.pointing_bjd.to_numpy()) > 1.0e-8)
        )
    print(
        "Maximum proper-motion displacement in arcsec",
        largest_shift,
        "assignments changed",
        nchange,
    )
    assert nchange == 0

    # Two overlaps with the original controls must represent exactly the same
    # light curves. Their earlier fits used only visits concurrent with field 19.
    common = result[result.in_local_eight]
    assert len(common) == 2
    for r in common.itertuples():
        f = f"epoch_{r.source_id}.csv"
        one = read(RAW / f).sort_values("transit_id").reset_index(drop=True)
        two = (
            read(ROOT / "field19/raw" / f)
            .sort_values("transit_id")
            .reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(one, two)
    print("Two independently retrieved sets of comparison-star records agree.")
    target = read(ROOT / "ce_scans/output/target.csv").iloc[0]
    counts = read(OUT / "comparison.csv")
    ce = read(ROOT / "ce_scans/output/published_scans.csv")
    assert len(counts) == 12 and len(ce) == 61
    for row in counts.itertuples():
        table = result if row.sample == "PM rejections" else ce
        if row.magnitude != "all":
            table = table[(table.median_g - target.median_g).abs() <= 0.5]
        suffix = {
            "all G": "",
            "at least 8 CCDs": "_8ccd",
            "one per pointing": "_unique",
        }[row.method]
        assert len(table) == row.n_fit == row.n_objects
        assert table["n" + suffix].sum() == row.n_transits
        cols = [k + suffix for k in ["amplitude", "R2", "cv"]]
        flags = table[cols].ge(target[cols].astype(float), axis="columns")
        assert list(flags.sum()) == [row.amplitude_ge, row.R2_ge, row.cv_ge]
        assert flags.iloc[:, :2].all(axis=1).sum() == row.both_ge
        assert flags.all(axis=1).sum() == row.all_three_ge
        assert table[cols[2]].gt(0).sum() == row.cv_positive
    print(
        "Verified the full and magnitude-restricted comparisons for all three reductions."
    )


if __name__ == "__main__":
    audit()
