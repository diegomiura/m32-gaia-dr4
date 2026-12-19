"""Run from the project root using .venv/bin/python pilot/run.py."""
import numpy as np
import pandas as pd
from archive import OUT, coords, known, sdss_controls
from analyze import analyze, save
from plots import motion, distance
from review import followup


def catalogs(o, a):
    # Only objects passing all pilot cuts are eligible for ranking.
    for region, filename in [("host", "candidates"), ("sky", "comparison")]:
        tab = o[(o.region == region) & o.selected].copy()
        tab["excess_pct"] = tab.fit_pct - tab.star_p95
        tab = tab.sort_values(
            ["blend_flag", "excess_pct", "R_kpc", "objID"], ascending=[True, False, True, True]
        )
        tab["rank"] = np.arange(1, len(tab) + 1)
        tab["reason"] = np.where(
            tab.blend_flag,
            "Possible blend. Inspect before follow-up.",
            "Quiet astrometry and excess fit residual. Membership unknown.",
        )
        cols = [
            "rank",
            "reason",
            "objID",
            "source_id",
            "ra",
            "dec",
            "hostfield",
            "host_objID",
            "host_ra",
            "host_dec",
            "host_z",
            "R_kpc",
            "g0",
            "r0",
            "i0",
            "gr",
            "ri",
            "Mr_if_host",
            "phot_g_mean_mag",
            "gaia_sep_as",
            "plx_sig",
            "pm_sig",
            "fit_pct",
            "star_p95",
            "excess_pct",
            "blend_flag",
            "specObjID",
            "class",
            "spec_z",
        ]
        save(tab[cols], filename)
    summary = (
        o.groupby(["hostfield", "region"])
        .agg(
            primary=("objID", "size"),
            optical=("baseline", "sum"),
            usable=("astrometry_pass", "sum"),
            quiet=("gaia_pass", "sum"),
            selected=("selected", "sum"),
        )
        .reset_index()
    )
    save(
        a.merge(
            summary, left_on=["field", "region"], right_on=["hostfield", "region"], validate="1:1"
        ).drop(columns="hostfield"),
        "by_field",
    )


def checks(o, h, k, a, counts, sensitivity):
    # Numerical checks independent of the tally code.
    assert len(h) == 12 and len(o.objID.unique()) == len(o) and len(k) == 208
    assert len(a) == 2 * len(h) and a.frame_fraction.between(0.90, 1).all()
    assert np.allclose(a.groupby("field").area_deg2.std(), 0)
    assert not o.loc[o.selected, "source_id"].duplicated().any()
    assert not o.loc[o.selected, "known"].any()
    assert not o.loc[o.selected, "spec_conflict"].any()
    assert not set(o.loc[o.selected, "objID"]) & set(sensitivity.objID)
    for col in ["host", "sky"]:
        assert counts[col].is_monotonic_decreasing
        assert counts[col].iloc[-1] == len(
            pd.read_csv(OUT / ("candidates.csv" if col == "host" else "comparison.csv"))
        )
    for t in [o[o.astrometry_pass], k[k.gaia_usable]]:
        x = t[["pmra", "pmdec"]].to_numpy(dtype=float)
        e = t[["pmra_error", "pmdec_error"]].to_numpy(dtype=float)
        cov = np.zeros((len(e), 2, 2))
        cov[:, 0, 0] = e[:, 0] ** 2
        cov[:, 1, 1] = e[:, 1] ** 2
        cov[:, 0, 1] = cov[:, 1, 0] = t.pmra_pmdec_corr * e[:, 0] * e[:, 1]
        np.testing.assert_allclose(
            np.einsum("ni,nij,nj->n", x, np.linalg.inv(cov), x), t.pm_sig**2, rtol=1e-5
        )
    b = o.loc[o.baseline]
    assert (b.loc[b.matched, 'gaia_sep_as'] <= 1).all()
    assert (b.type == 6).all()
    # Never allow large identifiers to round-trip via floats.
    for path, tab in [("field_audit", o), ("recovery", k)]:
        back = pd.read_csv(OUT / (path + ".csv"), dtype=str)
        for name in ["objID", "source_id", "published_id", "host_objID"]:
            if name in tab:
                assert list(tab[name].fillna("")) == list(back[name].fillna(""))
    s = sdss_controls()
    refs = known()
    s["sep_as"] = coords(s).separation(coords(refs.loc[s.row_id])).arcsec
    save(s[s.type == 6].sort_values("row_id"), "offset_matches")
    assert (k.loc[k.stellar,'type']==6).all()
    assert (k.loc[k.joint,'stellar'] & k.loc[k.joint,'retained']).all()
    assert (o.loc[o.gaia_pass,'pm_sig']<5).all()
    assert (o.loc[o.gaia_pass,'plx_sig'].abs()<5).all()


def run():
    grid, k, perf, h, a, o, counts = analyze()
    audit = followup(pd.read_csv(OUT / "field_audit.csv", dtype={"source_id": str, "objID": str}))
    catalogs(o, a)
    checks(o, h, k, a, counts, audit)
    distance(grid, h)
    motion(o, k)
    print(a.groupby("region").usable_deg2.sum().to_string())
    print("Checks passed. Output:", OUT)


if __name__ == "__main__":
    run()
