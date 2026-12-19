"""Offline end-to-end analysis, including independent consistency checks."""
import os, json

os.environ["PILOT_ONLINE"] = "0"
import numpy as np
import pandas as pd
from collect import A, BASE, OUT, RAW, coords, save
from inputs import parents
import contrasts, recovery, transfer


def audit(main, t, ce, gal, sq):
    for a in [t, gal, sq, main]:
        # Verify the pilot formula independently by direct covariance inversion.
        e = a.loc[a.usable]
        pm = e[["pmra", "pmdec"]].to_numpy(float)
        cov = np.zeros((len(pm), 2, 2))
        cov[:, 0, 0] = e.pmra_error**2
        cov[:, 1, 1] = e.pmdec_error**2
        cov[:, 0, 1] = cov[:, 1, 0] = e.pmra_pmdec_corr * e.pmra_error * e.pmdec_error
        assert np.linalg.eigvalsh(cov).min() > 0
        np.testing.assert_allclose(
            np.einsum("ni,nij,nj->n", pm, np.linalg.inv(cov), pm), e.pm_sig**2, rtol=2.0e-5
        )
        assert a.loc[a.matched, "gaia_sep"].le(1).all()
        assert a.loc[a.kept, "plx_sig"].abs().lt(5).all() and a.loc[a.kept, "pm_sig"].lt(5).all()
        assert not (a.unknown & a.reject).any()
    past = t[t.study != "Rey21"]
    leakage = []
    for name, other in [
        ("pilot references", past),
        ("galaxy controls", gal),
        ("stellar and quasar spectra", sq),
        ("pilot fields", pd.read_csv(A.OUT / "field_audit.csv", dtype=str)),
        ("pilot hosts", pd.read_csv(A.OUT / "hosts.csv", dtype=str)),
    ]:
        checks = {}
        for col in ["objID", "specObjID", "source_id"]:
            if col not in other:
                continue
            ids = set(main[col].dropna()) & set(other[col].dropna())
            checks[col] = len(ids)
            assert not ids, (col, name, ids)
        sep = (
            coords(main)
            .match_to_catalog_sky(coords(other.astype({"ra": float, "dec": float})))[1]
            .arcsec.min()
        )
        leakage.append(dict(sample=name, min_dist_arcsec=sep, **checks))
        assert sep > 2
    save(pd.DataFrame(leakage), "overlap_checks")
    assert not t.repeat_spectrum.any()
    assert main.objID.is_unique and main.specObjID.is_unique
    assert main[main.target.ne("")].shape[0] == 4
    assert (
        main[main.target.ne("")].sort_values("target").objID.to_list()
        == t[t.study.eq("Rey21")].objID.to_list()
    )
    for sample, file in [
        (t, "references"),
        (gal, "galaxies"),
        (sq, "star_quasar"),
        (main, "validation_full"),
    ]:
        back = pd.read_csv(OUT / (file + ".csv"), dtype=str)
        for name in ("objID", "specObjID", "source_id"):
            assert sample[name].fillna("").to_list() == back[name].fillna("").to_list()
    # Rank by measurements only. Verify invariance to labels and row order.
    x = main[main.extended_allowed].copy()
    y = x.sample(frac=1, random_state=4).assign(target="changed", specz=-1, ra=0, dec=0)
    y["class"] = "unknown"
    pd.testing.assert_frame_equal(transfer.ranks(x).sort_index(), transfer.ranks(y).sort_index())
    x = pd.DataFrame(
        dict(
            objID=["9", "2", "3", "4"],
            optical=[0.2, 0.2, 0.3, 0.4],
            kept=[True, False, True, False],
            reject=[False, False, False, True],
            astrometric_gof_al=[3, 100, 5, 20],
            ruwe=[1.6, 5, 1.7, 6],
        )
    )
    ranked = transfer.ranks(x)
    assert ranked.optical.tolist() == [2, 1, 3, 4] and ranked.gof.iloc[:3].tolist() == [2, 3, 1]
    assert ranked.loc[3, ["gof", "veto", "ruwe"]].isna().all()
    # Equality at the ceiling, missing objects, and zero reuse are all checked on disk.
    selection = pd.read_csv(OUT / "validation_by_field.csv")
    assert len(selection) == 12 * 3 * 3 * 2 * 4
    assert (selection.selected <= selection.slots).all()
    assert (selection.slots == np.ceil(selection.eligible * selection.budget)).all()
    assert selection.groupby(["field", "sample", "budget", "radius"]).slots.nunique().eq(1).all()
    assert (selection.loc[selection.method != "optical", "gaia_foreground"] == 0).all()
    primary = pd.read_csv(OUT / "validation_primary.csv")
    assert primary.radius.eq(1).all() and primary.budget.eq(0.10).all()
    all_counts = pd.read_csv(OUT / "validation_counts.csv")
    pd.testing.assert_frame_equal(
        primary,
        all_counts[(all_counts.budget == 0.10) & (all_counts.radius == 1)].reset_index(drop=True),
    )
    stamp = (BASE / "frozen_utc.txt").read_text().strip().replace("Z", "+00:00")
    meta = []
    for f in sorted(RAW.glob("*.json")):
        m = json.loads(f.read_text())
        assert pd.Timestamp(m["utc"]) > pd.Timestamp(stamp)
        p = f.with_suffix(".vot" if m["request"]["url"] == A.GAIA else ".csv")
        assert A.digest(p.read_bytes()) == m["sha256"]
        meta.append(dict(file=p.name, utc=m["utc"], url=m["request"]["url"], sha256=m["sha256"]))
    save(pd.DataFrame(meta), "query_index")
    print("All checks passed for", len(meta), "new responses.")


def run():
    from visits import run as visits

    t = recovery.run()
    vobs = visits()
    assert set(vobs.loc[vobs["mode"] == 1, "objID"]) == set(t.loc[t.study.eq("Rey21"), "objID"])
    g, v = parents()
    ce, gal, sq = contrasts.run(t, g)
    train = pd.concat([t.loc[t.study != "Rey21", "source_id"], gal.source_id, sq.source_id]).dropna()
    main = transfer.run(v, train)
    from sensitivity import evaluate

    evaluate(main)
    audit(main, t, ce, gal, sq)
    from figures import draw

    draw()


if __name__ == "__main__":
    run()
