"""Cross-match audit, coverage and recovery. Angles in arcsec unless specified."""
import numpy as np
import pandas as pd
from astropy import units as u
from analyze import covered
from collect import A, coords, extra_frames, gaia_near, references, ref_phot, save
from analyze import diagnostics
from astropy.time import Time
from astropy.coordinates import search_around_sky
from scipy.stats import binomtest


def association(d, raw, radius=1.0, epoch=False):
    # Only pairs in cones around the input positions are considered. No distant
    # match is silently substituted. Use the same motion convention as pilot.
    d = d.reset_index(drop=True).copy()
    g = diagnostics(raw.reset_index(drop=True))
    x, y = coords(d), coords(g)
    i, j, dist, _ = search_around_sky(x, y, 16 * u.arcsec)
    s = g.iloc[j]
    if epoch:
        dt = Time(d.mjd.to_numpy()[i], format="mjd").jyear - s.ref_epoch.to_numpy()
        ynew = y[j].spherical_offsets_by(
            s.pmra.fillna(0).to_numpy() * dt * u.mas, s.pmdec.fillna(0).to_numpy() * dt * u.mas
        )
        dist = x[i].separation(ynew)
    nodes = pd.DataFrame(dict(i=i, j=j, sep=dist.arcsec))
    for rad, col in [(2, "gaia_n2"), (10, "gaia_n10"), (radius, "gaia_nr")]:
        d[col] = nodes[nodes.sep <= rad].groupby("i").size().reindex(d.index, fill_value=0)
    n = nodes.sort_values(["sep", "j"]).drop_duplicates("i").set_index("i")
    d["gaia_sep"] = n.sep
    match = n[n.sep <= radius]
    vals = g.loc[match.j].rename(columns={"ra": "gaia_ra", "dec": "gaia_dec"}).copy()
    vals.index = match.index
    t = d.join(vals)
    t["matched"] = t.gaia_nr > 0
    representative = t["first"] if "first" in t else pd.Series(True, index=t.index)
    t["reused"] = t.source_id.isin(
        t.loc[representative, "source_id"].dropna().value_counts().loc[lambda z: z > 1].index
    )
    t["unique"] = t.matched & t.gaia_n2.eq(1) & ~t.reused
    t["bright"] = t.unique & t.valid_g.eq(True)
    t["usable"] = t.bright & t.reliable.eq(True)
    t["kept"] = t.usable & t.quiet.eq(True)
    t["reject"] = t.usable & t.foreground.eq(True)
    t["unknown"] = ~(t.kept | t.reject)
    t["crowded"] = t.gaia_n10.gt(1)
    t["loss"] = np.select(
        [~t.matched, ~t.unique, ~t.bright, ~t.usable, t.reject, ~t.kept],
        ["missing", "ambiguous", "G", "astrometry", "foreground", "negative anomaly"],
        default="kept",
    )
    assert t.kept.sum() + t.reject.sum() + t.unknown.sum() == len(t)
    assert not t.loc[t.unique & representative, "source_id"].duplicated().any()
    return t


def optical(r, p, frames, radius):
    x = r.copy()
    found = p[p.sep <= radius]
    x["sdss_nr"] = found.groupby("idx").size().reindex(r.index, fill_value=0)
    best = (
        found.drop_duplicates("idx")
        .set_index("idx")
        .rename(columns={"ra": "sdss_ra", "dec": "sdss_dec", "sep": "sdss_sep"})
    )
    x = x.join(best.drop(columns=["muStart", "muEnd", "nuStart", "nuEnd", "node", "incl"]))
    x["primary"] = x.sdss_nr > 0
    x["point"] = x.primary & x.type.eq(6)
    x["point_clean"] = x.point & x.clean.eq(1)
    x["covered"] = x.primary.copy()
    for idx in x.index[~x.primary]:
        info = pd.concat([p[p.idx == idx], frames[frames.idx == idx]])
        x.loc[idx, "covered"] = bool(covered(r.loc[[idx]], info)[0])
    x["coverage"] = np.select([x.primary, x.covered], ["detection", "frame"], default="unknown")
    x["repeat_spectrum"] = x.specObjID.isin(
        x.loc[x["first"], "specObjID"].dropna().value_counts().loc[lambda a: a > 1].index
    )
    return x


def groups(t):
    win = t.z.between(0.03, 0.05)
    c = t.study.eq("C09")
    return {
        "CZ15_window": t.study.eq("CZ15") & win,
        "CZ15_all": t.study.eq("CZ15"),
        "Coma": t.study.eq("Coma"),
        "C09_all": c,
        "C09_window": c & win,
        "C09_BTA": c & t.redshift_source.eq("BTA"),
        "FM18": t.study.eq("FM18"),
        "AIMSS_subset": t.study.eq("AIMSS"),
        "previous_distinct": t["first"] & t.study.ne("Rey21"),
        "Rey21": t.study.eq("Rey21"),
    }


def tally(t, radius):
    t["joint"] = t.point_clean & t.kept
    t["point_joint"] = t.point & t.kept
    cumulative = [
        "covered",
        "primary",
        "point",
        "point_clean",
        "matched",
        "unique",
        "bright",
        "usable",
        "kept",
        "point_joint",
        "joint",
    ]
    indiv = {
        "clean_any": t.clean.eq(1),
        "good_G_any": t.valid_g.eq(True),
        "reliable_any": t.reliable.eq(True),
        "motion_ok_any": t.quiet.eq(True),
        "multiple_SDSS": t.sdss_nr.gt(1),
        "near_Gaia_companion": t.gaia_n2.gt(1),
        "shared_Gaia": t.reused,
        "spec_link": t.specObjID.notna(),
    }
    summaries = []
    details = []
    for grp, m in groups(t).items():
        summary = dict(sample=grp, radius=radius, parent=int(m.sum()))
        for key in cumulative:
            n = int(t.loc[m, key].sum())
            summary[key] = n
            low, high = binomtest(n, int(m.sum())).proportion_ci()
            details.append([grp, radius, key, n, int(m.sum()), n / m.sum(), low, high])
        for key, test in indiv.items():
            summary[key] = int(test[m].sum())
        for stage in [
            "missing",
            "ambiguous",
            "G",
            "astrometry",
            "foreground",
            "negative anomaly",
            "kept",
        ]:
            summary["gaia_" + stage] = int((m & t.loss.eq(stage)).sum())
        summaries.append(summary)
    return pd.DataFrame(summaries), pd.DataFrame(
        details,
        columns=[
            "sample",
            "radius",
            "criterion",
            "passed",
            "parent",
            "fraction",
            "exact_low95",
            "exact_high95",
        ],
    )


def shifted(t, p, g):
    # A 10 arcsec displacement plus either matching radius fits within each cone.
    positions = coords(t)[:, None].directional_offset_by(
        np.arange(0, 360, 45)[None, :] * u.deg, 10 * u.arcsec
    )
    y = positions.reshape(-1)
    frame = pd.DataFrame(
        dict(
            idx=np.repeat(t.idx.to_numpy(), 8),
            angle=np.tile(np.arange(0, 360, 45), len(t)),
            ra=y.ra.deg,
            dec=y.dec.deg,
        )
    )
    for key, cat in [("Gaia", g), ("SDSS", p.drop_duplicates("objID"))]:
        _, sep, _ = y.match_to_catalog_sky(coords(cat))
        frame[key] = np.where(sep.arcsec <= 1, sep.arcsec, np.nan)
    save(frame, "offset_trials")
    sums = []
    for group, m in groups(t).items():
        for key in ["Gaia", "SDSS"]:
            hit = frame[frame.idx.isin(t.loc[m if key == "Gaia" else m & t.covered, "idx"])]
            for radius in [1.0, 0.5]:
                z = hit[key].le(radius)
                sums.append(
                    [group, key, radius, len(hit), int(z.sum()), z.mean(), hit.loc[z, "idx"].nunique()]
                )
    save(
        pd.DataFrame(
            sums,
            columns=["sample", "survey", "radius", "positions", "matches", "rate", "references_hit"],
        ),
        "offset_summary",
    )


def run():
    r = references()
    p = ref_phot(r)
    frames = extra_frames(r)
    g = gaia_near("ref", r)
    save(p, "optical_neighbors")
    save(g, "gaia_neighbors")
    tables = []
    intervals = []
    for radius in [1.0, 0.5]:
        t = association(optical(r, p, frames, radius), g, radius)
        a, b = tally(t, radius)
        tables.append(a)
        intervals.append(b)
        save(t, "references" if radius == 1 else "references_half")
        if radius == 1:
            baseline = t
            old = pd.read_csv(A.OUT / "recovery.csv", dtype={"source_id": str, "objID": str})
            for new, prev in [
                ("primary", "sdss_match"),
                ("point", "stellar"),
                ("matched", "matched"),
                ("usable", "gaia_usable"),
                ("kept", "retained"),
            ]:
                assert (t[new].iloc[:208].to_numpy() == old[prev].to_numpy()).all(), new
            assert (old.source_id.fillna("") == t.source_id.iloc[:208].fillna("")).all()
            shifted(t, p, g)
    save(pd.concat(tables), "recovery_counts")
    save(pd.concat(intervals), "recovery_intervals")
    print(tables[0].iloc[:, :14].to_string(index=False))
    return baseline


if __name__ == "__main__":
    run()
