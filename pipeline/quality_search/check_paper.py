"""Check the revised three LaTeX tables against astrometry, photometry and transit fits."""
from retrieve import ROOT, read, archive
from astropy.time import Time
import astropy.units as u
import json
import numpy as np
import pandas as pd
import re, math
from astropy.coordinates import SkyCoord


def load(key):
    return read("quality_search/output/" + key)


def numbers(text, values):
    for token, v in zip(re.findall(r"-?\d+\.\d+", text), values, strict=True):
        assert round(v, len(token.split(".")[1])) == float(token), (token, v)


def check_matches(opt):
    """Check positions against both original Gaia responses before any magnitude selection."""
    for folder, mask in [
        ("pilot", opt.hostfield <= 12),
        ("extension", opt.hostfield > 12),
    ]:
        raw = ROOT / folder / "raw"
        table = (raw / "fields.vot").read_bytes()
        assert (
            archive.digest(table)
            == json.loads((raw / "fields.json").read_text())["sha256"]
        )
        gaia = archive.vot(table)
        positions = SkyCoord(gaia.ra, gaia.dec, unit="deg")
        # This check uses spherical offsets and the full response instead of
        # the linear RA/Dec shifts and individual fields of the original match.
        assert opt.loc[mask, "mjd"].notna().all()
        for mjd, group in opt[mask].groupby("mjd"):
            dt = Time(mjd, format="mjd").jyear - gaia.ref_epoch.to_numpy()
            projected = positions.spherical_offsets_by(
                gaia.pmra.fillna(0).to_numpy() * dt * u.mas,
                gaia.pmdec.fillna(0).to_numpy() * dt * u.mas,
            )
            sep = (
                SkyCoord(group.ra, group.dec, unit="deg")[:, None]
                .separation(projected)
                .arcsec
            )
            np.testing.assert_array_equal(
                (sep <= 1).sum(axis=1), group.matched.astype(int)
            )
            np.testing.assert_array_equal((sep <= 2).sum(axis=1), group.gaia_n2)
            for distances, record in zip(sep, group.itertuples(), strict=True):
                if record.matched:
                    nearest = gaia.iloc[distances.argmin()]
                    assert nearest.source_id == record.source_id
                    assert nearest.unreliable_astrometry == record.unreliable_astrometry
                    assert abs(distances.min() - record.gaia_sep_as) < 0.002
                else:
                    assert pd.isna(record.source_id)
    print(
        "All optical positions, Gaia identifiers and match counts checked at the imaging epoch."
    )


def check_selection(flow, src, opt):
    counts = load("selection")
    # Recalculate the cuts from the individual measurements, without old pass flags.
    correct = {b: src["psfMag_" + b] - src["extinction_" + b] for b in "gri"}
    phot = src.footprint & src.outside_mask & src.clean.eq(1)
    for b in "gri":
        phot &= src["psfMagErr_" + b].gt(0) & src["psfMagErr_" + b].lt(0.15)
        phot &= correct[b].between(0, 30)
    optical = (
        phot
        & (correct["g"] - correct["r"]).between(0.45, 1.1)
        & (correct["r"] - correct["i"]).between(0.1, 0.6)
        & (correct["r"] - src.DM).between(-20, -15)
    )
    assert opt.objID.is_unique and set(src.loc[optical, "objID"]) == set(opt.objID)
    assert src.psfMag_r.between(0, 22.5).all() and src.type.eq(6).all()
    assert src.R_kpc.le(150).all() and src.hostfield.nunique() == 26
    unique = optical & src["unique"]
    usable = (
        unique
        & src.reliable.eq(True)
        & src.unreliable_g_photometry.eq(False)
        & np.isfinite(src.phot_g_mean_mag)
    )
    quiet = usable & src.pm_sig.lt(5) & src.plx_sig.abs().lt(5)
    eligible = quiet & ~src.spec_conflict & ~src.known
    stages = [
        src.type.eq(6),
        src.footprint & src.outside_mask,
        phot,
        optical,
        unique,
        usable,
        quiet,
        eligible,
    ]
    numeric = [[int(cell.replace(",", "")) for cell in row[1:]] for row in flow]
    assert counts.remaining.tolist() == [1246, 1207, 754, 133, 120, 113, 2, 2]
    assert counts.inside_25.tolist() == [80, 80, 21, 6, 5, 5, 1, 1]
    for mask, printed, row in zip(stages, numeric, counts.itertuples(), strict=True):
        assert (
            [
                mask.sum(),
                (mask & src.psfMag_r.lt(21)).sum(),
                (mask & src.psfMag_r.ge(21)).sum(),
            ]
            == printed
            == [row.remaining, row.observed_r_lt_21, row.observed_r_21_to_22p5]
        )
        assert (mask & src.R_kpc.lt(25)).sum() == row.inside_25
    np.testing.assert_allclose(
        opt.psfMag_r, src.set_index("objID").loc[opt.objID, "psfMag_r"]
    )
    check_matches(opt.merge(src[["objID", "mjd"]], on="objID", validate="one_to_one"))
    assert opt.quality.sum() == 113 and opt.matched.sum() == 120
    assert opt.outcome.eq("unclassified").equals(~opt.quality)
    assert opt.loc[opt.matched & ~opt.quality, "unreliable_astrometry"].eq(True).all()
    faint = load("faint_optical")
    assert set(faint.objID) == set(opt.loc[opt.psfMag_r.ge(21), "objID"])
    assert len(faint) == 14 and faint.matched.sum() == 1 and not faint.quality.any()
    assert faint.unclassified_reason.value_counts().to_dict() == {
        "no Gaia match within 1 arcsec": 13,
        "Gaia astrometry flagged unreliable": 1,
    }
    match = faint[faint.matched].iloc[0]
    assert match.hostfield == 7 and match.unreliable_astrometry
    assert (
        round(match.psfMag_r, 5) == 21.00055
        and round(match.phot_g_mean_mag, 3) == 20.919
    )
    assert (
        not opt.loc[opt.R_kpc.idxmin(), "matched"] and round(opt.R_kpc.min(), 1) == 10.8
    )
    assert [round(n, 2) for n in opt.psfWidth_r.agg(["min", "median", "max"])] == [
        1.08,
        1.35,
        1.68,
    ]
    assert opt.phot_g_mean_mag.le(20.5).sum() == 100
    assert opt.phot_g_mean_mag.gt(20.5).sum() == 20
    assert opt.phot_g_mean_mag.between(20.5, 21, inclusive="right").sum() == 19
    assert opt.loc[opt.phot_g_mean_mag.gt(20.5), "quality"].sum() == 13
    return eligible


def main():
    tex = (ROOT / "tables.tex").read_text()
    tables = re.findall(r"\\startdata\s*(.*?)\s*\\enddata", tex, re.S)
    flow, objects, stats = [
        [
            [cell.strip() for cell in row.split(" & ")]
            for row in re.split(r"\\\\\s*\n", t)
        ]
        for t in tables
    ]
    src = read("search150/output/sources")
    opt = load("optical")
    eligible = check_selection(flow, src, opt)
    mot = opt[opt.quality & opt.pm_sig.ge(5)]
    assert (
        len(mot) == 111
        and round(mot.pm_sig.min(), 2) == 11.24
        and (mot.plx_sig >= 5).sum() == 35
    )
    assert len(mot[mot.R_kpc < 25]) == 4 and opt.R_kpc.lt(25).sum() == 6
    h = read("extension/output/hosts_26").set_index("field")
    t = src[eligible].sort_values("hostfield", ascending=False)
    assert (
        list(t.hostfield) == [19, 3] and not t.spec_conflict.any() and not t.known.any()
    )
    assert set(t.source_id) == set(load("candidates").source_id)
    flux = read("paper_review/output/flux").set_index("source_id")
    for i, r in enumerate(t.itertuples(), 1):
        host = h.loc[r.hostfield]
        sep = (
            SkyCoord(r.ra, r.dec, unit="deg")
            .separation(SkyCoord(host.ra, host.dec, unit="deg"))
            .arcsec
        )
        assert abs(sep * host.scale - r.R_kpc) < 0.0001
        g = flux.loc[r.source_id]
        assert (
            host.objID == objects[0][i]
            and r.objID == objects[2][i]
            and r.source_id == objects[3][i]
        )
        numbers(objects[1][i], [host.z])
        v = [
            [r.ra, r.dec],
            [r.gaia_sep_as],
            [sep * host.scale],
            [r.r0 - host.DM],
            [r.r0, r.psfMagErr_r],
            [r.gr, math.hypot(r.psfMagErr_g, r.psfMagErr_r)],
            [r.ri, math.hypot(r.psfMagErr_i, r.psfMagErr_r)],
            [
                r.phot_g_mean_mag,
                2.5 / math.log(10) * g.phot_g_mean_flux_error / g.phot_g_mean_flux,
            ],
            [r.pmra, r.pmra_error],
            [r.pmdec, r.pmdec_error],
            [r.parallax - r.tentative_parallax_bias, r.parallax_error],
            [r.pm_sig, r.plx_sig],
        ]
        for row, vals in zip(objects[4:], v, strict=True):
            numbers(row[i], vals)
    print("Table 1 and both columns of Table 2 match the source catalogs.")
    f = load("all_fits")
    assert f.source_id.is_unique and len(f) == 895
    ce = load("published")
    assert ce.loc[ce.quality, "low_motion"].sum() == 62 and ce.type.eq(3).all()
    spec = load("spectra")
    im = load("imaging")
    assert len(im) == 720 and set(im.source_id) == set(
        spec.loc[spec.low_motion, "source_id"]
    )
    assert im.loc[im.point_photometry_color, "class"].value_counts().to_dict() == {
        "STAR": 1,
        "QSO": 40,
    }
    assert im.loc[im.point_photometry_color & im.psfMag_r.ge(21), "class"].tolist() == [
        "QSO"
    ]
    for k, g, n, e in [("STAR", 1149, 852, 14), ("QSO", 1271, 709, 706)]:
        b = spec[spec["class"].eq(k)]
        assert (len(b), b.quality.sum(), b.low_motion.sum()) == (g, n, e)
        assert set(b.loc[b.low_motion, "source_id"]) == set(
            f.loc[f.population.eq(k), "source_id"]
        )
    assert set(f.loc[f.population.eq("CZ15"), "source_id"]) == set(
        ce.loc[ce.quality, "source_id"]
    )
    assert set(f.loc[f.population.eq("host"), "source_id"]) == set(mot.source_id)
    assert set(f.loc[f.population.eq("candidate"), "source_id"]) == set(t.source_id)
    assert set(load("new_fits").source_id) == set(
        f.loc[f.above_old_limit & f.population.ne("candidate"), "source_id"]
    )
    comp = load("comparison")
    ctr = 0
    for ref in f[f.population.eq("candidate")].itertuples():
        for sample, row in zip(["CZ15", "host", "STAR", "QSO"], stats, strict=True):
            data = f[f.population.eq(sample)]
            for label in ["all", "within 0.5 mag"]:
                d = (
                    data
                    if label == "all"
                    else data[(data.median_g - ref.median_g).abs() <= 0.5]
                )
                for suffix, method in [
                    ("", "all G"),
                    ("_8ccd", "at least 8 CCDs"),
                    ("_unique", "one per pointing"),
                ]:
                    r = comp[
                        comp.benchmark.eq("field" + str(int(ref.hostfield)))
                        & comp["sample"].eq(sample)
                        & comp.magnitude.eq(label)
                        & comp.method.eq(method)
                    ]
                    assert len(r) == 1
                    r = r.iloc[0]
                    a = d["amplitude" + suffix].ge(getattr(ref, "amplitude" + suffix))
                    b = d["R2" + suffix].ge(getattr(ref, "R2" + suffix))
                    values = [
                        len(d),
                        a.sum(),
                        b.sum(),
                        (a & b).sum(),
                        d["cv" + suffix].gt(0).sum(),
                    ]
                    assert values == [
                        r.n_fit,
                        r.amplitude_ge,
                        r.R2_ge,
                        r.both_ge,
                        r.cv_positive,
                    ]
                    if label == "all" and not suffix:
                        print(sample, int(ref.hostfield), values)
                        joint = int(row[2] if ref.hostfield == 19 else row[3])
                        # Table 3 prints the population size and two joint counts.
                        # cv_positive is still checked against comparison.csv above.
                        assert len(row) == 4
                        assert [values[0], values[3]] == [int(row[1]), joint]
                    ctr += 1
    assert ctr == len(comp) == 48
    visits = load("new_transits")
    assert len(visits) == 6563 and len(visits[visits.reason.eq("used")]) == 6559
    assert set(visits.source_id) == set(load("new_fits").source_id)
    print(
        "Both candidate comparisons, all 48 checks, 124 additions and Table 3 verified."
    )


if __name__ == "__main__":
    main()
