"""Check repeated visits, image flags and bright surroundings without changing the search."""
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.time import Time

from archive import sql, coords, known, GAIA, fetch, COS, OUT, reference, gaia, gaia_spectra, cones
from analyze import benchmark, diagnostics, match_gaia, save, field_measurements
from fields import hosts, Z1, Z2, R1, R2
from hst_check import exposures, stamps
from literature import literature, optical
from review import imaging


def visits(d, key):
    pts = ",".join(f"({r.Index},{r.ra:.9f}E0,{r.dec:.9f}E0)" for r in d.itertuples())
    return sql(
        key,
        f"""SELECT q.idx,p.objID,p.ra,p.dec,p.mode,p.type,p.clean,p.mjd,p.run,p.camcol,p.field,p.parentID,p.nChild,
p.psfMag_r,p.cModelMag_r,dbo.fPhotoFlagsN(p.flags) AS names,dbo.fPhotoFlagsN(p.flags_r) AS rflags,f.psfWidth_r
FROM (VALUES {pts}) AS q(idx,x,y) CROSS APPLY dbo.fGetNearbyObjAllEq(q.x,q.y,0.05) n
JOIN PhotoObjAll p ON p.objID=n.objID JOIN Field f ON p.fieldID=f.fieldID""",
    )


def nearby(d):
    pts = ",".join(f"({r.Index},{r.ra:.9f}E0,{r.dec:.9f}E0)" for r in d.itertuples())
    return sql(
        "control_env",
        f"""SELECT q.idx,p.objID,p.ra,p.dec,p.type,p.clean,p.petroMag_r,p.extinction_r,p.petroR90_r,p.modelMag_g,p.modelMag_r,p.extinction_g,p.psfMag_r,s.specObjID,s.z,s.zWarning,s.class
FROM (VALUES {pts}) AS q(idx,x,y) CROSS APPLY dbo.fGetNearbyObjEq(q.x,q.y,1.5) n
JOIN PhotoObj p ON p.objID=n.objID LEFT JOIN SpecObj s ON s.bestObjID=p.objID
WHERE p.mode=1 AND (p.petroMag_r<17 OR p.psfMag_r<14 OR n.distance<0.05)""",
    )


def all_visits():
    # Include the original parent sets to check repeat labels without preselecting on morphology.
    x = pd.concat([known()[["ra", "dec"]], literature()[["ra", "dec"]]], ignore_index=True)
    return pd.concat(
        [visits(x.iloc[j : j + 30], f"repeats{j}") for j in range(0, len(x), 30)], ignore_index=True
    )


def duplicate_map(d):
    # The 2 arcsec tolerance addresses rounded literature coordinates. The actual
    # cross-catalog association still requires 1 arcsec from the literature position.
    parent = known()
    links = []
    for i in d.index:
        other = pd.concat([parent, d.iloc[:i]], ignore_index=True)
        sep = coords(d.loc[[i]]).separation(coords(other)).arcsec
        j = sep.argmin()
        links.append((other.name.iloc[j] if sep[j] < 2 else "", sep[j]))
    return pd.DataFrame(links, columns=["duplicate_of", "nearest_reference_as"])


def expanded(stars):
    d = literature()
    s = optical(d)
    obj = s.drop_duplicates("idx").set_index("idx").rename(columns={"ra": "sdss_ra", "dec": "sdss_dec"})
    t = d.join(obj).join(duplicate_map(d))
    t["in_window"] = t.z.between(Z1, Z2)
    t["independent_position"] = t.duplicate_of.eq("")
    t["sdss_match"] = t.sep_as.le(1)
    t["stellar"] = t.sdss_match & t.type.eq(6)
    t["clean_star"] = t.stellar & t.clean.eq(1)
    g = gaia("published_gaia", cones(d, 5))
    # Count each sky position once when testing reuse. Keep repeated references in the audit.
    t = match_gaia(t, benchmark(diagnostics(g), stars))
    t["unique"] = (
        t.matched
        & t.gaia_n2.eq(1)
        & ~t.source_id.where(t.independent_position).duplicated(False)
        & t.independent_position
    )
    t["gaia_kept"] = t.unique & t.valid_g.eq(True) & t.quiet.eq(True)
    t["gr0"] = t.psfMag_g - t.extinction_g - t.psfMag_r + t.extinction_r
    t["ri0"] = t.psfMag_r - t.extinction_r - t.psfMag_i + t.extinction_i
    t["Mr_at_object_z"] = t.psfMag_r - t.extinction_r - COS.distmod(t.z.to_numpy()).value
    t["diameter_as"] = 0.412529612 * t.Re_pc / COS.angular_diameter_distance(t.z.to_numpy()).value
    t["smaller_than_psf"] = (t.diameter_as < t.psfWidth_r).where(t.sdss_match & t.psfWidth_r.gt(0))
    t["passes_color_mag"] = (
        t.sdss_match
        & t.psfMag_r.lt(21)
        & t.gr0.between(0.45, 1.1)
        & t.ri0.between(0.1, 0.6)
        & t.Mr_at_object_z.between(-20, -15)
    )
    for b in "gri":
        t["passes_color_mag"] &= t["psfMagErr_" + b].between(0, 0.15, inclusive="neither")
    hits = t[t.stellar].copy()
    sdss = SkyCoord(hits.sdss_ra.to_numpy(), hits.sdss_dec.to_numpy(), unit="deg")
    pos = SkyCoord(hits.gaia_ra.to_numpy(), hits.gaia_dec.to_numpy(), unit="deg")
    hits["sdss_gaia_sep_as"] = sdss.separation(pos).arcsec
    # Repeat the pilot match from the SDSS coordinate at its observation epoch.
    dt = Time(hits.mjd.to_numpy(), format="mjd").jyear - hits.ref_epoch.to_numpy()
    propagated = SkyCoord(
        pos.ra.deg + dt * hits.pmra.to_numpy() / (3.6e6 * np.cos(pos.dec.radian)),
        pos.dec.deg + dt * hits.pmdec.to_numpy() / 3.6e6,
        unit="deg",
    )
    hits["propagated_sep_as"] = sdss.separation(propagated).arcsec
    hits["plausible_association"] = hits.unique & hits.propagated_sep_as.le(1)
    hits["pass_residual"] = hits.high_fit_residual.eq(True) & hits.reliable.eq(True)
    save(t, "extra_controls")
    c = t[t.study.eq("C09")]
    groups = {
        "C09": c,
        "C09 in window": c[c.in_window],
        "C09 in window below SDSS PSF width": c[c.in_window & c.smaller_than_psf.eq(True)],
        "C09 BTA": c[c.redshift_source.eq("BTA")],
        "FM18": t[t.study.eq("FM18")],
        "AIMSS subset": t[t.study.eq("AIMSS")],
        "new positions": t[t.independent_position],
    }
    counts = pd.DataFrame(
        [
            dict(
                sample=name,
                entries=len(v),
                sdss_match=v.sdss_match.sum(),
                stellar=v.stellar.sum(),
                clean_star=v.clean_star.sum(),
                gaia_match=v.matched.sum(),
                gaia_photometric_cut=(v.matched & v.valid_g.eq(True)).sum(),
                gaia_astrometry_flagged=(v.matched & v.unreliable_astrometry.eq(True)).sum(),
            )
            for name, v in groups.items()
        ]
    )
    save(counts, "extra_counts")
    print(counts.to_string(index=False))
    save(
        hits[
            [
                "label",
                "name",
                "z",
                "Re_pc",
                "diameter_as",
                "dproj_kpc",
                "in_window",
                "redshift_source",
                "objID",
                "source_id",
                "sep_as",
                "gaia_sep_as",
                "sdss_gaia_sep_as",
                "propagated_sep_as",
                "type",
                "clean",
                "gr0",
                "ri0",
                "Mr_at_object_z",
                "passes_color_mag",
                "psfWidth_r",
                "phot_g_mean_mag",
                "valid_g",
                "unreliable_astrometry",
                "pm_sig",
                "plx_sig",
                "ruwe",
                "gaia_kept",
                "fit_pct",
                "star_p95",
                "pass_residual",
                "plausible_association",
            ]
        ],
        "stellar_controls",
    )
    imaging(s[(s.type == 6) & (s.sep_as <= 1)])
    env = nearby(d.loc[hits.index])
    env["offset_as"] = coords(env).separation(coords(d.loc[env.idx])).arcsec
    save(env, "control_neighbors")
    direct = visits(d.loc[hits.index], "control_visits")
    print(
        hits[
            ["label", "source_id", "sdss_gaia_sep_as", "propagated_sep_as", "gaia_kept", "pass_residual"]
        ].to_string(index=False)
    )
    return t, direct


def repetitions(t, direct):
    original = known()
    x = pd.concat(
        [
            original[["name", "ra", "dec"]].assign(duplicate_of=""),
            t[["name", "ra", "dec", "duplicate_of"]],
        ],
        ignore_index=True,
    )
    v = all_visits()
    v["sep_as"] = coords(v).separation(coords(x.loc[v.idx])).arcsec
    v["name"] = x.name.to_numpy()[v.idx]
    v["duplicate_of"] = x.duplicate_of.to_numpy()[v.idx]
    v = v[v.sep_as.le(1) & v["mode"].isin([1, 2]) & v.duplicate_of.eq("")].copy()
    v = v.sort_values("sep_as").drop_duplicates(["idx", "mjd", "run", "camcol", "field"])
    v["is_primary"] = v["mode"] == 1
    v["is_star"] = v.type == 6
    v = v.sort_values(["idx", "mode", "mjd"])
    save(v, "repeat_audit")
    stars = v.loc[v.is_star, "idx"].unique()
    focus = v[v.idx.isin(stars)].copy()
    assert set(focus.objID) == set(direct.loc[direct["mode"].isin([1, 2]), "objID"])
    assert set(focus[focus.is_primary & focus.is_star].objID) == set(t[t.stellar].objID)
    save(focus, "stellar_visits")
    both = v.groupby("idx")["mode"].nunique() == 2
    primary = v[v.is_primary]
    assert not primary.idx.duplicated().any()
    assert not primary.objID.duplicated().any()
    assert not primary.loc[primary.is_star, "clean"].eq(1).any()
    print("Unique positions with SDSS obs", v.idx.nunique(), "primary and secondary", both.sum())
    print(v.groupby(["mode", "type"]).size())


def geography(t):
    table = (
        pd.read_csv(reference("ce2015_vizier.tsv"), comment="#", sep="\t", dtype=str)
        .iloc[2:]
        .reset_index(drop=True)
    )
    cz = known().query("ref=='CZ15'")[["name", "z"]].copy()
    cz["dproj_kpc"] = pd.to_numeric(table.dproj, errors="coerce")
    cz["host_Mr"] = pd.to_numeric(table.rMAGH, errors="coerce")
    cz["host_z"] = pd.to_numeric(table.zH, errors="coerce")
    cz["reference"] = "CZ15"
    c = t[t.study.eq("C09")][["name", "z", "dproj_kpc", "redshift_source"]].copy()
    c["reference"] = "C09"
    a = pd.concat([cz, c], ignore_index=True)
    a["in_window"] = a.z.between(Z1, Z2)
    a["zone"] = np.select(
        [a.dproj_kpc.isna(), a.dproj_kpc < R1, a.dproj_kpc <= R2],
        ["unknown", "inner", "pilot"],
        default="outer",
    )
    save(a, "published_separations")
    print(a[a.in_window].groupby(["reference", "zone"]).size())


def stress_test(stars):
    # Retain the same fields. Change one assumption at a time, with the
    # broader inner-halo sample a diagnostic of what the pilot cannot classify.
    d = field_measurements(hosts(), stars)
    q = d[d.footprint & d.outside_mask & (d.R_kpc <= R2)].copy()
    q["zone"] = np.where(q.R_kpc < R1, "inner", "pilot")
    keep = q.plausible & q.psfMag_r.lt(21)
    for b in "gri":
        keep &= q["psfMagErr_" + b].between(0, 0.15, inclusive="neither") & q[b + "0"].between(0, 30)
    q = q[keep].copy()
    q["g_limit"] = q.unique & q.valid_g.eq(True)
    q["good_motion_data"] = q.g_limit & q.reliable.eq(True)
    q["motion_ok"] = q.good_motion_data & q.quiet.eq(True)
    q["high_residual"] = q.motion_ok & q.high_fit_residual.eq(True)
    save(q, "radius_quality_audit")
    counts = (
        q.groupby(["zone", "clean"])
        .agg(
            optical=("objID", "size"),
            g_limit=("g_limit", "sum"),
            usable=("good_motion_data", "sum"),
            quiet=("motion_ok", "sum"),
            residual=("high_residual", "sum"),
        )
        .reset_index()
    )
    print(counts.to_string(index=False))
    save(counts, "radius_quality_counts")
    pilot = q[q.zone.eq("pilot") & q.clean.eq(1)]
    orig = pd.read_csv(OUT / "field_audit.csv", dtype={"objID": str})
    assert set(pilot.objID) == set(orig.loc[orig.region.eq("host") & orig.baseline, "objID"])


def boundary_checks():
    x = pd.read_csv(OUT / "stellar_controls.csv", dtype={"source_id": str})
    ids = ",".join(x.source_id)
    q = f"SELECT source_id,phot_g_mean_mag,phot_g_mean_flux,phot_g_mean_flux_error,phot_g_n_obs,unreliable_g_photometry FROM gaiadr4.gaia_source WHERE source_id IN ({ids})"
    g = fetch(
        "control_flux",
        GAIA,
        dict(LANG="ADQL", REQUEST="doQuery", FORMAT="votable", MAXREC="100", QUERY=q),
        "vot",
    )
    assert set(g.source_id) == set(x.source_id)
    g["G_error_approx"] = 2.5 / np.log(10) * g.phot_g_mean_flux_error / g.phot_g_mean_flux
    g["margin_to_limit"] = 20.5 - g.phot_g_mean_mag
    save(g, "control_G_precision")
    print(g.to_string(index=False))
    audit = pd.read_csv(OUT / "radius_quality_audit.csv", dtype={"objID": str})
    missed = audit[audit.clean.eq(0) & ~audit.matched].reset_index(drop=True)
    imaging(missed)
    v = visits(missed, "quality_exclusion")
    print(v[["mode", "type", "clean", "rflags"]].to_string(index=False))


def run():
    s = diagnostics(gaia_spectra())
    stars = s[s["class"] == "STAR"]
    t, direct = expanded(stars)
    repetitions(t, direct)
    geography(t)
    stress_test(stars)
    stamps(exposures())
    boundary_checks()


if __name__ == "__main__":
    run()
