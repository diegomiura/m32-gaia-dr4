"""Run the catalog pilot from verified public inputs. See README.md."""
import numpy as np
import pandas as pd
from archive import OUT, COS, known, sdss_controls, gaia_controls, gaia_spectra, coords, SkyCoord
from fields import hosts, optical, dr4, spectroscopy, frame_data, C1, C2, R1, R2, Z1, Z2
from astropy import units as u
from astropy.time import Time
from scipy.stats import binomtest


def save(df, name):
    df.to_csv(OUT / (name + ".csv"), index=False, float_format="%.10g")


def distance_grid():
    c = known().query("ref=='Coma'").reset_index(drop=True)
    z = np.arange(10, 101) / 1000.0
    da = COS.angular_diameter_distance(z).value
    dm = COS.distmod(z).value
    t = pd.concat(
        [
            c.assign(
                z=z[i],
                DA_Mpc=da[i],
                DL_Mpc=COS.luminosity_distance(z[i]).value,
                theta_e_as=206.264806 * c.re_kpc / da[i],
                g_pred=c.Mg + dm[i],
            )
            for i in range(len(z))
        ],
        ignore_index=True,
    )
    t["small"] = t.theta_e_as <= 0.7
    t["bright"] = t.g_pred <= 22.2
    t["overlap"] = t.small & t.bright
    t["strict"] = (t.theta_e_as <= 0.35) & t.bright
    grid = (
        t.groupby(["z", "DA_Mpc", "DL_Mpc"])[["small", "bright", "overlap", "strict"]]
        .sum()
        .reset_index()
    )
    save(
        t[
            [
                "name",
                "re_kpc",
                "Mg",
                "z",
                "DA_Mpc",
                "DL_Mpc",
                "theta_e_as",
                "g_pred",
                "small",
                "bright",
                "overlap",
                "strict",
            ]
        ],
        "projections",
    )
    save(grid, "distance")
    return grid


def diagnostics(g):
    g = g.copy()
    g["agis"] = g.astrometry_origin.eq("all_source_astrometry") & g.astrometric_params.isin([31, 95])
    g["fit_pct"] = g.ipd_frac_high_gof.where(g.agis)
    g["plx_sig"] = (g.parallax - g.tentative_parallax_bias) / g.parallax_error
    x = g.pmra / g.pmra_error
    y = g.pmdec / g.pmdec_error
    rho = g.pmra_pmdec_corr.astype(float)
    g["pm_sig"] = np.sqrt(((x * x - 2 * rho * x * y + y * y) / (1 - rho * rho)).where(rho.abs() < 1))
    g["valid_g"] = g.unreliable_g_photometry.eq(False) & g.phot_g_mean_mag.between(0, 20.5)
    g["reliable"] = (
        g.agis
        & g.unreliable_astrometry.eq(False)
        & np.isfinite(g.plx_sig)
        & np.isfinite(g.pm_sig)
        & (g[["parallax_error", "pmra_error", "pmdec_error"]] > 0).all(axis=1)
    )
    g["foreground"] = g.reliable & ((g.pm_sig >= 5) | (g.plx_sig >= 5))
    g["quiet"] = g.reliable & ~g.foreground & (g.plx_sig > -5)
    return g


def benchmark(g, stars):
    """Nearest 40 reliable SDSS stars in G within 0.5 mag, excluding self."""
    g = g.copy()
    ref = stars[stars.reliable & stars.valid_g & stars.fit_pct.notna()]
    refmag = ref.phot_g_mean_mag.to_numpy()
    sids = ref.source_id.to_numpy()
    score = ref.fit_pct.to_numpy()
    values = []
    for obj in g.itertuples():
        delta = np.abs(refmag - obj.phot_g_mean_mag)
        which = np.flatnonzero((delta <= 0.5) & (sids != obj.source_id))
        take = which[np.argsort(delta[which], kind="stable")[:40]]
        f = score[take]
        values.append(
            (
                len(take),
                np.percentile(f, 95) if len(take) >= 20 else np.nan,
                np.median(f) if len(take) >= 20 else np.nan,
            )
        )
    g[["n_star", "star_p95", "star_median"]] = values
    g["high_fit_residual"] = g.fit_pct > g.star_p95
    return g


def match_gaia(src, g, host_table=None):
    """Full distances for the small fields. No global nearest match across field edges."""
    parts = []
    for key, s in src.groupby("hostfield") if host_table is not None else [(None, src)]:
        if host_table is not None:
            h = host_table.loc[key]
            cat = g.loc[
                coords(g).separation(SkyCoord(h.ra, h.dec, unit="deg")).arcsec < C2 / h.scale + 65
            ].copy()
            years = Time(s.mjd.to_numpy(), format="mjd").jyear[:, None] - cat.ref_epoch.to_numpy()
            # Linear motion over the small epoch differences. Missing motions are not used as evidence.
            dra = (
                years * cat.pmra.fillna(0).to_numpy() / (3.6e6 * np.cos(np.deg2rad(cat.dec.to_numpy())))
            )
            ddec = years * cat.pmdec.fillna(0).to_numpy() / 3.6e6
            pos = SkyCoord(cat.ra.to_numpy() + dra, cat.dec.to_numpy() + ddec, unit="deg")
        else:
            cat = g
            pos = coords(cat)
        sep = coords(s)[:, None].separation(pos).arcsec
        ii = np.argmin(sep, axis=1)
        d = cat.iloc[ii].copy().rename(columns={"ra": "gaia_ra", "dec": "gaia_dec"})
        d.index = s.index
        dist = sep[np.arange(len(s)), ii]
        d = d.where(pd.Series(dist <= 1, index=s.index), axis=0)
        d["gaia_sep_as"] = np.where(dist <= 2, dist, np.nan)
        d["gaia_n2"] = (sep <= 2).sum(axis=1)
        d["matched"] = dist <= 1
        parts.append(d)
    joined = src.join(pd.concat(parts))
    joined["unique"] = joined.matched & joined.gaia_n2.eq(1) & ~joined.source_id.duplicated(False)
    return joined


def truth(stars):
    k = known()
    k["in_window"] = k.z.between(Z1, Z2)
    s = sdss_controls()
    s["sdss_sep_as"] = coords(s).separation(coords(k.loc[s.row_id])).arcsec
    s = s.sort_values("sdss_sep_as").drop_duplicates("row_id").set_index("row_id")
    s = s.rename(columns={"ra": "sdss_ra", "dec": "sdss_dec"})
    k = k.join(s)
    # Keep the nearest neighbor for inspection even when it is too far away.
    k["sdss_match"] = k.sdss_sep_as <= 1
    k["stellar"] = k.sdss_match & k.type.eq(6)
    k["clean_star"] = k.stellar & k.clean.eq(1)
    k = match_gaia(k, benchmark(diagnostics(gaia_controls()), stars))
    k["g_cut"] = k.unique & k.valid_g.eq(True)
    k["gaia_usable"] = k.g_cut & k.reliable.eq(True)
    k["retained"] = k.gaia_usable & k.quiet.eq(True)
    k["joint"] = k.clean_star & k.retained
    k["loss"] = np.select(
        [~k.sdss_match, ~k.stellar, ~k.clean_star, ~k.unique, ~k.gaia_usable, ~k.retained],
        [
            "no SDSS match within 1 arcsec",
            "SDSS extended",
            "SDSS flagged",
            "no unique Gaia",
            "G or quality",
            "motion",
        ],
        default="retained",
    )
    save(k.reset_index(), "recovery")
    groups = {
        "CZ15": k[k.ref == "CZ15"],
        "CZ15 in window": k[k.in_window],
        "Coma": k[k.ref == "Coma"],
        "all": k,
    }
    results = []
    for key, d in groups.items():
        for stage in [
            "sdss_match",
            "stellar",
            "clean_star",
            "matched",
            "unique",
            "g_cut",
            "gaia_usable",
            "retained",
            "joint",
        ]:
            v = int(d[stage].sum())
            interval = binomtest(v, len(d)).proportion_ci(confidence_level=0.95)
            results.append(
                dict(
                    sample=key,
                    n_parent=len(d),
                    stage=stage,
                    count=v,
                    fraction=v / len(d),
                    low95=interval.low,
                    high95=interval.high,
                )
            )
    summary = pd.DataFrame(results)
    save(summary, "recovery_counts")
    print(summary.pivot(index="sample", columns="stage", values="count").to_string())
    return k


def performance(k, s):
    # Hold the G and quality limits fixed. These tests do not require an SDSS point-source label.
    allrows = []
    for sample, g in [
        ("cE", k[k.unique]),
        ("star", s[s["class"] == "STAR"]),
        ("QSO", s[s["class"] == "QSO"]),
    ]:
        x = g[g.valid_g.eq(True) & g.reliable.eq(True) & g.star_p95.notna()].copy()
        x["sample"] = sample
        allrows.append(
            x[
                [
                    "sample",
                    "source_id",
                    "phot_g_mean_mag",
                    "pm_sig",
                    "plx_sig",
                    "foreground",
                    "quiet",
                    "fit_pct",
                    "n_star",
                    "star_median",
                    "star_p95",
                    "high_fit_residual",
                ]
            ]
        )
    d = pd.concat(allrows, ignore_index=True)
    save(d, "diagnostic_sources")
    stats = []
    for tag, g in d.groupby("sample"):
        for lo, hi in [(0, 20.5), (18.5, 19.5), (19.5, 20.0), (20, 20.5)]:
            b = g[(g.phot_g_mean_mag > lo) & (g.phot_g_mean_mag <= hi)]
            stats.append(
                [
                    tag,
                    lo,
                    hi,
                    len(b),
                    int(b.foreground.sum()),
                    int(b.quiet.sum()),
                    b.fit_pct.median(),
                    int(b.high_fit_residual.sum()),
                    int((b.high_fit_residual & b.quiet).sum()),
                ]
            )
    summary = pd.DataFrame(
        stats,
        columns=[
            "sample",
            "G_lo",
            "G_hi",
            "n_tested",
            "foreground",
            "quiet",
            "median_fit_pct",
            "high_residual",
            "quiet_high",
        ],
    )
    save(summary, "diagnostics")
    print(summary.to_string(index=False))
    return d


def footprint_mask(d, bright):
    keep = np.ones(len(d), bool)
    if len(bright):
        sep = coords(d)[:, None].separation(coords(bright)).arcsec
        keep = (sep >= np.where(bright.psfMag_r < 12, 60.0, 30.0)).all(axis=1)
    return keep


def covered(d, frames):
    """Invert the SDSS scan-coordinate rotation. All coordinates in degrees."""
    inside = np.zeros(len(d), bool)
    dec = np.deg2rad(d.dec.to_numpy())
    for (node, incl), batch in frames.groupby(["node", "incl"]):
        a = np.deg2rad(d.ra.to_numpy() - node)
        i = np.deg2rad(incl)
        x, y, z = np.cos(a) * np.cos(dec), np.sin(a) * np.cos(dec), np.sin(dec)
        mu = (node + np.rad2deg(np.arctan2(y * np.cos(i) + z * np.sin(i), x))) % 360
        nu = np.rad2deg(np.arcsin(-y * np.sin(i) + z * np.cos(i)))
        for f in batch.itertuples():
            inside |= (mu >= f.muStart) & (mu < f.muEnd) & (nu >= f.nuStart) & (nu < f.nuEnd)
    return inside


def areas(h, opt, cover):
    out = []
    for r in h.itertuples():
        bright = opt[(opt.hostfield == r.field) & (opt.psfMag_r < 14)]
        for region, lo, hi in [("host", R1, R2), ("sky", C1, C2)]:
            cv = cover[cover.hostfield == r.field]
            # Uniform, fixed-seed area sampling to compute the union of bright-star masks.
            rng = np.random.default_rng(20261217 + r.field)
            theta = rng.random(40000) * 2 * np.pi
            radius = np.sqrt(rng.uniform(lo**2, hi**2, len(theta))) / r.scale
            pos = SkyCoord(r.ra, r.dec, unit="deg").directional_offset_by(
                theta * u.rad, radius * u.arcsec
            )
            test = pd.DataFrame(dict(ra=pos.ra.deg, dec=pos.dec.deg))
            in_frame = covered(test, cv)
            clear = in_frame & footprint_mask(test, bright)
            raw = np.pi * (hi**2 - lo**2) / (3600 * r.scale) ** 2
            out.append(
                [
                    r.field,
                    region,
                    in_frame.mean(),
                    raw,
                    clear.mean(),
                    raw * clear.mean(),
                    raw * clear.std() / np.sqrt(len(clear)),
                ]
            )
    a = pd.DataFrame(
        out,
        columns=[
            "field",
            "region",
            "frame_fraction",
            "area_deg2",
            "unmasked_fraction",
            "usable_deg2",
            "mask_mc_se_deg2",
        ],
    )
    save(a, "area")
    return a


def field_measurements(h, stars):
    o = optical(h)
    o = o.merge(
        h[["field", "scale", "DM", "ra", "dec", "z", "objID"]].rename(
            columns={
                "field": "hostfield",
                "ra": "host_ra",
                "dec": "host_dec",
                "z": "host_z",
                "objID": "host_objID",
            }
        ),
        on="hostfield",
        validate="m:1",
    )
    cen = SkyCoord(o.host_ra.to_numpy(), o.host_dec.to_numpy(), unit="deg")
    o["R_kpc"] = coords(o).separation(cen).arcsec * o.scale
    o["region"] = np.select(
        [o.R_kpc.between(R1, R2), o.R_kpc.between(C1, C2)], ["host", "sky"], default="outside"
    )
    o["outside_mask"] = False
    for key, g in o.groupby("hostfield"):
        o.loc[g.index, "outside_mask"] = footprint_mask(g, g[g.psfMag_r < 14])
    for band in "gri":
        o[band + "0"] = o["psfMag_" + band] - o["extinction_" + band]
    o["gr"] = o.g0 - o.r0
    o["ri"] = o.r0 - o.i0
    o["Mr_if_host"] = o.r0 - o.DM
    frames = frame_data(h)
    o["footprint"] = False
    for key, g in o.groupby("hostfield"):
        o.loc[g.index, "footprint"] = covered(g, frames[frames.hostfield == key])
    o["good_optical"] = o.clean.eq(1) & o.psfMag_r.lt(21)
    for band in "gri":
        o["good_optical"] &= o["psfMagErr_" + band].between(0, 0.15, inclusive="neither") & o[
            band + "0"
        ].between(0, 30)
    o["plausible"] = o.Mr_if_host.between(-20, -15) & o.gr.between(0.45, 1.1) & o.ri.between(0.10, 0.60)
    o = match_gaia(o, benchmark(diagnostics(dr4(h)), stars), h.set_index("field"))
    sp = spectroscopy(h)
    sp = sp.sort_values(["zWarning", "snMedian"], ascending=[True, False]).drop_duplicates("bestObjID")
    o = o.merge(
        sp[["bestObjID", "specObjID", "zWarning", "z", "class", "snMedian"]].rename(
            columns={"bestObjID": "objID", "z": "spec_z"}
        ),
        on="objID",
        how="left",
        validate="1:1",
    )
    o["dv_kms"] = 299792.458 * (o.spec_z - o.host_z) / (1 + o.host_z)
    o["spec_conflict"] = o.zWarning.eq(0) & (o["class"].isin(["STAR", "QSO"]) | o.dv_kms.abs().gt(1000))
    o["known"] = coords(o).match_to_catalog_sky(coords(known()))[1].arcsec < 2
    return o


def select_fields(h, stars):
    o = field_measurements(h, stars)
    o = o[o.region != "outside"].copy()
    stages = [
        ("SDSS primary point sources", o.type.eq(6)),
        ("footprint + bright-star mask", o.footprint & o.outside_mask),
        ("clean photometry", o.good_optical),
        ("colors + inferred luminosity", o.plausible),
        ("Gaia within 1 arcsec", o.matched),
        ("unique to 2 arcsec", o.unique),
        ("reliable G <= 20.5", o.valid_g.eq(True)),
        ("reliable astrometry", o.reliable.eq(True)),
        ("motion compatible", o.quiet.eq(True)),
        ("no spectral conflict or known cE", ~o.spec_conflict & ~o.known),
        ("above stellar p95", o.high_fit_residual.eq(True)),
    ]
    o["loss"] = "selected"
    keep = pd.Series(True, index=o.index)
    totals = []
    for title, rule in stages:
        o.loc[keep & ~rule, "loss"] = title
        keep &= rule
        if title == "colors + inferred luminosity":
            o["baseline"] = keep.copy()
        if title == "reliable astrometry":
            o["astrometry_pass"] = keep.copy()
        if title == "motion compatible":
            o["gaia_pass"] = keep.copy()
        if title == "no spectral conflict or known cE":
            o["review"] = keep.copy()
        totals.append([title] + [int((keep & (o.region == r)).sum()) for r in ("host", "sky")])
    o["selected"] = keep
    o["blend_flag"] = o.ipd_frac_multi_peak.gt(0) | o.blended.gt(0)
    summary = pd.DataFrame(totals, columns=["stage", "host", "sky"])
    save(summary, "counts")
    save(o, "field_audit")
    print(summary.to_string(index=False))
    return o, summary


def analyze():
    grid = distance_grid()
    samples = diagnostics(gaia_spectra())
    stars = samples[samples["class"] == "STAR"]
    s = benchmark(samples, stars)
    k = truth(stars)
    perf = performance(k, s)
    h = hosts()
    a = areas(h, optical(h), frame_data(h))
    o, counts = select_fields(h, stars)
    return grid, k, perf, h, a, o, counts
