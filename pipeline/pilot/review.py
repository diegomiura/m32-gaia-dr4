"""Small archival sanity checks on rejected sources. No changes to the main cuts."""
import numpy as np
import pandas as pd
from archive import RAW, OUT, coords, fetch, known


def checks(o):
    keep = o.footprint & o.outside_mask & o.good_optical & o.unique & o.quiet.eq(True)
    faint = (
        keep
        & o.plausible
        & o.unreliable_g_photometry.eq(False)
        & o.phot_g_mean_mag.between(20.5, 21, inclusive="right")
    )
    broad = keep & ~o.plausible & o.valid_g.eq(True)
    audit = o.loc[faint | broad].copy()
    audit["reason"] = np.where(audit.plausible, "20.5 < G <= 21", "outside color or luminosity box")
    return audit


def imaging(q):
    url = "https://skyserver.sdss.org/dr18/SkyServerWS/ImgCutout/getjpeg"
    for r in q.itertuples():
        fetch(
            "image_" + str(r.objID),
            url,
            dict(ra=f"{r.ra:.8f}", dec=f"{r.dec:.8f}", scale="0.16", width=240, height=240),
            "jpg",
        )


def desi(q):
    url = "https://datalab.noirlab.edu/query/query"
    clause = " OR ".join(
        f"q3c_radial_query(mean_fiber_ra,mean_fiber_dec,{r.ra:.7f},{r.dec:.7f},0.003)"
        for r in q.itertuples()
    )
    sql = (
        "SELECT targetid,mean_fiber_ra AS ra,mean_fiber_dec AS dec,spectype,z,zerr,zwarn,zcat_primary,deltachi2 FROM desi_dr1.zpix WHERE zcat_primary AND ("
        + clause
        + ")"
    )
    return fetch("desi", url, {"sql": sql, "ofmt": "csv", "async": "False"}, "txt")


def followup(o):
    audit = checks(o)
    additional = known().iloc[[52, 147]].rename(columns={"published_id": "objID"})
    host = audit[audit.region == "host"]
    imaging(pd.concat([host, additional])[["objID", "ra", "dec"]])
    d = desi(audit)
    if len(d):
        idx, sep, _ = coords(audit).match_to_catalog_sky(coords(d))
        hit = d.iloc[idx].add_prefix("desi_").reset_index(drop=True)
        hit["desi_sep_as"] = sep.arcsec
        hit.loc[sep.arcsec > 1, :] = np.nan
        audit = pd.concat([audit.reset_index(drop=True), hit], axis=1)
    audit["image"] = audit.objID.apply(
        lambda x: "../raw/image_" + x + ".jpg" if (RAW / ("image_" + x + ".jpg")).exists() else ""
    )
    cols = [
        "region",
        "hostfield",
        "objID",
        "source_id",
        "ra",
        "dec",
        "phot_g_mean_mag",
        "pm_sig",
        "plx_sig",
        "fit_pct",
        "star_p95",
        "gr",
        "ri",
        "Mr_if_host",
        "R_kpc",
        "class",
        "spec_z",
        "reason",
        "image",
    ] + [x for x in audit if x.startswith("desi_")]
    audit[cols].to_csv(OUT / "sensitivity.csv", index=False)
    return audit[cols]
