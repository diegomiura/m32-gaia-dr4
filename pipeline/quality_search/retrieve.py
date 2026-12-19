"""Reconstruct the added objects by ID. Verify the archive locally unless --fetch is given."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys, os
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = HERE / "raw"
OUT = HERE / "output"
sys.path[:0] = [str(ROOT), str(ROOT / "spec_scans"), str(ROOT / "search150")]
from spec_fetch import download
from fetch import requests_for_sample
from pilot import archive


def read(name):
    return pd.read_csv(
        ROOT / (name + ".csv"),
        low_memory=False,
        dtype={
            k: str
            for k in ("source_id", "objID", "specObjID", "host_objID", "transit_id")
        },
    )


def optical_photometry(d):
    """Use observed r for the query window and dereddened PSF magnitudes for colors."""
    good = d.clean.eq(1) & d.psfMag_r.between(0, 22.5)
    for band in "gri":
        d[band + "0"] = d["psfMag_" + band] - d["extinction_" + band]
        good &= d["psfMagErr_" + band].between(0, 0.15, inclusive="neither") & d[
            band + "0"
        ].between(0, 30)
    d["gr"] = d.g0 - d.r0
    d["ri"] = d.r0 - d.i0
    colors = d.gr.between(0.45, 1.10) & d.ri.between(0.10, 0.60)
    return good, colors


def host_parent():
    # The archive has a Gaia search for every parent row. Its historical
    # cumulative flags included extra r and G limits. Rebuild from measurements.
    src = read("search150/output/sources")
    src = src.drop(
        columns=[c for c in src if c.startswith("pass_")]
        + ["first_exclusion", "good_optical", "plausible"]
    )
    good, colors = optical_photometry(src)
    src["Mr_if_host"] = src.r0 - src.DM
    src["parent"] = src.type.eq(6) & src.psfMag_r.between(0, 22.5) & src.R_kpc.le(150)
    assert src.parent.all() and src.objID.is_unique
    src["area"] = src.parent & src.footprint & src.outside_mask
    src["photometry"] = src.area & good
    src["optical"] = src.photometry & colors & src.Mr_if_host.between(-20, -15)
    return src


def frames():
    field = host_parent()
    yield "host", field[field.optical].copy()
    for key, name in [
        ("CZ15", "ce_window"),
        ("three", "star_quasar"),
        ("twelve", "validation_full"),
    ]:
        yield key, read("validation/output/" + name)


def additions():
    parts = []
    for label, d in frames():
        ok = (
            d["unique"].eq(True)
            & d.reliable.eq(True)
            & d.unreliable_g_photometry.eq(False)
            & np.isfinite(d.phot_g_mean_mag)
        )
        if label == "host":
            ok &= d.pm_sig.ge(5)
        elif label != "CZ15":
            ok &= d.quiet.eq(True) & d["class"].isin(["STAR", "QSO"])
        rows = d.loc[
            ok & d.phot_g_mean_mag.gt(20.5),
            ["source_id", "specObjID", "class", "gaia_ra", "gaia_dec"],
        ].copy()
        rows["cohort"] = label
        rows["population"] = label if label in ["host", "CZ15"] else rows["class"]
        parts.append(rows)
    new = (
        pd.concat(parts).sort_values(["population", "source_id"]).reset_index(drop=True)
    )
    assert new.population.value_counts().to_dict() == {
        "host": 12,
        "CZ15": 1,
        "STAR": 5,
        "QSO": 106,
    }
    assert new.source_id.is_unique and new.source_id.str.isdigit().all()
    return new


def jobs():
    rows = additions().to_dict("records")
    requests = list(requests_for_sample(rows))
    for i in range(0, len(rows), 10):
        req = requests[i][1]
        req["params"]["ID"] = ",".join(r["source_id"] for r in rows[i : i + 10])
        yield f"batch_{i//10:02d}", req
    yield from requests[len(rows) :]


def gaia(online=False):
    RAW.mkdir(exist_ok=True)
    tasks = list(jobs())
    errors = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(download, k, v, online, RAW): k for k, v in tasks}
        for i, f in enumerate(as_completed(futures), 1):
            if f.exception():
                errors.append((futures[f], str(f.exception())[:150]))
            if i % 10 == 0 or i == len(tasks):
                print(
                    i,
                    "of",
                    len(tasks),
                    "responses checked, errors",
                    len(errors),
                    flush=True,
                )
    if errors:
        raise RuntimeError(errors)


def optical(online=False):
    archive.RAW = RAW
    os.environ["PILOT_ONLINE"] = "1" if online else "0"
    new = additions()
    ids = new.loc[new.cohort.eq("three"), "specObjID"].tolist()
    parts = []
    for i in range(0, len(ids), 50):
        q = f"""SELECT s.specObjID,s.class,s.zWarning,s.bestObjID,p.objID,p.mode,p.type,p.clean,p.ra,p.dec,
p.psfMag_g,p.psfMag_r,p.psfMag_i,p.extinction_g,p.extinction_r,p.extinction_i,p.psfMagErr_g,p.psfMagErr_r,p.psfMagErr_i
FROM SpecObj s LEFT JOIN PhotoObjAll p ON p.objID=s.bestObjID
WHERE s.specObjID IN ({','.join(ids[i:i+50])})"""
        parts.append(archive.sql(f"optical_{i:03d}", q))
    img = pd.concat(parts, ignore_index=True)
    assert (
        set(img.specObjID) == set(ids)
        and img.specObjID.is_unique
        and img.zWarning.eq(0).all()
    )
    return img


if __name__ == "__main__":
    mode = "--fetch" in sys.argv
    if "--optical" not in sys.argv:
        gaia(mode)
    if "--gaia" not in sys.argv:
        optical(mode)
