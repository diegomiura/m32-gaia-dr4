"""Supplemental imaging checks on spectrum-linked SDSS primary objects."""
import sys, os
import pandas as pd
import numpy as np
from spec_fetch import ROOT, RAW, OUT, sample
from additional import additional

sys.path.insert(0, str(ROOT))
from pilot import archive


def combined(online=False):
    archive.RAW = RAW / "optical"
    archive.RAW.mkdir(exist_ok=True)
    os.environ["PILOT_ONLINE"] = "1" if online else "0"
    frames = []
    rows = sample()
    for i in range(0, len(rows), 56):
        ids = ",".join(r["specObjID"] for r in rows[i : i + 56])
        query = f"""SELECT s.specObjID,s.class,s.zWarning,s.bestObjID,p.objID,p.mode,p.type,p.clean,p.ra,p.dec,
p.psfMag_g,p.psfMag_r,p.psfMag_i,p.extinction_g,p.extinction_r,p.extinction_i,p.psfMagErr_g,p.psfMagErr_r,p.psfMagErr_i
FROM SpecObj s LEFT JOIN PhotoObjAll p ON p.objID=s.bestObjID
WHERE s.specObjID IN ({ids})"""
        df = archive.sql(f"imaging_{i:03d}", query)
        assert len(df) == len(set(df.specObjID)) and set(df.specObjID) == set(
            ids.split(",")
        )
        frames.append(df)
    a = pd.concat(frames, ignore_index=True)
    source = pd.DataFrame(rows)[["specObjID", "source_id", "class", "field"]]
    a = a.merge(source, on=["specObjID", "class"], validate="one_to_one")
    assert len(a) == 316 and a.zWarning.eq(0).all()
    a["sample"] = "Table 4"
    b = pd.read_csv(
        ROOT / "validation/output/validation_full.csv",
        dtype={"specObjID": str, "source_id": str, "objID": str},
    )
    b = b[b.specObjID.isin({r["specObjID"] for r in additional()})].copy()
    # The validation query selected mode=1 and matched objID to bestObjID.
    b["mode"] = 1
    b["bestObjID"] = b.objID
    b["sample"] = "Appendix C"
    d = pd.concat([a, b[a.columns]], ignore_index=True)
    assert len(d) == 609 and d.source_id.is_unique
    quality = d["mode"].eq(1) & d["type"].eq(6) & d.clean.eq(1) & d.psfMag_r.lt(21)
    for band in "gri":
        d[band + "0"] = d["psfMag_" + band] - d["extinction_" + band]
        quality &= d["psfMagErr_" + band].between(0, 0.15, inclusive="neither") & d[
            band + "0"
        ].between(0, 30)
    d["gr"] = d.g0 - d.r0
    d["ri"] = d.r0 - d.i0
    d["point_photometry"] = quality
    d["point_photometry_color"] = (
        quality & d.gr.between(0.45, 1.1) & d.ri.between(0.1, 0.6)
    )
    assert set(b[b.stellar].source_id) == set(
        d[d["sample"].eq("Appendix C") & d.point_photometry_color].source_id
    )
    return d.sort_values(["sample", "class", "source_id"])


if __name__ == "__main__":
    d = combined("--fetch" in sys.argv)
    OUT.mkdir(exist_ok=True)
    d.to_csv(OUT / "imaging.csv", index=False, float_format="%.12g")
    print(
        d.groupby(["sample", "class"])[
            ["point_photometry", "point_photometry_color"]
        ].sum()
    )
    print(d.groupby(["sample", "class", "type", "mode"], dropna=False).size())
