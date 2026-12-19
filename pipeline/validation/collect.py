"""Read the locked protocol, build the optical parents, and cache public queries."""
from pathlib import Path
import sys, os, itertools
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / "pilot"))
import archive as A
from literature import literature
from archive import coords

OUT = BASE / "output"
RAW = BASE / "raw"
for d in [OUT, RAW]:
    d.mkdir(exist_ok=True)
A.RAW = RAW
A.COLS += ",astrometric_gof_al,visibility_periods_used"
for item in (BASE / "protocol.sha256").read_text().splitlines():
    checksum, path = item.split()
    if A.digest((BASE.parent / path).read_bytes()) != checksum:
        raise ValueError("Protocol or holdout definition differs from frozen copy")


def save(d, k):
    d.to_csv(OUT / (k + ".csv"), index=False)


def references():
    orig = A.known().reset_index().rename(columns={"ref": "study"})
    other = literature()
    orig["Re_pc"] = orig.re_kpc * 1000
    y = pd.read_csv(BASE / "rey21.csv").assign(study="Rey21")
    d = pd.concat([orig, other, y], ignore_index=True)[
        ["name", "study", "ra", "dec", "z", "Re_pc", "redshift_source", "cluster"]
    ]
    d["idx"] = d.index
    sep = coords(d)[:, None].separation(coords(d)).arcsec
    d["first_idx"] = [int(np.flatnonzero(row < 2)[0]) for row in sep]
    d["first"] = d.idx == d.first_idx
    assert d["first"].sum() == 252 and d.iloc[-4:]["first"].all()
    return d


def centers():
    p = pd.read_csv(BASE / "rey21.csv")
    pairs = list(zip(p.ra, p.dec)) + list(itertools.product([135, 175, 215, 245], [22, 42]))
    d = pd.DataFrame(pairs, columns=["ra", "dec"])
    d["field"] = ["V%02d" % (i + 1) for i in range(len(d))]
    return d


def pointlist(x):
    return ",".join(f"({r.Index},{r.ra:.9f}E0,{r.dec:.9f}E0)" for r in x.itertuples())


OPT = """p.objID,p.ra,p.dec,p.type,p.clean,p.mjd,p.psfMag_g,p.psfMag_r,p.psfMag_i,p.extinction_g,p.extinction_r,p.extinction_i,p.psfMagErr_g,p.psfMagErr_r,p.psfMagErr_i,p.modelMag_g,p.modelMag_r,p.cModelMag_r,p.petroR50_r,f.psfWidth_r"""
SPEC = """s.specObjID,s.z AS specz,s.zWarning,s.class,s.snMedian,s.ra AS spec_ra,s.dec AS spec_dec"""
JOIN = " JOIN PhotoObj p ON p.objID=s.bestObjID JOIN Field f ON p.fieldID=f.fieldID"
CUT = "s.zWarning=0 AND p.mode=1"


def optical_controls():
    pts = []
    for i, (ra, de) in enumerate(itertools.product([125, 160, 195, 230], [4, 18, 32, 46])):
        key = f"G{i+1:02d}"
        q = f"""SELECT {SPEC},{OPT} FROM SpecObj s{JOIN}
WHERE {CUT} AND s.class='GALAXY' AND s.z BETWEEN 0.030 AND 0.050
AND s.ra BETWEEN {ra-4} AND {ra+4} AND s.dec BETWEEN {de-4} AND {de+4}"""
        pts.append(A.sql(key, q).assign(field=key))
    return pd.concat(pts, ignore_index=True)


def validation_fields():
    pts = []
    for c in centers().itertuples():
        q = f"""SELECT {SPEC},{OPT} FROM dbo.fGetNearbySpecObjEq({c.ra:.7f},{c.dec:.7f},30.0) n
JOIN SpecObj s ON s.specObjID=n.specObjID{JOIN}
WHERE {CUT} AND s.class IN ('STAR','QSO','GALAXY')"""
        pts.append(A.sql(c.field, q).assign(field=c.field))
    return pd.concat(pts, ignore_index=True)


def ref_phot(ref):
    out = []
    for j in range(0, len(ref), 18):
        v = pointlist(ref.iloc[j : j + 18])
        q = f"""SELECT q.idx,{OPT},{SPEC},p.fieldID,f.muStart,f.muEnd,f.nuStart,f.nuEnd,r.node,r.incl
FROM (VALUES {v}) AS q(idx,x,y) CROSS APPLY dbo.fGetNearbyObjEq(q.x,q.y,0.24) n
JOIN PhotoObj p ON n.objID=p.objID JOIN Field f ON p.fieldID=f.fieldID JOIN Frame r ON p.fieldID=r.fieldID
LEFT JOIN SpecObj s ON p.objID=s.bestObjID WHERE p.mode=1"""
        out.append(A.sql("photo" + str(j), q))
    x = pd.concat(out, ignore_index=True)
    x["sep"] = coords(x).separation(coords(ref.loc[x.idx])).arcsec
    return x.sort_values(
        ["idx", "sep", "snMedian", "specObjID"], ascending=[True, True, False, True]
    ).drop_duplicates(["idx", "objID"])


def gaia_near(key, d):
    parts = []
    for j in range(0, len(d), 72):
        parts.append(A.gaia(key + str(j), A.cones(d.iloc[j : j + 72], 16)))
    return pd.concat(parts, ignore_index=True).drop_duplicates("source_id").reset_index(drop=True)


def extra_frames(ref):
    near = ref_phot(ref)
    x = ref.loc[~ref.idx.isin(near.loc[near.sep <= 1, "idx"])]
    q = f"""SELECT DISTINCT q.idx,p.fieldID,f.muStart,f.muEnd,f.nuStart,f.nuEnd,r.node,r.incl
FROM (VALUES {pointlist(x)}) AS q(idx,x,y) CROSS APPLY dbo.fGetNearbyObjEq(q.x,q.y,3.0) n
JOIN PhotoObj p ON n.objID=p.objID JOIN Field f ON p.fieldID=f.fieldID JOIN Frame r ON p.fieldID=r.fieldID
WHERE p.mode=1"""
    return A.sql("frames", q)


if __name__ == "__main__":
    os.environ["PILOT_ONLINE"] = "1"
    mode = sys.argv[1]
    if mode == "opt":
        ref_phot(references())
        optical_controls()
        validation_fields()
    if mode == "frames":
        extra_frames(references())
    if mode == "ref":
        gaia_near("ref", references())
        gaia_near("sq", A.spectra().reset_index(drop=True))
