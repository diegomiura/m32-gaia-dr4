"""Small, fixed pilot fields, with an equal-area local comparison for each host."""
import numpy as np
import pandas as pd
from archive import COS, OUT, sql, gaia, coords


# Projected distances in kpc. Each annulus has the same area in the tangent plane.
R1, R2, C1 = 25.0, 150.0, 250.0
C2 = np.sqrt(C1**2 + R2**2 - R1**2)
Z1, Z2 = 0.030, 0.050
N = 12


def hosts():
    parent = sql(
        "luminous",
        """SELECT s.specObjID,p.objID,p.ra,p.dec,s.z,p.petroMag_r,p.extinction_r,p.petroR90_r,p.modelMag_g,p.modelMag_r,p.extinction_g
FROM SpecObj s JOIN PhotoObj p ON p.objID=s.bestObjID
WHERE s.class='GALAXY' AND s.zWarning=0 AND s.z BETWEEN 0.030 AND 0.050
AND s.ra BETWEEN 160 AND 235 AND s.dec BETWEEN 18 AND 47
AND p.mode=1 AND p.type=3 AND p.clean=1 AND p.petroMag_r BETWEEN 10 AND 14.6
AND p.petroR90_r BETWEEN 1 AND 70""",
    )
    parent["DA_Mpc"] = COS.angular_diameter_distance(parent.z.to_numpy()).value
    parent["DM"] = COS.distmod(parent.z.to_numpy()).value
    parent["Mr_proxy"] = parent.petroMag_r - parent.extinction_r - parent.DM
    parent["gr0"] = parent.modelMag_g - parent.extinction_g - parent.modelMag_r + parent.extinction_r
    parent["scale"] = parent.DA_Mpc * 1000 / 206264.806247  # kpc per arcsec
    parent["R90_kpc"] = parent.scale * parent.petroR90_r
    pick = parent[(parent.Mr_proxy <= -22.5) & parent.gr0.between(0.65, 1.1) & (parent.R90_kpc <= R1)]
    # Round-robin sampling, brightest first within each equal redshift bin.
    pick = pick.sort_values(["Mr_proxy", "objID"]).drop_duplicates("objID")
    pick["zbin"] = pd.cut(pick.z, np.linspace(Z1, Z2, 5), labels=False, include_lowest=True)
    pick["within_bin"] = pick.groupby("zbin").cumcount()
    chosen = []
    for i, row in pick.sort_values(["within_bin", "zbin"]).iterrows():
        if chosen and coords(parent.loc[[i]]).separation(coords(parent.loc[chosen])).deg.min() < 0.4:
            continue
        chosen.append(i)
        if len(chosen) == N:
            break
    if len(chosen) != N:
        raise ValueError(f"Only {len(chosen)} hosts from {len(parent)} spectra")
    h = pick.loc[chosen].copy().reset_index(drop=True)
    h.insert(0, "field", np.arange(1, N + 1))
    h.to_csv(OUT / "hosts.csv", index=False)
    return h


def field_values(h):
    return ",".join(
        f"({r.field},{r.ra:.9f}E0,{r.dec:.9f}E0,{(C2/r.scale+65)/60:.8f}E0)" for r in h.itertuples()
    )


def optical(h):
    return sql(
        "stars",
        f"""SELECT q.hostfield,p.objID,p.ra,p.dec,p.type,p.clean,p.psfMag_g,p.psfMag_r,p.psfMag_i,p.psfMagErr_g,p.psfMagErr_r,p.psfMagErr_i,p.extinction_g,p.extinction_r,p.extinction_i,p.mjd,p.cModelMag_r,f.psfWidth_r
FROM (VALUES {field_values(h)}) AS q(hostfield,myra,mydec,radius)
CROSS APPLY dbo.fGetNearbyObjEq(q.myra,q.mydec,q.radius) n JOIN PhotoObj p ON n.objID=p.objID JOIN Field f ON p.fieldID=f.fieldID
WHERE p.mode=1 AND p.type=6 AND p.psfMag_r BETWEEN 0 AND 22.5""",
    )


def spectroscopy(h):
    return sql(
        "spectra",
        f"""SELECT q.hostfield,s.specObjID,s.bestObjID,s.ra,s.dec,s.class,s.z,s.zWarning,s.snMedian
FROM (VALUES {field_values(h)}) AS q(hostfield,myra,mydec,radius)
CROSS APPLY dbo.fGetNearbySpecObjEq(q.myra,q.mydec,q.radius) n JOIN SpecObj s ON n.specObjID=s.specObjID""",
    )


def dr4(h):
    condition = " OR\n".join(
        f"1=CONTAINS(POINT('ICRS',g.ra,g.dec),CIRCLE('ICRS',{r.ra:.9f},{r.dec:.9f},{(C2/r.scale+65)/3600:.10f}))"
        for r in h.itertuples()
    )
    return gaia("fields", condition)


def frame_data(h):
    return sql(
        "imaging_frames",
        f"""SELECT DISTINCT q.hostfield,p.fieldID,f.ra,f.dec,f.muStart,f.muEnd,f.nuStart,f.nuEnd,r.node,r.incl
FROM (VALUES {field_values(h)}) AS q(hostfield,myra,mydec,radius)
CROSS APPLY dbo.fGetNearbyObjEq(q.myra,q.mydec,q.radius) n JOIN PhotoObj p ON p.objID=n.objID
JOIN Field f ON p.fieldID=f.fieldID JOIN Frame r ON p.fieldID=r.fieldID
WHERE p.mode=1""",
    )
