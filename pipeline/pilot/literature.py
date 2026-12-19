"""Additional literature controls, using only public catalogs. See controls.md."""
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from archive import BASE, sql, coords


def literature():
    ch = pd.read_csv(BASE / "chilingarian09.csv")
    ch["name"] = ch.iau
    ch["study"] = "C09"
    pos = SkyCoord(ch.iau.tolist(), unit=("hourangle", "deg"))
    ch["ra"], ch["dec"] = pos.ra.deg, pos.dec.deg
    ch["z"] = ch.vr_kms / 299792.458
    s = pd.read_csv(BASE / "extra_sizes.txt", sep=" ")
    pos = SkyCoord(s.ra_hms, s.dec_dms, unit=("hourangle", "deg"))
    s["ra"], s["dec"] = pos.ra.deg, pos.dec.deg
    s["study"] = np.where(s.ref.str.startswith("FM"), "FM18", "AIMSS")
    mask = s.study == "AIMSS"
    s.loc[mask, "z"] = s.loc[mask, "vr_kms"] / 299792.458
    s["redshift_source"] = np.where(s.study == "FM18", "SDSS", "Keck")
    d = pd.concat([ch, s], ignore_index=True)
    d["label"] = [f'{r.study}-{r.Index+1 if r.study=="C09" else r.name}' for r in d.itertuples()]
    return d


def optical(d, prefix="published"):
    parts = []
    for j in range(0, len(d), 25):
        pts = ",".join(
            f"({r.Index},{r.ra:.9f}E0,{r.dec:.9f}E0)" for r in d.iloc[j : j + 25].itertuples()
        )
        parts.append(
            sql(
                f"{prefix}_opt{j}",
                f"""SELECT q.idx,p.objID,p.ra,p.dec,p.type,p.clean,p.mjd,p.psfMag_g,p.psfMag_r,p.psfMag_i,p.extinction_g,p.extinction_r,p.extinction_i,p.psfMagErr_g,p.psfMagErr_r,p.psfMagErr_i,p.cModelMag_r,p.petroR50_r,f.psfWidth_r
FROM (VALUES {pts}) AS q(idx,x,y) CROSS APPLY dbo.fGetNearbyObjEq(q.x,q.y,0.08333333) n
JOIN PhotoObj p ON p.objID=n.objID JOIN Field f ON p.fieldID=f.fieldID WHERE p.mode=1""",
            )
        )
    s = pd.concat(parts, ignore_index=True)
    s["sep_as"] = coords(s).separation(coords(d.loc[s.idx])).arcsec
    return s.sort_values(["idx", "sep_as"])
