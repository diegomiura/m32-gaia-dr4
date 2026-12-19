"""Repeat SDSS observations and flag names at the four published test positions."""
import os

import pandas as pd

from collect import A, coords, pointlist, references, save


def run():
    t = references()
    targets = t[t.study.eq("Rey21")]
    res = A.sql(
        "external_visits",
        f"""SELECT q.idx,p.objID,p.ra,p.dec,p.mode,p.type,p.clean,p.mjd,p.run,p.camcol,p.field,
p.psfMag_r,p.cModelMag_r,dbo.fPhotoFlagsN(p.flags) AS names,dbo.fPhotoFlagsN(p.flags_r) AS rflags,f.psfWidth_r
FROM (VALUES {pointlist(targets)}) AS q(idx,x,y) CROSS APPLY dbo.fGetNearbyObjAllEq(q.x,q.y,0.05) n
JOIN PhotoObjAll p ON p.objID=n.objID JOIN Field f ON p.fieldID=f.fieldID""",
    )
    res["sep"] = coords(res).separation(coords(t.loc[res.idx])).arcsec
    res["name"] = t.loc[res.idx, "name"].to_numpy()
    use = res[res["mode"].isin([1, 2]) & res.sep.le(1)]
    use = use.sort_values("sep").drop_duplicates(["idx", "mjd", "run", "camcol", "field"])
    save(use.sort_values(["idx", "mjd"]), "external_visits")
    return use


if __name__ == "__main__":
    os.environ["PILOT_ONLINE"] = "1"
    print(run()[["name", "mjd", "mode", "type", "clean", "psfWidth_r"]].to_string(index=False))
