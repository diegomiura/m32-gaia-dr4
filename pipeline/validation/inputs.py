"""Optical sample membership and deduplication, independent of Gaia measurements."""
import hashlib
import pandas as pd
from collect import (
    A,
    centers,
    coords,
    gaia_near,
    optical_controls,
    ref_phot,
    references,
    save,
    validation_fields,
)


def dedup(d):
    return (
        d.sort_values(["objID", "snMedian", "specObjID"], ascending=[True, False, True])
        .drop_duplicates("objID")
        .reset_index(drop=True)
    )


def sq_parent():
    frames = []
    for i, f in enumerate(["NGC2608", "NGC4799", "NGC6181"]):
        x = pd.read_csv(A.reference(f"window/{f}_spec.csv"), comment="#", dtype={"specObjID": str})
        frames.append(x.assign(field=f))
    return pd.concat(frames, ignore_index=True).rename(columns={"z": "specz"})


def parents():
    r = references()
    x = ref_phot(r)
    seen_spec = set(x.loc[(x.idx < 258) & (x.sep <= 1), "specObjID"].dropna())
    seen_spec.update(sq_parent().specObjID)
    seen_obj = set(x.loc[(x.idx < 258) & (x.sep <= 1), "objID"])
    for key in ["field_audit", "hosts"]:
        f = pd.read_csv(A.OUT / (key + ".csv"), dtype=str)
        seen_obj.update(f.objID)
        seen_spec.update(f.specObjID.dropna())
    v = dedup(validation_fields())
    v["old_dist"] = coords(v).match_to_catalog_sky(coords(r.iloc[:258]))[1].arcsec
    v["old"] = v.objID.isin(seen_obj) | v.specObjID.isin(seen_spec) | (v.old_dist <= 2)
    assert v["field"].nunique() == 12
    g = dedup(optical_controls())
    g["ref_dist"] = coords(g).match_to_catalog_sky(coords(r))[1].arcsec
    g["test_dist"] = coords(g).match_to_catalog_sky(coords(centers()))[1].deg
    g["old"] = (
        g.objID.isin(seen_obj)
        | g.specObjID.isin(seen_spec)
        | (g.ref_dist <= 2)
        | (g.test_dist <= 0.5)
        | g.objID.isin(v.objID)
        | g.specObjID.isin(v.specObjID)
    )
    g["hash"] = g.specObjID.map(lambda s: hashlib.sha256(s.encode()).hexdigest())
    g = g.sort_values(["field", "hash"])
    g["use"] = g.index.isin(g[~g.old].groupby("field").head(200).index)
    assert not g.loc[g.use, "objID"].isin(v.objID).any()
    save(g, "galaxy_sampling")
    save(v, "test_sampling")
    return g[g.use].reset_index(drop=True), v[~v.old].reset_index(drop=True)


if __name__ == "__main__":
    g, v = parents()
    print(len(g), len(v), v.groupby(["field", "class"]).size().unstack())


def star_data():
    # Requery even the spectra lost by the older pilot association.
    base = A.spectra().reset_index(drop=True)
    raw = sq_parent()
    other = raw[~raw.specObjID.isin(base.specObjID)].reset_index(drop=True)
    assert len(base) + len(other) == len(raw) and raw.specObjID.is_unique
    return (
        pd.concat([gaia_near("sq", base), gaia_near("more", other)], ignore_index=True)
        .drop_duplicates("source_id")
        .reset_index(drop=True)
    )
