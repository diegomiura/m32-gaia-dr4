from followup import *

names = []
for key in ["EPOCH_PHOTOMETRY", "XP_SAMPLED"]:
    jobs[key] = (
        key + ".fits",
        base,
        dict(RETRIEVAL_TYPE=key, ID=ID, RELEASE="Gaia DR4", FORMAT="FITS"),
    )
    names.append(key)
jobs["epochcsv"] = (
    "epdata.csv",
    base,
    dict(RETRIEVAL_TYPE="EPOCH_PHOTOMETRY", ID=ID, RELEASE="Gaia DR4", FORMAT="csv"),
)
jobs["meanfield"] = (
    "meanfield.csv",
    ps + "mean.csv",
    dict(
        ra=ra,
        dec=dec,
        radius=0.058,
        columns="[objID,raMean,decMean,nDetections,rMeanPSFMag,iMeanPSFMag,gMeanPSFMag]",
        **{"nDetections.gte": 5}
    ),
)


def stars():
    import pandas as pd
    from astropy.coordinates import SkyCoord
    from astropy.table import Table

    p = pd.read_csv(RAW / "meanfield.csv")
    x = Table.read(
        RAW.parent.parent / "extension/raw/fields.vot", format="votable"
    ).to_pandas()
    c = pd.read_csv(RAW.parent / "output/profiles.csv")
    c = c[
        (c.image == "ps1_i")
        & (c.bg1 == 3)
        & (c.order == 1)
        & c.ok
        & (~c.target)
        & (c.dist < 120)
    ]
    x = x[x.SOURCE_ID.isin(c.sid)].copy()
    i, d, _ = SkyCoord(x.ra, x.dec, unit="deg").match_to_catalog_sky(
        SkyCoord(p.raMean, p.decMean, unit="deg")
    )
    for j, sep in zip(i, d.arcsec):
        if sep < 1:
            obj = str(p.objID.iloc[j])
            key = "ps" + obj
            jobs[key] = (key + ".csv", ps + "detection.csv", dict(objID=obj))
            yield key


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:
        ft = [pool.submit(fetch, k) for k in names + ["epochcsv", "meanfield"]]
        ft[-1].result()
        if (RAW / "meanfield.csv").exists():
            list(pool.map(fetch, list(stars())))
