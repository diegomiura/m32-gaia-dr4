from fetch import *

jobs2 = {}
for b in "irg":
    line = next(
        line.split()
        for line in (RAW / "psimages.txt").read_text().splitlines()
        if line.split()[4] == b
    )
    jobs2[b] = (
        f"ps1_{b}.fits",
        "https://ps1images.stsci.edu/cgi-bin/fitscut.cgi",
        dict(ra=ra, dec=dec, format="fits", size=1600, red=line[7]),
    )
jobs2["gcat"] = (
    "gcat.csv",
    esa,
    gaia("SELECT * FROM gaiadr3.galaxy_candidates WHERE source_id=" + ID),
    True,
)
jobs2["schema"] = (
    "schema.csv",
    esa,
    gaia(
        "SELECT table_name,description FROM tap_schema.tables WHERE table_name LIKE 'gaiadr4.%'"
    ),
    True,
)
jobs2["simbad"] = (
    "simbad.csv",
    "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync",
    jobs["simbad"][2],
    True,
)
jobs2["ned"] = (
    "ned.csv",
    jobs["ned"][1],
    dict(
        REQUEST="doQuery",
        LANG="ADQL",
        FORMAT="csv",
        QUERY="SELECT TOP 200 * FROM NEDTAP.objdir WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',197.848188,34.42536539,0.01))",
    ),
)
jobs2["sdss"] = ("sdss_r.fits.bz2", jobs["framer"][1].replace("dr17", "dr18"))
jobs2["legacy"] = (
    "north_r.fits",
    "https://www.legacysurvey.org/viewer/fits-cutout",
    dict(ra=ra, dec=dec, pixscale=0.262, size=1200, bands="r", layer="ls-dr9-north"),
)
jobs2["other"] = (
    "sdss_extra.csv",
    "https://skyserver.sdss.org/dr18/SkyServerWS/SearchTools/SqlSearch",
    dict(
        cmd="""SELECT p.objID,p.ra,p.dec,p.type,p.clean,p.psfMag_u,p.psfMag_g,p.psfMag_r,p.psfMag_i,p.psfMag_z,p.modelMag_u,p.modelMag_g,p.modelMag_r,p.modelMag_i,p.modelMag_z,b.z,b.zErr FROM PhotoObj p LEFT JOIN Photoz b ON p.objID=b.objID WHERE p.objID IN (1237665128548597767,1237665128548597774)""",
        format="csv",
    ),
)
if __name__ == "__main__":
    jobs.update(jobs2)
    keys = [k for k in sys.argv[1:] if not k.startswith("-")] or list(jobs2)
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fetch, keys))
