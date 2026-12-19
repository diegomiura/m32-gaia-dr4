"""Read-only public survey requests for the field 19 source. Run with --fetch to use the network."""
import sys, json, hashlib
from datetime import datetime, timezone
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests

RAW = Path(__file__).resolve().parent / "raw"
RAW.mkdir(exist_ok=True)
ra, dec = 197.848188, 34.42536539
ID = "1467818890319461120"


def get(name, url, params=None, post=False, head=None):
    path = RAW / name
    meta = path.with_suffix(path.suffix + ".json")
    req = dict(url=url, params=params, post=post)
    if not path.exists() and "--fetch" in sys.argv:
        r = (
            requests.post(url, data=params, timeout=(12, 60), headers=head)
            if post
            else requests.get(url, params=params, timeout=(12, 60), headers=head)
        )
        if (
            not r.ok
            or b"<html" in r.content[:200].lower()
            or b'QUERY_STATUS" value="ERROR' in r.content[:3000]
            or r.content.startswith((b"ERROR", b"Error"))
        ):
            raise ValueError((r.status_code, r.content[:320]))
        if ".fits" in name and not r.content.startswith((b"SIMPLE", b"BZh")):
            raise ValueError(r.content[:120])
        meta.write_text(
            json.dumps(
                dict(
                    request=req,
                    utc=datetime.now(timezone.utc).isoformat(),
                    sha256=hashlib.sha256(r.content).hexdigest(),
                ),
                indent=2,
            )
            + "\n"
        )
        path.write_bytes(r.content)
    data = path.read_bytes()
    note = json.loads(meta.read_text())
    assert note["request"] == req and hashlib.sha256(data).hexdigest() == note["sha256"]
    print(name, len(data), data[:45], flush=True)
    return data


def gaia(q):
    return dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", MAXREC="2000", QUERY=q)


def datalab(sql):
    return dict(sql=sql, ofmt="csv", **{"async": "False"})


jobs = {}
ps = "https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/"
for key in ["mean", "stack", "detection"]:
    jobs[key] = (
        key + ".csv",
        ps + key + ".csv",
        dict(ra=ra, dec=dec, radius=0.00027778)
        if key != "detection"
        else dict(objID="149311978482031065"),
    )
jobs["psimages"] = (
    "psimages.txt",
    "https://ps1images.stsci.edu/cgi-bin/ps1filenames.py",
    dict(ra=ra, dec=dec, filters="gri", type="stack"),
)
esa = "https://gea.esac.esa.int/tap-server/tap/sync"
jobs["gaia"] = (
    "gaia.csv",
    esa,
    gaia("SELECT * FROM gaiadr4.gaia_source WHERE source_id=" + ID),
    True,
)
jobs["dr3"] = (
    "dr3.csv",
    esa,
    gaia(
        "SELECT * FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',197.848188,34.42536539,0.0005))"
    ),
    True,
)
jobs["simbad"] = (
    "simbad.csv",
    "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
    gaia(
        "SELECT main_id,ra,dec,otype,rvz_redshift,rvz_bibcode FROM basic WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',197.848188,34.42536539,0.012))"
    ),
)
jobs["ned"] = (
    "ned.csv",
    "https://ned.ipac.caltech.edu/tap/sync",
    gaia(
        "SELECT prefname,ra,dec,z,pretype FROM NEDTAP.objdir WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',197.848188,34.42536539,0.01))"
    ),
)
dlurl = "https://datalab.noirlab.edu/query/query"
header = {"X-DL-AuthToken": "anonymous.0.0.anon_access"}
jobs["wise"] = (
    "wise.csv",
    dlurl,
    datalab(
        "SELECT ls_id,ra,dec,type,flux_g,flux_r,flux_z,flux_w1,flux_w2,flux_ivar_w1,flux_ivar_w2,fracflux_w1,fracflux_w2 FROM ls_dr10.tractor WHERE q3c_radial_query(ra,dec,197.848188,34.42536539,0.003)"
    ),
    False,
    header,
)
jobs["dr2"] = (
    "desi2.csv",
    dlurl,
    datalab(
        "SELECT targetid,mean_fiber_ra AS ra,mean_fiber_dec AS dec,spectype,z,zerr,zwarn,zcat_primary,deltachi2 FROM desi_dr2.zpix WHERE q3c_radial_query(mean_fiber_ra,mean_fiber_dec,197.848188,34.42536539,0.001)"
    ),
    False,
    header,
)
for b in ["r", "i", "g"]:
    jobs["frame" + b] = (
        "sdss_" + b + ".fits.bz2",
        f"https://data.sdss.org/sas/dr17/eboss/photoObj/frames/301/4576/4/frame-{b}-004576-4-0519.fits.bz2",
    )


def fetch(key):
    try:
        get(*jobs[key])
    except Exception as err:
        print(key, repr(err)[:310], flush=True)


if __name__ == "__main__":
    names = [n for n in sys.argv[1:] if not n.startswith("-")] or list(jobs)
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fetch, names))
