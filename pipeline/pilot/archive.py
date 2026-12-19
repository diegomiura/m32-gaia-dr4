"""Public catalog queries, stored verbatim with checksums. No account required."""
import hashlib, io, json, os, time
from datetime import datetime, timezone
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import requests
from astropy.table import Table
from astropy.coordinates import SkyCoord
from astropy.cosmology import FlatLambdaCDM

BASE = Path(__file__).resolve().parent
RAW, OUT, REFS = BASE / "raw", BASE / "output", BASE / "raw/reference"
COS = FlatLambdaCDM(H0=70, Om0=0.3)
SDSS = "https://skyserver.sdss.org/dr18/SkyServerWS/SearchTools/SqlSearch"
GAIA = "https://gea.esac.esa.int/tap-server/tap/sync"
COLS = """source_id,ra,dec,ref_epoch,phot_g_mean_mag,bp_rp,astrometry_origin,
unreliable_astrometry,unreliable_g_photometry,astrometric_params,parallax,parallax_error,
tentative_parallax_bias,pmra,pmdec,pmra_error,pmdec_error,pmra_pmdec_corr,
ipd_frac_high_gof,ipd_frac_multi_peak,ruwe,blended"""
for folder in (RAW, OUT):
    folder.mkdir(exist_ok=True)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def reference(file):
    path = REFS / file
    meta = Path(str(path) + (".provenance.json" if file.endswith(".tsv") else ".json"))
    if digest(path.read_bytes()) != json.loads(meta.read_text())["sha256"]:
        raise ValueError("Input checksum mismatch: " + file)
    return path


def vot(data):
    status = [e.get("value") for e in ET.fromstring(data).iter() if e.get("name") == "QUERY_STATUS"]
    if not status or set(status) != {"OK"}:
        raise ValueError(data[:700])
    d = Table.read(io.BytesIO(data), format="votable").to_pandas()
    d.columns = d.columns.str.lower()
    d["source_id"] = d.source_id.astype(str)
    return d


def parse(data, fmt):
    if fmt == "vot":
        return vot(data)
    if fmt == "txt":
        if not data.startswith(b"targetid,"):
            raise ValueError(data[:400])
        return pd.read_csv(io.BytesIO(data), dtype={"targetid": str})
    if fmt == "jpg":
        if data[:2] != b"\xff\xd8" or not data.endswith(b"\xff\xd9"):
            raise ValueError(data[:300])
        return data
    if not data.lstrip().startswith(b"#Table1") or b"#Table2" in data:
        raise ValueError(data[:650])
    frame = pd.read_csv(
        io.BytesIO(data), comment="#", dtype={"objID": str, "specObjID": str, "bestObjID": str}
    )
    if len(frame) >= 500000:
        raise ValueError("Check for a truncated SQL result")
    return frame


def fetch(key, url, params, fmt="csv"):
    path = RAW / (key + "." + fmt)
    manifest = RAW / (key + ".json")
    query = {"url": url, "params": params}
    if path.exists() and manifest.exists():
        meta = json.loads(manifest.read_text())
        if meta["request"] != query or digest(path.read_bytes()) != meta["sha256"]:
            raise ValueError("Cached request or checksum changed: " + key)
        return parse(path.read_bytes(), fmt)
    if os.getenv("PILOT_ONLINE") != "1":
        raise FileNotFoundError(f"{key}: set PILOT_ONLINE=1 to fetch public data")
    for attempt in range(3):
        try:
            print("Fetching", key, flush=True)
            r = (
                requests.post(url, data=params, timeout=120)
                if url == GAIA
                else requests.get(
                    url,
                    params=params,
                    timeout=60,
                    headers={"X-DL-AuthToken": "anonymous.0.0.anon_access"} if fmt == "txt" else {},
                )
            )
            if r.status_code == 500 and b"Invalid column name" in r.content:
                raise KeyError(r.content[:400])
            if not r.ok:
                raise ValueError((r.status_code, r.content[:600]))
            result = parse(r.content, fmt)
            path.write_bytes(r.content)
            manifest.write_text(
                json.dumps(
                    {
                        "request": query,
                        "sha256": digest(r.content),
                        "utc": datetime.now(timezone.utc).isoformat(),
                    },
                    indent=2,
                )
                + "\n"
            )
            print(key, len(result), flush=True)
            return result
        except Exception as exc:
            print(key, str(exc)[:600], flush=True)
            if attempt == 2 or isinstance(exc, KeyError):
                raise
            time.sleep(3 * (attempt + 1))


def sql(key, q):
    return fetch(key, SDSS, dict(cmd=q, format="csv"))


def gaia(key, condition):
    q = f"SELECT {COLS} FROM gaiadr4.gaia_source AS g WHERE " + condition
    return fetch(
        key,
        GAIA,
        dict(LANG="ADQL", REQUEST="doQuery", FORMAT="votable", MAXREC="100000", QUERY=q),
        "vot",
    )


def cones(d, radius):
    return " OR\n".join(
        f"1=CONTAINS(POINT('ICRS',g.ra,g.dec),CIRCLE('ICRS',{r.ra:.8f},{r.dec:.8f},{radius/3600:.10f}))"
        for r in d.itertuples()
    )


def coords(d):
    return SkyCoord(d.ra.to_numpy(), d.dec.to_numpy(), unit="deg")


def known():
    path = reference("ce2015_vizier.tsv")
    tab = pd.read_csv(path, comment="#", sep="\t", dtype=str).iloc[2:].reset_index(drop=True)
    assert len(tab) == 195 and tab.objId.nunique() == 195
    cz = pd.DataFrame(
        dict(
            name=tab.SimbadName.str.strip(),
            ra=tab.RAJ2000.astype(float),
            dec=tab.DEJ2000.astype(float),
            z=tab.z.astype(float),
            ref="CZ15",
            published_id=tab.objId.str.strip(),
            Mg=pd.to_numeric(tab.gmag, errors="coerce")
            - pd.to_numeric(tab.rmag, errors="coerce")
            + tab.rMAG.astype(float),
            Mr=tab.rMAG.astype(float),
            DA_Mpc=COS.angular_diameter_distance(tab.z.astype(float).values).value,
        )
    )
    coma = pd.read_csv(BASE / "coma.csv").assign(ref="Coma", DA_Mpc=101.0)
    ref = pd.concat([cz, coma], ignore_index=True)
    ref.index.name = "row_id"
    return ref


def sdss_controls():
    data = [
        pd.read_csv(reference(f"blind/phot{i}.csv"), comment="#", dtype={"objID": str}).query(
            "row_id < 195"
        )
        for i in range(0, 195, 30)
    ]
    points = ",".join(f"({r.Index},{r.ra:.8f}E0,{r.dec:.8f}E0)" for r in known().iloc[195:].itertuples())
    data.append(
        sql(
            "coma",
            f"""SELECT q.row_id,p.objID,p.ra,p.dec,p.type,p.clean,p.psfMag_r,p.modelMag_r,p.fiber2Mag_r,p.fiberMag_r,p.extinction_r,p.petroR50_r,p.petroMag_r,p.modelMag_g,p.modelMag_i
FROM (VALUES {points}) AS q(row_id,myra,mydec) CROSS APPLY dbo.fGetNearbyObjEq(q.myra,q.mydec,0.05) n JOIN PhotoObj p ON n.objID=p.objID WHERE p.mode=1""",
        )
    )
    return pd.concat(data, ignore_index=True)


def gaia_controls():
    refs = known()
    d = pd.concat(
        [gaia(f"known{i}", cones(refs.iloc[i : i + 55], 4)) for i in range(0, len(refs), 55)],
        ignore_index=True,
    )
    return d.drop_duplicates("source_id").reset_index(drop=True)


def spectra():
    """Independent SDSS spectra and their cached DR4 neighborhoods for star and QSO checks."""
    fields = ["NGC2608", "NGC4799", "NGC6181"]
    spec = pd.concat(
        [
            pd.read_csv(reference(f"window/{h}_spec.csv"), comment="#", dtype={"specObjID": str})
            for h in fields
        ],
        ignore_index=True,
    )
    hits = pd.concat(
        [
            vot(reference("window/" + f.name).read_bytes())
            for f in sorted((REFS / "window").glob("specNGC*.vot"))
        ],
        ignore_index=True,
    ).drop_duplicates("source_id")
    idx, sep, _ = coords(spec).match_to_catalog_sky(coords(hits))
    spec["sep"] = sep.arcsec
    spec["source_id"] = hits.source_id.to_numpy()[idx]
    return spec[spec.sep <= 1].drop_duplicates("source_id", keep=False)


def gaia_spectra():
    ids = sorted(spectra().source_id)
    d = pd.concat(
        [
            gaia(f"spec{i}", "g.source_id IN (" + ",".join(ids[i : i + 300]) + ")")
            for i in range(0, len(ids), 300)
        ],
        ignore_index=True,
    )
    assert set(d.source_id) == set(ids)
    return (
        spectra()
        .rename(columns={"ra": "spec_ra", "dec": "spec_dec"})
        .merge(d, on="source_id", validate="1:1")
    )
