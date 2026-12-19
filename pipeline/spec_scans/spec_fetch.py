"""Retrieve the previous SDSS controls by Gaia ID and field. Offline by default."""
from pathlib import Path
import sys, csv, json, io, hashlib, datetime, math, time, zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW, OUT = HERE / "raw", HERE / "output"
sys.path.insert(0, str(ROOT / "ce_scans"))
from fetch import ESA, checked


def sample():
    with (ROOT / "validation/output/star_quasar.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["kept"] == "True"]
    assert (
        len(rows)
        == len({r["source_id"] for r in rows})
        == len({r["specObjID"] for r in rows})
        == 316
    )
    assert (
        sum(r["class"] == "STAR" for r in rows) == 7
        and sum(r["class"] == "QSO" for r in rows) == 309
    )
    for r in rows:
        assert (
            r["source_id"].isdigit() and r["usable"] == "True" and r["zWarning"] == "0"
        )
        assert float(r["pm_sig"]) < 5 and abs(float(r["plx_sig"])) < 5
        assert r["unique"] == "True" and float(r["phot_g_mean_mag"]) <= 20.5
    return sorted(
        rows, key=lambda r: (r["class"] != "STAR", r["field"], r["source_id"])
    )


def plans(rows):
    for field in sorted({r["field"] for r in rows}):
        batch = [r for r in rows if r["field"] == field]
        a = [float(r["gaia_ra"]) for r in batch]
        b = [float(r["gaia_dec"]) for r in batch]
        width = 0.625 / math.cos(math.radians(max(map(abs, b)) + 0.625))
        assert min(a) > width and max(a) < 360 - width
        for j in [1, 2]:
            cols = ",".join(
                c + str(j) for c in ["bjd_fov", "ra_fov", "dec_fov", "scan_angle_fov"]
            )
            sql = f"SELECT {cols} FROM gaiadr4.commanded_scan_law WHERE ra_fov{j} BETWEEN {min(a)-width:.8f} AND {max(a)+width:.8f} AND dec_fov{j} BETWEEN {min(b)-.625:.8f} AND {max(b)+.625:.8f}"
            yield f"scan_{field}_{j}", dict(
                method="POST",
                url=ESA + "/tap-server/tap/sync",
                params=dict(
                    REQUEST="doQuery",
                    LANG="ADQL",
                    FORMAT="csv",
                    MAXREC="100000",
                    QUERY=sql,
                ),
            )
    size = 10 if rows[0]["field"].startswith("V") else 40
    for i in range(0, len(rows), size):
        ids = ",".join(r["source_id"] for r in rows[i : i + size])
        yield f"batch_{i//size:02d}", dict(
            method="GET",
            url=ESA + "/data-server/data",
            params=dict(
                RETRIEVAL_TYPE="EPOCH_PHOTOMETRY",
                ID=ids,
                RELEASE="Gaia DR4",
                FORMAT="csv",
            ),
        )


def validate(payload, sid):
    t = csv.DictReader(io.StringIO(payload.decode("utf-8-sig")))
    assert {"source_id", "transit_id", "g_obs_time", "g_mag"}.issubset(t.fieldnames)
    ids = [r["source_id"] for r in t]
    assert set(ids) == {sid}, sid
    return dict(sha256=hashlib.sha256(payload).hexdigest(), rows=len(ids))


def download(name, req, online, raw):
    if name.startswith("scan_"):
        return checked(name, req, online, raw)
    metadata = raw / (name + ".json")
    ids = req["params"]["ID"].split(",")
    if metadata.exists():
        meta = json.loads(metadata.read_text())
        assert meta["request"] == req
        for sid in ids:
            assert (
                validate((raw / f"epoch_{sid}.csv").read_bytes(), sid)
                == meta["files"][sid]
            )
        return len(ids)
    if not online:
        raise FileNotFoundError(metadata)
    for attempt in range(4):
        try:
            r = requests.get(req["url"], params=req["params"], timeout=(20, 160))
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                assert z.testzip() is None
                data = {
                    sid: z.read(f"EPOCH_PHOTOMETRY_Gaia_DR4_{sid}.csv") for sid in ids
                }
            stats = {sid: validate(b, sid) for sid, b in data.items()}
            meta = dict(
                request=req,
                utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                response_sha256=hashlib.sha256(r.content).hexdigest(),
                files=stats,
            )
            for sid, payload in data.items():
                (raw / f"epoch_{sid}.csv").write_bytes(payload)
            metadata.write_text(json.dumps(meta, indent=2) + "\n")
            return len(ids)
        except Exception as e:
            print(name, "attempt", attempt + 1, str(e)[:180], flush=True)
            if attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))


def check_all(rows, raw=RAW, online=False, only_scans=False, workers=3):
    raw.mkdir(exist_ok=True, parents=True)
    jobs = [(k, v) for k, v in plans(rows) if not only_scans or k.startswith("scan_")]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(download, k, v, online, raw): k for k, v in jobs}
        for f in as_completed(futures):
            print(futures[f], f.result(), flush=True)
    print(
        "Validated",
        len(jobs),
        "responses for",
        len(rows),
        "distinct sources.",
        flush=True,
    )


if __name__ == "__main__":
    check_all(sample(), online="--fetch" in sys.argv)
