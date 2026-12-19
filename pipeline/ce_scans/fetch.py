"""Cache and validate public Gaia DR4 data for the 61 fixed CZ15 matches."""
from pathlib import Path
import datetime, hashlib, csv, io, json, math, time, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = HERE / "raw"
OUT = HERE / "output"
ESA = "https://gea.esac.esa.int"


def sample():
    with (ROOT / "validation/output/ce_window.csv").open() as f:
        all_rows = list(csv.DictReader(f))
    rows = [r for r in all_rows if r["usable"] == "True"]
    assert (
        len(all_rows) == 122
        and len(rows) == len(set(r["source_id"] for r in rows)) == 61
    )
    assert all(
        r["study"] == "CZ15" and float(r["type"]) == 3 and r["source_id"].isdigit()
        for r in rows
    )
    return rows


def requests_for_sample(rows=None):
    if rows is None:
        rows = sample()
    for r in rows:
        s = r["source_id"]
        yield "epoch_" + s, dict(
            method="GET",
            url=ESA + "/data-server/data",
            params=dict(
                RETRIEVAL_TYPE="EPOCH_PHOTOMETRY",
                ID=s,
                RELEASE="Gaia DR4",
                FORMAT="csv",
            ),
        )
    for k in range(0, len(rows), 6):
        chunk = rows[k : k + 6]
        for j in [1, 2]:
            clauses = []
            for row in chunk:
                ra, dec = float(row["gaia_ra"]), float(row["gaia_dec"])
                w = 0.625 / math.cos(math.radians(abs(dec) + 0.625))
                clauses.append(
                    f"(ra_fov{j} BETWEEN {ra-w:.8f} AND {ra+w:.8f} AND dec_fov{j} BETWEEN {dec-.625:.8f} AND {dec+.625:.8f})"
                )
            cols = ",".join(
                c + str(j) for c in ["bjd_fov", "ra_fov", "dec_fov", "scan_angle_fov"]
            )
            sql = f"SELECT {cols} FROM gaiadr4.commanded_scan_law WHERE " + " OR ".join(
                clauses
            )
            yield f"scan_{k//6:02d}_{j}", dict(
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


def checked(name, req, online=False, raw_dir=RAW):
    path = raw_dir / (name + ".csv")
    meta = raw_dir / (name + ".json")
    if path.is_file() and meta.is_file():
        m = json.loads(meta.read_text())
        assert (
            m["request"] == req
            and m["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        ), name
        return m["rows"]
    if not online:
        raise FileNotFoundError(path)
    for attempt in range(4):
        try:
            kwargs = {"params" if req["method"] == "GET" else "data": req["params"]}
            r = requests.request(req["method"], req["url"], timeout=(20, 95), **kwargs)
            r.raise_for_status()
            raw = r.content
            lines = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
            if name.startswith("epoch"):
                assert {"source_id", "transit_id", "g_obs_time", "g_mag"}.issubset(
                    lines.fieldnames
                ), raw[:140]
                ids = [x["source_id"] for x in lines]
                assert set(ids) == {req["params"]["ID"]}, name
                n = len(ids)
            else:
                assert lines.fieldnames[0] == "bjd_fov" + name[-1], raw[:140]
                n = sum(1 for x in lines)
                assert 0 < n < int(req["params"]["MAXREC"])
            m = dict(
                request=req,
                utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                sha256=hashlib.sha256(raw).hexdigest(),
                rows=n,
            )
            path.write_bytes(raw)
            meta.write_text(json.dumps(m, indent=2) + "\n")
            return n
        except Exception as err:
            print(name, "try", attempt + 1, str(err)[:160], flush=True)
            if attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))


if __name__ == "__main__":
    jobs = list(requests_for_sample())
    jobs = jobs[61:] + jobs[:61]
    errors = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {
            pool.submit(checked, key, req, "--fetch" in sys.argv): key
            for key, req in jobs
        }
        for i, f in enumerate(as_completed(futures)):
            if f.exception():
                errors.append((futures[f], str(f.exception())[:145]))
            if (i + 1) % 10 == 0:
                print(
                    i + 1,
                    "of",
                    len(futures),
                    "checked,",
                    len(errors),
                    "errors",
                    flush=True,
                )
    if errors:
        raise RuntimeError(errors)
    print("Verified all", len(jobs), "responses")
