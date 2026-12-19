"""Cache the same Gaia DR4 data products as in the CZ15 comparison, by Gaia ID."""
import csv
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW, OUT = HERE / "raw", HERE / "output"
sys.path.insert(0, str(ROOT / "ce_scans"))
from fetch import requests_for_sample, checked


def sample():
    with (ROOT / "extension/output/field_audit_26.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["region"] == "host" and r["astrometry_pass"] == "True"
        ]
    assert (
        len(rows)
        == len(set(r["source_id"] for r in rows))
        == len(set(r["objID"] for r in rows))
        == 95
    )
    assert len({r["hostfield"] for r in rows}) == 26
    for r in rows:
        assert r["source_id"].isdigit() and 25 <= float(r["R_kpc"]) <= 150
        assert (
            float(r["pm_sig"]) >= 5
            and r["gaia_pass"] == "False"
            and r["baseline"] == "True"
        )
        assert r["unique"] == "True" and float(r["phot_g_mean_mag"]) <= 20.5
    return rows


def verify_cache(online=False):
    RAW.mkdir(exist_ok=True)
    rows = sample()
    jobs = list(requests_for_sample(rows))
    # Get re-usable pointing tables first, keeping requests small.
    jobs = jobs[len(rows) :] + jobs[: len(rows)]
    errors = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {
            pool.submit(checked, key, req, online, RAW): key for key, req in jobs
        }
        for i, f in enumerate(as_completed(futures), 1):
            if f.exception():
                errors.append((futures[f], str(f.exception())[:160]))
            if i % 10 == 0:
                print(i, "of", len(jobs), "checked,", len(errors), "errors", flush=True)
    if errors:
        raise RuntimeError(errors)
    print(
        "Verified",
        len(jobs),
        "responses for",
        len(rows),
        "distinct sources.",
        flush=True,
    )


if __name__ == "__main__":
    verify_cache("--fetch" in sys.argv)
