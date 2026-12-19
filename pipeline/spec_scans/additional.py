"""Separate, previously observed comparison in the Appendix C fields."""
import csv, sys
from spec_fetch import ROOT, RAW, check_all, sample


def additional():
    with (ROOT / "validation/output/validation_full.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["class"] in ("STAR", "QSO") and r["kept"] == "True"
        ]
    original = sample()
    assert len(rows) == 293 and sum(r["class"] == "STAR" for r in rows) == 2
    for k in ["specObjID", "source_id"]:
        assert len({r[k] for r in original + rows}) == len(original + rows)
    assert len({r["field"] for r in rows}) == 12
    for r in rows:
        assert (
            r["source_id"].isdigit() and r["usable"] == "True" and r["zWarning"] == "0"
        )
        assert float(r["pm_sig"]) < 5 and abs(float(r["plx_sig"])) < 5
        assert r["unique"] == "True" and float(r["phot_g_mean_mag"]) <= 20.5
    return sorted(
        rows, key=lambda r: (r["class"] != "STAR", r["field"], r["source_id"])
    )


if __name__ == "__main__":
    check_all(
        additional(),
        RAW / "appendix",
        online="--fetch" in sys.argv,
        only_scans="--scans" in sys.argv,
        workers=3,
    )
