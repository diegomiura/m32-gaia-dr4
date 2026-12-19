"""Reconstruct the additional figures quoted in Sections 2, 4 and 6 from archived tables."""
import csv
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(name, rows, reference):
    # Use the original precision even though Table 5 prints rounded values.
    spans = [float(row["amplitude"]) >= float(reference["amplitude"]) for row in rows]
    fits = [float(row["R2"]) >= float(reference["R2"]) for row in rows]
    both = sum(x and y for x, y in zip(spans, fits, strict=True))
    prediction = sum(float(row["cv"]) > 0 for row in rows)
    result = [len(rows), sum(spans), sum(fits), both, prediction]
    print(name, *result, sep="\t")
    return result


def main():
    grid = {float(row["z"]): row for row in read("pilot/output/distance.csv")}
    assert [(int(grid[z]["small"]), int(grid[z]["bright"])) for z in (0.02, 0.06)] == [(4, 13), (13, 7)]
    for cut, limits in [("overlap", (8, 11)), ("strict", (2, 3))]:
        counts = [int(row[cut]) for z, row in grid.items() if 0.03 <= z <= 0.05]
        assert len(counts) == 21 and (min(counts), max(counts)) == limits

    optical = [r for r in read("extension/output/field_audit_26.csv")
               if r["region"] == "host" and r["baseline"] == "True"]
    widths = [float(r["psfWidth_r"]) for r in optical]
    usable = [r for r in optical if r["astrometry_pass"] == "True"]
    faint = [r for r in optical if float(r["phot_g_mean_mag"]) > 20.5]
    assert (len(optical), len(usable), len(faint)) == (114, 95, 19)
    assert all(r not in usable for r in faint)
    assert [round(f(widths), 2) for f in (min, median, max)] == [1.08, 1.35, 1.68]
    assert round(min(float(r["pm_sig"]) for r in usable), 2) == 17.81
    assert sum(float(r["plx_sig"]) >= 5 for r in usable) == 33
    print("Checked Coma projections, SDSS image widths, and astrometric cuts.")

    target, = read("ce_scans/output/target.csv")
    assert target["source_id"] == "1467818890319461120"
    assert [round(float(target[k]), 3) for k in ("amplitude", "R2", "drop_group_min", "drop_group_max")] == [
        0.283, 0.764, 0.278, 0.289]
    galaxies = read("ce_scans/output/published_scans.csv")
    rejected = read("pm_scans/output/rejected_scans.csv")
    spectra = read("spec_scans/output/spectroscopic_scans.csv")
    assert {r["source_id"] for r in rejected} == {r["source_id"] for r in usable}
    ids = [r["source_id"] for r in galaxies + rejected + spectra]
    assert len(set(ids)) == len(ids) == 765 and target["source_id"] not in ids
    print("Sample\tN\tRange\tR2\tBoth\tImproved")
    assert summarize("Published cEs", galaxies, target) == [61, 38, 29, 27, 56]
    assert summarize("Rejected for motion", rejected, target) == [95, 0, 0, 0, 21]
    for label, expected, n_optical in [("STAR", [9, 0, 0, 0, 1], 1), ("QSO", [600, 64, 0, 0, 144], 29)]:
        sample = [r for r in spectra if r["class"] == label]
        assert summarize(label, sample, target) == expected
        assert sum(r["point_photometry_color"] == "True" for r in sample) == n_optical


if __name__ == "__main__":
    main()
