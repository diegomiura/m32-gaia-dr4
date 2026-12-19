"""Render the three AASTeX table bodies from analysis products and test each cell."""
from pathlib import Path
import re

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "quality_search/output"


def selection():
    labels = [
        r"Primary SDSS point source, $0\leq r\leq22.5$",
        "Inside imaging frames and outside bright-star masks",
        "Clean photometry and precise $g,r,i$",
        "Colors and inferred luminosity consistent with the search",
        "Unique Gaia counterpart",
        "Reliable Gaia photometry and usable astrometry",
        r"$S_\mu<5$ and $|S_\pi|<5$",
        "No known cE or conflicting SDSS spectrum",
    ]
    counts = pd.read_csv(OUT / "selection.csv")
    for label, row in zip(labels, counts.itertuples(), strict=True):
        yield [label, f"{row.remaining:,}", str(row.observed_r_lt_21), str(row.observed_r_21_to_22p5)]


def pm(value, error, decimals):
    return rf"${value:.{decimals}f}\pm{error:.{decimals}f}$"


def properties(r):
    units = r" ($\mathrm{mas\,yr^{-1}}$)"
    return {
        "Host SDSS object ID": r.host_objID,
        "Host redshift": f"{r.host_z:.5f}",
        "Candidate SDSS object ID": r.objID,
        "Candidate Gaia DR4 source ID": r.source_id,
        "Candidate SDSS position (ICRS, deg)": rf"${r.ra:.6f},\ {r.dec:+.6f}$",
        "SDSS--Gaia offset (arcsec)": f"{r.gaia_sep_as:.3f}",
        "Separation from host (kpc)": f"{r.R_kpc:.2f}",
        "Inferred $M_r$ (mag)": f"${r.Mr_if_host:.2f}$",
        "Corrected PSF $r$ (mag)": pm(r.r0, r.r_err, 3),
        "Corrected $g-r$ (mag)": pm(r.gr, r.gr_err, 3),
        "Corrected $r-i$ (mag)": pm(r.ri, r.ri_err, 3),
        "Mean Gaia $G$ (mag)": pm(r.phot_g_mean_mag, r.G_err_formal, 3),
        r"$\mu_{\alpha *}$" + units: pm(r.pmra, r.pmra_error, 2),
        r"$\mu_\delta$" + units: pm(r.pmdec, r.pmdec_error, 2),
        "Bias-corrected parallax (mas)": pm(r.corrected_parallax, r.parallax_error, 2),
        r"$S_\mu$, $S_\pi$": rf"{r.pm_sig:.2f},\ {r.plx_sig:.2f}",
    }


def candidates():
    ids = {"source_id": str, "objID": str, "host_objID": str}
    rows = pd.read_csv(OUT / "candidates.csv", dtype=ids).set_index("hostfield")
    first, second = (properties(rows.loc[k]) for k in (19, 3))
    for key in first:
        yield [key, first[key], second[key]]


def comparisons():
    rows = pd.read_csv(OUT / "comparison.csv")
    main = rows[rows.magnitude.eq("all") & rows.method.eq("all G")].set_index(["sample", "benchmark"])
    for code, name in [
        ("CZ15", "Published cEs"), ("host", "Rejected for proper motion"),
        ("STAR", "Spectroscopic stars"), ("QSO", "Spectroscopic quasars"),
    ]:
        a, b = (main.loc[(code, field)] for field in ("field19", "field3"))
        assert a.n_fit == b.n_fit
        yield [name, str(a.n_fit), str(a.both_ge), str(b.both_ge)]


def main():
    tables = re.findall(r"\\startdata\s*(.*?)\s*\\enddata", (ROOT / "tables.tex").read_text(), re.S)
    for i, (make, reference) in enumerate(zip((selection, candidates, comparisons), tables, strict=True), 1):
        rows = list(make())
        expected = [[cell.strip() for cell in line.split("&")] for line in reference.split(r"\\")]
        for generated, target in zip(rows, expected, strict=True):
            assert generated == target, (i, generated, target)
        body = (" " + r"\\" + "\n").join("  " + " & ".join(row) for row in rows)
        (ROOT / f"table{i}.tex").write_text("\\startdata\n" + body + "\n\\enddata\n")
        print(f"Table {i}: all {len(rows)} rows reproduced.")


if __name__ == "__main__":
    main()
