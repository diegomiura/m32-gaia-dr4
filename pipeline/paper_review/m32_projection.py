"""Project the M32 model to each host and the original Coma redshift grid.

Reconstruct the illustrative two-component model from Graham (2002).
Use the angular scales and distance moduli of the actual hosts, with no extinction,
K correction, seeing or host background in the prediction. The separate 5 kpc
offset illustrates the projected M31–M32 separation (Dierickx et al. 2014).
The inner counts describe recorded SDSS point sources before and after requiring
clean photometry and the search colors. They do not measure completeness.
"""
import csv
import math
from pathlib import Path
from scipy.special import gammainc, gammaincinv
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper_review/output"


def model():
    # Two circular components extrapolated to infinite radius. Graham (2002),
    # doi:10.1086/340274. The constant color term is our approximation.
    n, bulge_re, scale_length = 1.5, 100.0, 500.0
    ratio = 10**0.22  # bulge luminosity divided by outer luminosity
    b = gammaincinv(2 * n, 0.5)

    def enclosed(radius):
        bulge = gammainc(2 * n, b * (radius / bulge_re)**(1 / n))
        outer = gammainc(2, radius / scale_length)
        return (ratio * bulge + outer) / (ratio + 1)

    re_pc = brentq(lambda r: enclosed(r) - 0.5, 0, 100 * scale_length)
    mr = -16.34 - 2.5 * math.log10(1 + 1 / ratio) + 0.20
    return re_pc, mr


def save(name, data):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)


def rows(path):
    with (ROOT / path).open(newline="") as f:
        yield from csv.DictReader(line for line in f if not line.startswith("#"))


def separation_kpc(host, source):
    ra, dec, ra2, dec2 = (
        math.radians(float(row[key])) for row in (host, source) for key in ("ra", "dec")
    )
    hav = (math.sin((dec2 - dec) / 2) ** 2
           + math.cos(dec) * math.cos(dec2) * math.sin((ra2 - ra) / 2) ** 2)
    return 3600 * math.degrees(2 * math.asin(math.sqrt(hav))) * float(host["scale"])


def main():
    re_pc, mr = model()
    grid = {}
    for obj in rows("pilot/output/projections.csv"):
        z = float(obj["z"])
        da, dl = float(obj["DA_Mpc"]), float(obj["DL_Mpc"])
        grid[z] = dict(z=z, DA_Mpc=da, DL_Mpc=dl,
                       model_2Re_arcsec=round(math.degrees(2 * re_pc / (da * 1e6)) * 3600, 6),
                       model_r_total=round(mr + 5 * math.log10(dl) + 25, 6))
    assert len(grid) == 91
    save("m32_grid.csv", [grid[z] for z in sorted(grid)])
    hosts = {h["field"]: h for h in rows("extension/output/hosts_26.csv")}
    assert len(hosts) == 26
    results = {}
    for field, h in hosts.items():
        scale = float(h["scale"])  # kpc per arcsec
        results[field] = dict(
            field=field, z=h["z"], DA_Mpc=h["DA_Mpc"], model_Re_pc=round(re_pc, 3),
            model_Mr=round(mr, 4), model_2Re_arcsec=round(2 * re_pc / (1000 * scale), 5),
            model_r_total=round(mr + float(h["DM"]), 4),
            offset_5kpc_arcsec=round(5 / scale, 4), host_R90_kpc=h["R90_kpc"],
            sdss_points_lt10kpc=0, clean_lt10kpc=0, clean_in_color_box_lt10kpc=0,
        )
    for cohort in ("pilot", "extension"):
        for obj in rows(f"{cohort}/raw/stars.csv"):
            field = obj["hostfield"]
            if separation_kpc(hosts[field], obj) >= 10:
                continue
            record = results[field]
            record["sdss_points_lt10kpc"] += 1
            if obj["clean"] != "1":
                continue
            record["clean_lt10kpc"] += 1
            g, r, i = (float(obj["psfMag_" + b]) - float(obj["extinction_" + b]) for b in "gri")
            if 0.45 <= g - r <= 1.10 and 0.10 <= r - i <= 0.60:
                record["clean_in_color_box_lt10kpc"] += 1
    save("m32_projection.csv", list(results.values()))
    print("Projected model: Re = %.3f pc, Mr = %.4f" % (re_pc, mr))
    for key in ("model_2Re_arcsec", "model_r_total", "offset_5kpc_arcsec", "host_R90_kpc"):
        vals = [float(x[key]) for x in results.values()]
        print(key, min(vals), max(vals))
    for key in ("sdss_points_lt10kpc", "clean_lt10kpc", "clean_in_color_box_lt10kpc"):
        print(key, sum(x[key] for x in results.values()))


if __name__ == "__main__":
    main()
