"""Offline host eligibility and field geometry only. No new source search."""
from pathlib import Path
import itertools
import json
import sys

import numpy as np
import pandas as pd
import astropy.units as u

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "pilot"))
from archive import RAW, OUT, COS, parse, digest, coords
from fields import R1, R2, C1, C2, Z1, Z2

raw = (RAW / "luminous.csv").read_bytes()
assert digest(raw) == json.loads((RAW / "luminous.json").read_text())["sha256"]
parent = parse(raw, "csv")
# Same derived quantities, sorting and spacing as pilot/fields.py, without truncation.
parent["kpc_per_arcsec"] = COS.angular_diameter_distance(parent.z.to_numpy()).value * 1000 / 206264.806247
parent["Mr_proxy"] = parent.petroMag_r - parent.extinction_r - COS.distmod(parent.z.to_numpy()).value
parent["gr0"] = parent.modelMag_g - parent.extinction_g - parent.modelMag_r + parent.extinction_r
parent["R90_kpc"] = parent.kpc_per_arcsec * parent.petroR90_r
pool = parent[(parent.Mr_proxy <= -22.5) & parent.gr0.between(0.65, 1.10) & (parent.R90_kpc <= R1)]
pool = pool.sort_values(["Mr_proxy", "objID"]).drop_duplicates("objID")
pool["bin"] = pd.cut(pool.z, np.linspace(Z1, Z2, 5), labels=False, include_lowest=True)
pool["rank_in_bin"] = pool.groupby("bin").cumcount()
chosen = []
for i in pool.sort_values(["rank_in_bin", "bin"]).index:
    if chosen and coords(pool.loc[[i]]).separation(coords(pool.loc[chosen])).deg.min() < 0.4:
        continue
    chosen.append(i)
h = pool.loc[chosen].reset_index(drop=True)
pilot = pd.read_csv(OUT / "hosts.csv", dtype=str)
n = len(pilot)
assert h.objID.iloc[:n].tolist() == pilot.objID.tolist()
assert h.specObjID.iloc[:n].tolist() == pilot.specObjID.tolist()

# Include the 65 arcsec padding used in the original field queries.
h["proposed_field"] = np.arange(1, len(h) + 1)
h["query_radius_deg"] = (C2 / h.kpc_per_arcsec + 65) / 3600
h["search_area_deg2_before_mask"] = np.pi * (R2**2 - R1**2) / (3600 * h.kpc_per_arcsec)**2
sky = coords(h)
sep = sky[:, None].separation(sky[None, :]).deg
np.fill_diagonal(sep, np.inf)
r = h.query_radius_deg.to_numpy()
assert (sep > r[:, None] + r[None, :]).all()
h["nearest_other_host_deg"] = sep.min(axis=1)
centers = pd.concat([pd.read_csv(ROOT / "validation/rey21.csv")[["ra", "dec"]],
                     pd.DataFrame(itertools.product([135,175,215,245],[22,42]), columns=["ra","dec"])])
h["nearest_validation_center_deg"] = sky.match_to_catalog_sky(coords(centers))[1].deg
assert (h.nearest_validation_center_deg > r + 0.5).all()

# Flag only previous comparison objects inside the two actual annuli, not the buffer.
controls = pd.read_csv(ROOT / "validation/output/galaxies.csv", usecols=["ra","dec","type"])
i, j, dist, _ = coords(controls).search_around_sky(sky, max(r) * u.deg)
radius = dist.arcsec * h.kpc_per_arcsec.to_numpy()[i]
inside = ((radius >= R1) & (radius <= R2)) | ((radius >= C1) & (radius <= C2))
h["previous_galaxy_controls_in_annuli"] = np.bincount(i[inside], minlength=len(h))
extra = h.iloc[n:].copy()
cols = ["proposed_field","objID","specObjID","ra","dec","z","Mr_proxy","gr0","R90_kpc",
        "query_radius_deg","nearest_other_host_deg","nearest_validation_center_deg",
        "search_area_deg2_before_mask","previous_galaxy_controls_in_annuli"]
extra[cols].to_csv(HERE / "additional_hosts.csv", index=False, float_format="%.12g")
print(f"{len(parent)} spectra, {len(pool)} eligible hosts, {len(h)} after spacing, {len(extra)} additional.")
print("Pilot and additional geometric search areas (deg²):", h.iloc[:n].search_area_deg2_before_mask.sum(),
      extra.search_area_deg2_before_mask.sum())
print("Median z and Mr by sample:")
print(h.groupby(h.index < n)[["z","Mr_proxy"]].median())
print("Previous galaxy controls in new annuli:", int(sum(inside & (i >= n))),
      "SDSS types:", controls.type.to_numpy()[j[inside & (i >= n)]])
