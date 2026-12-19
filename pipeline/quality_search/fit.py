"""Fit every additional source and combine identical per-source reductions."""
from retrieve import (
    ROOT,
    HERE,
    RAW,
    OUT,
    gaia,
    read,
    additions,
    optical,
    optical_photometry,
)
from select_samples import save
from scan150 import propagated_check, counts
from analyze import analyze, match, read_scans, reference
from audit import verify_matches
import numpy as np
import pandas as pd


def new_fits(sample):
    gaia()
    rows = additions()
    assert set(
        sample.query('above_old_limit and population != "candidate"').source_id
    ) == set(rows.source_id)
    frames = []
    fits = []
    scans = []
    for i, r in enumerate(rows.itertuples()):
        if i % 6 == 0:
            tab = read_scans([RAW / f"scan_{i//6:02d}_{j}.csv" for j in [1, 2]])
            scans.append(tab)
        v = match(
            RAW / f"epoch_{r.source_id}.csv", tab, r.source_id, r.gaia_ra, r.gaia_dec
        )
        fits.append(dict(source_id=r.source_id, **analyze(v)))
        frames.append(v)
    added = pd.DataFrame(fits)
    visits = pd.concat(frames, ignore_index=True)
    d = added.merge(sample, on="source_id", validate="one_to_one")
    assert len(d) == 124 and d.status.eq("ok").all()
    verify_matches(HERE, d, visits, raw_dir=RAW)
    propagated_check(d, visits, pd.concat(scans, ignore_index=True), raw=RAW)
    print(d.groupby("population")[["n", "n_raw", "groups", "shared_rows"]].sum())
    print(visits.reason.value_counts())
    print(
        d.groupby("population")[
            ["amplitude", "R2", "cv", "max_dt_s", "max_sep_deg"]
        ].max()
    )
    save(d, "new_fits")
    save(visits, "new_transits")
    return added


def images(sample):
    # Primary photometry for the same spectroscopic IDs, including prior controls.
    a = optical()
    a = a.merge(
        additions().query('cohort == "three"')[["specObjID", "class", "source_id"]],
        on=["specObjID", "class"],
        validate="one_to_one",
    )
    b = read("validation/output/validation_full")
    ids = set(additions().query('cohort=="twelve"').specObjID)
    b = b[b.specObjID.isin(ids)].copy()
    assert set(b.specObjID) == ids
    b["bestObjID"] = b.objID
    b["mode"] = 1
    old = read("spec_scans/output/imaging")
    img = pd.concat([old[a.columns], a, b[a.columns]], ignore_index=True)
    assert img.source_id.is_unique and img.specObjID.is_unique and len(img) == 720
    ids = sample[sample.population.isin(["STAR", "QSO"])]
    assert set(zip(ids.source_id, ids.specObjID, ids.population)) == set(
        zip(img.source_id, img.specObjID, img["class"])
    )
    good, colors = optical_photometry(img)
    img["point"] = img["mode"].eq(1) & img.type.eq(6)
    img["point_photometry_color"] = img.point & good & colors
    assert img.loc[img.point_photometry_color, "class"].value_counts().to_dict() == {
        "STAR": 1,
        "QSO": 40,
    }
    print(
        "SDSS image checks",
        img.groupby("class")[["point", "point_photometry_color"]].sum(),
    )
    save(img, "imaging")
    return img[["source_id", "point", "point_photometry_color"]]


def main():
    sample = read("quality_search/output/scan_sample")
    new = new_fits(sample)
    img = images(sample)
    ref = reference()
    second = read("search150/output/faint_scan").iloc[0].to_dict()
    keys = list(new)
    groups = []
    for name in [
        "ce_scans/output/published_scans",
        "search150/output/rejected_scans",
        "spec_scans/output/spectroscopic_scans",
    ]:
        groups.append(read(name)[keys])
    v = pd.concat([*groups, new, pd.DataFrame([ref, second])[keys]], ignore_index=True)
    assert v.source_id.is_unique and set(v.source_id) == set(sample.source_id)
    v = sample.merge(v, on="source_id", validate="one_to_one").merge(
        img, how="left", on="source_id", validate="one_to_one"
    )
    assert v.status.eq("ok").all() and len(v) == 895
    v["both_ge_field19"] = (v.amplitude >= ref["amplitude"]) & (v.R2 >= ref["R2"])
    v["within_half_mag"] = (v.median_g - ref["median_g"]).abs() <= 0.5
    save(v, "all_fits")
    tables = []
    for benchmark, r in [("field19", ref), ("field3", second)]:
        for label in ["CZ15", "host", "STAR", "QSO"]:
            z = v[v.population.eq(label)]
            tables.extend(
                [dict(benchmark=benchmark, **row) for row in counts(label, z, r)]
            )
    tab = pd.DataFrame(tables)
    assert tab.n_fit.eq(tab.n_objects).all()
    save(tab, "comparison")
    print(
        tab.loc[
            tab.method.eq("all G"),
            [
                "benchmark",
                "sample",
                "magnitude",
                "n_objects",
                "amplitude_ge",
                "R2_ge",
                "both_ge",
                "cv_positive",
            ],
        ].to_string(index=False)
    )
    print(
        tab[tab.benchmark.eq("field19") & tab.magnitude.eq("all")][
            ["sample", "method", "both_ge"]
        ].to_string(index=False)
    )
    print(v.groupby("population")[["n", "n_raw", "shared_rows"]].sum())
    print(
        v.groupby("population")[
            ["amplitude", "R2", "median_g", "pm_sig", "phot_g_mean_mag"]
        ]
        .agg(["min", "median", "max"])
        .to_string()
    )
    print("Largest time and angle offsets", v.max_dt_s.max(), v.max_sep_deg.max())
    print(
        "Highest R2 QSO",
        v.loc[
            v[v.population.eq("QSO")].R2.idxmax(),
            ["specObjID", "R2", "point", "amplitude"],
        ],
    )
    print("Highest R2 point QSO", v[v.population.eq("QSO") & v.point.eq(True)].R2.max())
    print(
        "New joint counts",
        v[v.above_old_limit].groupby("population").both_ge_field19.sum(),
    )


if __name__ == "__main__":
    main()
