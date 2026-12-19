"""Run the field 19 scan analysis on the two existing spectroscopic samples."""
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
import pandas as pd
from spec_fetch import ROOT, RAW, OUT, sample, check_all
from additional import additional
from analyze import analyze, match, read_scans, reference, summaries

sys.path.insert(0, str(ROOT / "pm_scans"))
from pm_analyze import counts


def save(d, name):
    d.to_csv(OUT / (name + ".csv"), index=False, float_format="%.12g")


@lru_cache(maxsize=4)
def pointings(raw, field):
    return read_scans([raw / f"scan_{field}_{j}.csv" for j in (1, 2)])


def fit(item):
    group, r = item
    path = RAW if group == "Table 4" else RAW / "appendix"
    sid = r["source_id"]
    t = match(
        path / f"epoch_{sid}.csv",
        pointings(path, r["field"]),
        sid,
        float(r["gaia_ra"]),
        float(r["gaia_dec"]),
    )
    one = dict(sample=group)
    for k in [
        "class",
        "field",
        "specObjID",
        "specz",
        "zWarning",
        "snMedian",
        "source_id",
        "gaia_ra",
        "gaia_dec",
        "gaia_sep",
        "pm_sig",
        "plx_sig",
        "phot_g_mean_mag",
        "bp_rp",
        "ruwe",
        "fit_pct",
    ]:
        one[k] = r.get(k, "")
    for k in ["gaia_ra", "gaia_dec", "phot_g_mean_mag", "pm_sig", "plx_sig"]:
        one[k] = float(one[k])
    one.update(analyze(t))
    t.insert(0, "sample", group)
    return one, t


def report(data, ref):
    stats = []
    dist = []
    for label in ("Table 4", "Appendix C", "Combined"):
        select = data if label == "Combined" else data[data["sample"] == label]
        for kind in ["STAR", "QSO"]:
            ds = select[select["class"] == kind]
            stats.extend([dict(cohort=label, **d) for d in counts(kind, ds, ref)])
            dist.append(summaries(ds, ref).assign(cohort=label, spectral_class=kind))
            optical = ds[ds.point_photometry_color]
            if len(optical):
                stats.extend(
                    [
                        dict(cohort=label + " optical", **d)
                        for d in counts(kind, optical, ref)
                    ]
                )
    stat = pd.DataFrame(stats).rename(columns={"sample": "spectral_class"})
    return stat, pd.concat(dist, ignore_index=True)


def main():
    OUT.mkdir(exist_ok=True)
    ref = reference()
    inputs = []
    for label, rows, folder in [
        ("Table 4", sample(), RAW),
        ("Appendix C", additional(), RAW / "appendix"),
    ]:
        check_all(rows, folder)
        inputs.extend((label, r) for r in rows)
    with ProcessPoolExecutor(max_workers=3) as pool:
        results, visits = zip(*pool.map(fit, inputs, chunksize=12))
    data = pd.DataFrame(results)
    images = pd.read_csv(
        OUT / "imaging.csv", dtype={"source_id": str, "objID": str, "specObjID": str}
    )
    keys = ["sample", "source_id", "specObjID", "class", "field"]
    data = data.merge(
        images[
            keys
            + [
                "objID",
                "type",
                "clean",
                "gr",
                "ri",
                "point_photometry",
                "point_photometry_color",
            ]
        ],
        how="inner",
        on=keys,
        validate="one_to_one",
    )
    transits = pd.concat(visits, ignore_index=True)
    assert data.source_id.nunique() == len(data) == 609
    assert set(transits.source_id) == set(data.source_id)
    assert (data.status == "ok").all(), data.status.value_counts()
    data["within_half_mag"] = (data.median_g - ref["median_g"]).abs() <= 0.5
    for k in ("amplitude", "R2", "cv"):
        data[k + "_ge_field19"] = data[k] >= ref[k]
    data["both_ge_field19"] = data.amplitude_ge_field19 & data.R2_ge_field19
    data["cv_positive"] = data.cv > 0
    comparison, dist = report(data, ref)
    save(data, "spectroscopic_scans")
    save(transits, "transits")
    save(comparison, "comparison")
    save(dist, "summary")
    print(
        "Measurements:",
        transits.reason.value_counts().to_dict(),
        "max offsets",
        transits.dt_s.max(),
        transits.sep_deg.max(),
    )
    print(
        comparison[comparison.method == "all G"]
        .drop(columns=["target_amplitude", "target_R2", "target_cv"])
        .to_string(index=False)
    )
    print("Highest R2")
    print(
        data.nlargest(6, "R2")[
            [
                "sample",
                "source_id",
                "class",
                "n",
                "median_g",
                "amplitude",
                "R2",
                "cv",
                "amplitude_8ccd",
                "R2_8ccd",
            ]
        ].to_string(index=False)
    )
    print("All STAR labels")
    print(
        data[data["class"] == "STAR"][
            ["sample", "source_id", "n", "median_g", "amplitude", "R2", "cv"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
