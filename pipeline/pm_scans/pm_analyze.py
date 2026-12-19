"""Compare all 95 host-annulus proper-motion rejections with field 19 and CZ15."""
from pm_fetch import ROOT, RAW, OUT, sample, verify_cache
from analyze import analyze, match, read_scans, reference, summaries
import numpy as np
import pandas as pd


def write(table, name):
    table.to_csv(OUT / (name + ".csv"), index=False, float_format="%.12g")


def counts(title, data, ref):
    rows = []
    # Same members across all three reductions.
    near = (data.median_g - ref["median_g"]).abs() <= 0.5
    for label, d in [("all", data), ("within 0.5 mag", data[near])]:
        for sub, method in [
            ("", "all G"),
            ("_8ccd", "at least 8 CCDs"),
            ("_unique", "one per pointing"),
        ]:
            v = d[["amplitude" + sub, "R2" + sub, "cv" + sub]].dropna()
            a, b, c = [v[k + sub] >= ref[k + sub] for k in ("amplitude", "R2", "cv")]
            rows.append(
                dict(
                    sample=title,
                    magnitude=label,
                    method=method,
                    n_objects=len(d),
                    n_fit=len(v),
                    n_transits=d["n" + sub].sum(),
                    target_amplitude=ref["amplitude" + sub],
                    target_R2=ref["R2" + sub],
                    target_cv=ref["cv" + sub],
                    amplitude_ge=int(a.sum()),
                    R2_ge=int(b.sum()),
                    both_ge=int((a & b).sum()),
                    cv_ge=int(c.sum()),
                    cv_positive=int((v["cv" + sub] > 0).sum()),
                    all_three_ge=int((a & b & c).sum()),
                )
            )
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    verify_cache()
    sources = sample()
    ref = reference()
    ce = pd.read_csv(
        ROOT / "ce_scans/output/published_scans.csv", dtype={"source_id": str}
    )
    local = pd.read_csv(
        ROOT / "field19/output/scan_comparison.csv", dtype={"sid": str}
    ).iloc[1:]
    assert len(ce) == 61 and len(local) == 8
    results = []
    visits = []
    for i, r in enumerate(sources):
        if i % 6 == 0:
            scan = read_scans([RAW / f"scan_{i//6:02d}_{j}.csv" for j in (1, 2)])
        sid = r["source_id"]
        table = match(
            RAW / f"epoch_{sid}.csv",
            scan,
            sid,
            float(r["gaia_ra"]),
            float(r["gaia_dec"]),
        )
        row = {
            k: r[k]
            for k in (
                "source_id",
                "objID",
                "hostfield",
                "R_kpc",
                "gaia_ra",
                "gaia_dec",
                "ref_epoch",
                "pmra",
                "pmdec",
                "pm_sig",
                "plx_sig",
                "phot_g_mean_mag",
                "ruwe",
                "fit_pct",
            )
        }
        row.update(analyze(table))
        results.append(row)
        visits.append(table)
    data = pd.DataFrame(results)
    transits = pd.concat(visits, ignore_index=True)
    assert (
        data.source_id.nunique() == len(data) == 95
        and len(set(data.source_id) & set(ce.source_id)) == 0
    )
    assert ref["source_id"] not in set(data.source_id)
    data["in_local_eight"] = data.source_id.isin(local.sid)
    assert data.in_local_eight.sum() == 2
    data["within_half_mag"] = (data.median_g - ref["median_g"]).abs() <= 0.5
    assert (data.status == "ok").all()
    for k in ["amplitude", "R2", "cv"]:
        data[k + "_ge_field19"] = data[k] >= ref[k]
    data["both_ge_field19"] = data.amplitude_ge_field19 & data.R2_ge_field19
    data["cv_positive"] = data.cv > 0
    combined = pd.DataFrame(
        counts("PM rejections", data, ref) + counts("Published cEs", ce, ref)
    )
    write(data, "rejected_scans")
    write(transits, "transits")
    write(summaries(data, ref), "summary")
    write(combined, "comparison")
    print(
        "Records",
        transits.reason.value_counts().to_dict(),
        "Shared",
        int(data.shared_rows.sum()),
    )
    print("Offsets", transits.dt_s.max(), transits.sep_deg.max())
    print(
        data[["n", "groups", "median_g", "R2", "amplitude", "cv", "condition"]]
        .describe()
        .round(6)
    )
    print(
        combined.drop(columns=["target_amplitude", "target_R2", "target_cv"]).to_string(
            index=False
        )
    )
    print("Largest fitted ranges")
    print(
        data.nlargest(5, "amplitude")[
            ["source_id", "n", "amplitude", "R2", "cv", "median_g", "amplitude_8ccd"]
        ].to_string(index=False)
    )
    print("Highest R2")
    print(
        data.nlargest(5, "R2")[
            ["source_id", "n", "amplitude", "R2", "cv", "median_g", "R2_8ccd"]
        ].to_string(index=False)
    )
    print("Two shared stars, all available vs local concurrent visits")
    print(
        data[data.in_local_eight]
        .merge(local, left_on="source_id", right_on="sid", suffixes=("", "_local"))[
            [
                "source_id",
                "n",
                "n_local",
                "amplitude",
                "amplitude_local",
                "R2",
                "R2_local",
                "cv",
                "cv_local",
            ]
        ]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
