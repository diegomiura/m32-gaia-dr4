"""Frozen external comparison. Rank with photometry and astrometry alone."""
import math
from chunks import batch
import numpy as np
import pandas as pd
from collect import OUT, coords, references, save
from recovery import association


def pools(d):
    q = d.type.isin([3, 6]) & d.psfMag_r.between(14, 21, inclusive="left")
    t = d.copy()
    for b in "gri":
        t[b + "0"] = t["psfMag_" + b] - t["extinction_" + b]
        q &= t["psfMagErr_" + b].between(0, 0.15, inclusive="neither") & t[b + "0"].between(0, 30)
    t["gr"] = t.g0 - t.r0
    t["ri"] = t.r0 - t.i0
    t["phot_ok"] = q
    t["gr_ok"] = t.gr.between(0.45, 1.10)
    t["ri_ok"] = t.ri.between(0.10, 0.60)
    t["all"] = q & t.gr_ok & t.ri_ok
    t["extended_allowed"] = t["all"] & t.clean.eq(1)
    t["stellar"] = t.extended_allowed & t.type.eq(6)
    t["optical"] = (t.psfMag_r - t.cModelMag_r).abs().where(t.cModelMag_r.between(0, 40))
    return t


def ranks(x):
    # No spectroscopic quantities or distances to the central object are used.
    f = x[["objID", "optical", "kept", "reject", "astrometric_gof_al", "ruwe"]].copy()
    results = {}
    for name in ["optical", "veto", "gof", "ruwe"]:
        order = ["optical", "objID"]
        allowed = f if name == "optical" else f.loc[~f.reject]
        if name in ["gof", "ruwe"]:
            value = allowed["astrometric_gof_al" if name == "gof" else "ruwe"]
            allowed = allowed.assign(benefit=-value.where(allowed.kept))
            order = ["benefit"] + order
        seq = allowed.sort_values(order, na_position="last").index
        results[name] = pd.Series(np.arange(len(seq)) + 1, index=seq, dtype="Int64")
    return pd.DataFrame(results).reindex(x.index)


def label_test(t):
    held = references().query("study=='Rey21'").reset_index(drop=True)
    t = t.copy()
    t["target"] = ""
    pairs = []
    for i, r in held.iterrows():
        sep = coords(t).separation(coords(held.iloc[[i]])).arcsec
        j = sep.argmin()
        hit = (sep[j] <= 1) and abs(t.loc[j, "specz"] - r.z) < 0.002
        if hit:
            t.loc[j, "target"] = r["name"]
        pairs.append(dict(name=r["name"], field=f"V{i+1:02}", nearest=sep[j], identified=hit))
    return t, pd.DataFrame(pairs)


def run(v, training_ids):
    cat = batch("vcone", v)
    results = []
    tickets = []
    lists = []
    keyrows = []
    for radius in [1.0, 0.5]:
        t = pools(association(v, cat, radius, epoch=True))
        assert not t.source_id.dropna().isin(training_ids).any()
        # Set ranks before identifying test objects.
        for sample in ["stellar", "extended_allowed", "all"]:
            for field, frame in t.groupby("field"):
                e = frame[frame[sample]]
                assigned = ranks(e)
                for method, seq in assigned.items():
                    t.loc[e.index, sample + "_" + method] = seq.astype("float64")
        t, labels = label_test(t)
        labels["radius"] = radius
        keyrows.append(labels)
        if radius == 1:
            primary = t.copy()
        save(t, "validation_full" if radius == 1 else "validation_half")
        for sample in ["stellar", "extended_allowed", "all"]:
            for field, frame in t.groupby("field"):
                e = frame[frame[sample]]
                for fraction in [0.10, 0.05, 0.20]:
                    slots = math.ceil(len(e) * fraction)
                    for method in ["optical", "veto", "gof", "ruwe"]:
                        column = sample + "_" + method
                        z = e[e[column] <= slots]
                        assert len(z) == min(slots, e[column].notna().sum())
                        if method != "optical":
                            assert not z.reject.any()
                        record = dict(
                            radius=radius,
                            sample=sample,
                            budget=fraction,
                            method=method,
                            field=field,
                            parent=len(frame),
                            eligible=len(e),
                            eligible_targets=e.target.ne("").sum(),
                            eligible_stars=e["class"].eq("STAR").sum(),
                            stars_vetoed=(e.reject & e["class"].eq("STAR")).sum()
                            if method != "optical"
                            else 0,
                            slots=slots,
                            selected=len(z),
                            targets=z.target.ne("").sum(),
                            stars=z["class"].eq("STAR").sum(),
                            quasars=z["class"].eq("QSO").sum(),
                            other_galaxies=(z["class"].eq("GALAXY") & z.target.eq("")).sum(),
                            gaia_unknown=z.unknown.sum(),
                            gaia_foreground=z.reject.sum(),
                        )
                        assert record["selected"] == sum(
                            record[k] for k in ("stars", "quasars", "targets", "other_galaxies")
                        )
                        results.append(record)
                        if fraction == 0.10 and radius == 1:
                            for y in z.itertuples():
                                lists.append([field, sample, method, y.objID, y.source_id, y.target])
                            for _, row in frame[frame.target.ne("")].iterrows():
                                tickets.append(
                                    [
                                        field,
                                        row.target,
                                        sample,
                                        method,
                                        row[sample],
                                        row[column],
                                        slots,
                                        row.objID in set(z.objID),
                                    ]
                                )
    z = pd.DataFrame(results)
    save(z, "validation_by_field")
    save(pd.concat(keyrows), "target_links")
    save(
        pd.DataFrame(
            tickets,
            columns=["field", "name", "sample", "method", "eligible", "rank", "slots", "selected"],
        ),
        "target_ranks",
    )
    save(
        pd.DataFrame(lists, columns=["field", "sample", "method", "objID", "source_id", "target"]),
        "review_slots",
    )
    keys = ["radius", "sample", "budget", "method"]
    total = z.groupby(keys).sum(numeric_only=True).reset_index()
    save(total, "validation_counts")
    main = z[(z.radius == 1) & (z.budget == 0.1)]
    save(main.groupby(keys).sum(numeric_only=True).reset_index(), "validation_primary")
    omitted = []
    for field in main.field.unique():
        jack = main[main.field != field].groupby(keys).sum(numeric_only=True).reset_index()
        jack["omit"] = field
        jack["published_denominator"] = 4 - int(field in ("V01", "V02", "V03", "V04"))
        omitted.append(jack)
    save(pd.concat(omitted), "validation_omit_one")
    print(pd.read_csv(OUT / "validation_primary.csv").to_string(index=False))
    return primary
