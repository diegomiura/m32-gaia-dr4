"""Holdout contaminants, review budget and field sensitivity."""
import numpy as np
import pandas as pd
from collect import OUT, save


def evaluate(main):
    availability_only(main)
    data = pd.read_csv(OUT / "validation_by_field.csv")
    x = data[(data.radius == 1) & (data.budget == 0.10)]
    tab = []
    for pool in ["stellar", "extended_allowed", "all"]:
        for fields, cond in [("positive", x.field <= "V04"), ("comparison", x.field > "V04")]:
            d = x[cond & (x["sample"] == pool)]
            for method in ["optical", "veto", "gof", "ruwe"]:
                a = d[d.method == method].sort_values("field")
                b = d[d.method == "optical"].sort_values("field")
                assert a.field.tolist() == b.field.tolist()
                for outcome in ["stars", "quasars", "other_galaxies", "gaia_unknown", "targets"]:
                    delta = a[outcome].to_numpy() - b[outcome].to_numpy()
                    slots = a.slots.to_numpy()
                    low = high = np.nan
                    if len(a) >= 8 and slots.sum() > 0:
                        rng = np.random.default_rng(20261217)
                        w = rng.multinomial(len(a), np.repeat(1 / len(a), len(a)), size=5000)
                        den = w @ slots
                        ok = den > 0
                        low, high = np.quantile((w[ok] @ delta) / den[ok], [0.025, 0.975])
                    tab.append(
                        dict(
                            sample=pool,
                            fields=fields,
                            method=method,
                            outcome=outcome,
                            selected=a[outcome].sum(),
                            slots=slots.sum(),
                            delta_per_slot=delta.sum() / slots.sum() if slots.sum() else np.nan,
                            low=low,
                            high=high,
                        )
                    )
    save(pd.DataFrame(tab), "field_sensitivity")
    # Make field quality and contamination visible even for objects that never enter the list.
    sums = []
    for pool in ["parent", "stellar", "extended_allowed", "all"]:
        p = main if pool == "parent" else main[main[pool]]
        for name, g in p.groupby("class"):
            sums.append(
                dict(
                    sample=pool,
                    classification=name,
                    n=len(g),
                    matched=g.matched.sum(),
                    unique=g.unique.sum(),
                    bright=g.bright.sum(),
                    usable=g.usable.sum(),
                    rejected=g.reject.sum(),
                    unknown=g.unknown.sum(),
                    quiet=g.kept.sum(),
                    offset_gt1=(
                        np.hypot((g.ra - g.spec_ra) * np.cos(np.radians(g.dec)), g.dec - g.spec_dec)
                        * 3600
                        > 1
                    ).sum(),
                )
            )
    save(pd.DataFrame(sums), "validation_quality")
    save(
        main.loc[
            main.target != "",
            [
                "target",
                "field",
                "objID",
                "specObjID",
                "source_id",
                "type",
                "clean",
                "specz",
                "gaia_sep",
                "gr",
                "ri",
                "phot_g_mean_mag",
                "kept",
                "loss",
                "ruwe",
                "astrometric_gof_al",
                "stellar",
                "extended_allowed",
            ],
        ].sort_values("target"),
        "target_details",
    )


def availability_only(main):
    # Post hoc ablation. Compare identical reliability priority with and without fit order.
    rows = []
    for pool in ["stellar", "extended_allowed", "all"]:
        for field, f in main.groupby("field"):
            d = f[f[pool]]
            q = d[~d.reject].sort_values(["kept", "optical", "objID"], ascending=[False, True, True])
            for budget in [0.05, 0.10, 0.20]:
                slots = int(np.ceil(budget * len(d)))
                selected = q.head(slots)
                gof = d[d[pool + "_gof"] <= slots]
                assert len(selected) == len(gof)
                rows.append(
                    dict(
                        sample=pool,
                        field=field,
                        budget=budget,
                        slots=slots,
                        quiet_priority=selected.target.ne("").sum(),
                        gof=gof.target.ne("").sum(),
                        quiet_priority_stars=selected["class"].eq("STAR").sum(),
                        gof_stars=gof["class"].eq("STAR").sum(),
                        quiet_priority_qso=selected["class"].eq("QSO").sum(),
                        gof_qso=gof["class"].eq("QSO").sum(),
                    )
                )
    save(pd.DataFrame(rows), "availability_only")
