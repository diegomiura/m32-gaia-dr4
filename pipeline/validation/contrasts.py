"""Fixed calipers, minimum-cost pairing, balance and field sensitivity."""
import itertools
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from collect import coords, save
from recovery import association
from inputs import sq_parent, star_data
from chunks import batch
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components

G = "phot_g_mean_mag"
VP = "visibility_periods_used"
metrics = ["astrometric_gof_al", "ruwe", "fit_pct"]
features = [G, "bp_rp", VP, "crowded", "specz"]
fields = ["field", "objID", "specObjID", "source_id", "ra", "dec"] + features + metrics


def pair(a, b, style, gal):
    scales = {G: 0.10} if style == "G_only" else {G: 0.25, "bp_rp": 0.50, VP: 20}
    if style == "tight_color":
        scales["bp_rp"] = 0.1
    if style != "G_only" and gal:
        scales["specz"] = 0.006
    ok = np.ones((len(a), len(b)), bool)
    cost = np.zeros(ok.shape)
    for key, bound in scales.items():
        delta = np.abs(a[key].to_numpy(float)[:, None] - b[key].to_numpy(float)) / bound
        ok &= delta <= 1
        cost += delta
    if style != "G_only":
        ok &= a.crowded.to_numpy()[:, None] == b.crowded.to_numpy()
    penalty = 1 + len(a) * len(scales)
    i, j = linear_sum_assignment(np.where(ok, cost, penalty))
    yes = ok[i, j]
    i, j = i[yes], j[yes]
    x = a.iloc[i].reset_index(drop=True)
    y = b.iloc[j].reset_index(drop=True)
    assert y.source_id.is_unique and x.source_id.is_unique
    assert not y.source_id.isin(x.source_id).any()
    return pd.concat(
        [x[["name"] + fields].add_prefix("ce_"), y[fields].add_prefix("other_")], axis=1
    ).assign(cost=cost[i, j], n_possible=ok.sum(axis=1)[i]), ok.sum(axis=1)


def intervals(d, delta):
    # Matched pairs stay fixed. Resample the two sets of sky groups
    # independently. With too few groups, return leave-one ranges only.
    labels = [pd.factorize(d[c])[0] for c in ("ce_field", "other_field")]
    counts = [len(np.unique(c)) for c in labels]
    omit = []
    for c in labels:
        for k in np.unique(c):
            if (c != k).any():
                omit.append(np.median(delta[c != k]))
    low = high = np.nan
    if min(counts) >= 8:
        rng = np.random.default_rng(20261217)
        w = np.ones((5000, len(delta)), int)
        for c, k in zip(labels, counts):
            w *= rng.multinomial(k, np.repeat(1 / k, k), size=len(w))[:, c]
        order = np.argsort(delta)
        running = w[:, order].cumsum(axis=1)
        nonempty = running[:, -1] > 0
        cum = running[nonempty]
        n = cum[:, -1:]
        left = (cum >= (n / 2)).argmax(axis=1)
        right = (cum > (n / 2)).argmax(axis=1)
        med = (delta[order[left]] + delta[order[right]]) / 2
        low, high = np.quantile(med, [0.025, 0.975])
    return dict(
        ce_groups=counts[0],
        other_groups=counts[1],
        boot_low=low,
        boot_high=high,
        omit_low=min(omit, default=np.nan),
        omit_high=max(omit, default=np.nan),
    )


def tables(ce, controls):
    pairs = []
    support = []
    balance = []
    stats = []
    for kind, y0 in controls.items():
        gal = kind.startswith("galaxy")
        designs = ["strict", "G_only", "tight_color"]
        if gal:
            designs += ["ignore_flag"]
        if kind == "galaxy":
            designs += ["quiet_isolated", "close_match"]
        for style in designs:

            def use(x):
                quality = (
                    x.usable
                    if style != "ignore_flag"
                    else x.bright
                    & x.agis.eq(True)
                    & np.isfinite(x.pm_sig)
                    & np.isfinite(x.plx_sig)
                    & x.parallax_error.gt(0)
                    & x.pmra_error.gt(0)
                    & x.pmdec_error.gt(0)
                )
                if style == "quiet_isolated":
                    quality = quality & x.kept & ~x.crowded
                if style == "close_match":
                    quality = quality & x.gaia_sep.le(0.5)
                return x[quality & x[metrics].notna().all(axis=1)].sort_values("source_id")

            a, b = use(ce), use(y0)
            s, n = pair(a, b, style, gal)
            tag = dict(group=kind, design=style)
            pairs.append(s.assign(**tag))
            z = a[["name", "source_id", "field"]].copy()
            z["possible"] = n
            z["paired"] = a.source_id.isin(s.ce_source_id)
            support.append(z.assign(**tag))
            for key in features if gal else features[:-1]:
                x = s["ce_" + key].to_numpy(float)
                y = s["other_" + key].to_numpy(float)
                sd = np.sqrt((x.var() + y.var()) / 2) if len(s) else np.nan
                center = np.nanmean(x - y) if len(s) else np.nan
                balance.append(
                    dict(
                        **tag,
                        feature=key,
                        pairs=len(s),
                        ce_mean=np.nanmean(x) if len(s) else np.nan,
                        other_mean=np.nanmean(y) if len(s) else np.nan,
                        mean_delta=center,
                        max_abs=np.nanmax(abs(x - y)) if len(s) else np.nan,
                        smd=center / sd if sd > 0 else (0 if center == 0 else np.nan)
                    )
                )
            for m in metrics:
                row = dict(
                    **tag,
                    metric=m,
                    ce_pool=len(a),
                    control_pool=len(b),
                    possible=int((n > 0).sum()),
                    matched=len(s)
                )
                if len(s):
                    x = s["ce_" + m].to_numpy(float)
                    y = s["other_" + m].to_numpy(float)
                    diff = x - y
                    row.update(
                        ce_median=np.median(x),
                        control_median=np.median(y),
                        median_difference=np.median(diff),
                        higher=int((diff > 0).sum()),
                        ties=int((diff == 0).sum()),
                        superiority=np.mean((diff > 0) + 0.5 * (diff == 0)),
                        **intervals(s, diff)
                    )
                stats.append(row)
    save(pd.concat(pairs), "pairs")
    save(pd.concat(support), "pair_support")
    save(pd.DataFrame(balance), "balance")
    save(pd.DataFrame(stats), "contrasts")
    print(pd.DataFrame(stats).query("metric=='astrometric_gof_al'").round(3).to_string(index=False))


def run(t, g):
    ce = t[t.study.eq("CZ15") & t.z.between(0.03, 0.05)].copy()
    ce["specz"] = ce.z
    # One group for every connected patch of references within 1 degree.
    con = coords(ce)[:, None].separation(coords(ce)).deg <= 1
    ce["field"] = ["C%03d" % i for i in connected_components(con, directed=False)[1]]
    gal = association(g, batch("gcone", g), epoch=True)
    gal["size_group"] = np.select(
        [
            gal.petroR50_r.le(0) | gal.psfWidth_r.le(0) | gal.petroR50_r.isna() | gal.psfWidth_r.isna(),
            gal.petroR50_r.gt(2 * gal.psfWidth_r),
        ],
        ["unknown", "large"],
        default="small",
    )
    gal["spec_offset"] = (
        coords(gal)
        .separation(SkyCoord(gal.spec_ra.to_numpy(), gal.spec_dec.to_numpy(), unit="deg"))
        .arcsec
    )
    sq = association(sq_parent().assign(objID=""), star_data())
    save(sq, "star_quasar")
    save(gal, "galaxies")
    save(ce, "ce_window")
    keys = {
        "cE": ce,
        "star": sq[sq["class"] == "STAR"],
        "quasar": sq[sq["class"] == "QSO"],
        "galaxy": gal,
        "galaxy_large": gal[gal.size_group.eq("large")],
        "galaxy_small": gal[gal.size_group.eq("small")],
    }
    allsets = pd.concat([v.assign(group=k) for k, v in keys.items()])
    report = []
    for tags in [["group"], ["group", "field"]]:
        summary = (
            allsets.groupby(tags)
            .agg(
                parent=("ra", "size"),
                matched=("matched", "sum"),
                unique=("unique", "sum"),
                bright=("bright", "sum"),
                usable=("usable", "sum"),
                kept=("kept", "sum"),
                reject=("reject", "sum"),
                unknown=("unknown", "sum"),
            )
            .reset_index()
        )
        report.append(summary)
    save(report[0], "comparison_counts")
    save(report[1], "comparison_fields")
    print(report[0].to_string(index=False))
    for i, j in itertools.combinations([ce, gal, sq], 2):
        assert not i.source_id.dropna().isin(j.source_id).any()
    tables(ce, {k: v for k, v in keys.items() if k != "cE"})
    save(gal[gal.reject | gal.spec_offset.gt(1)], "conflicts")
    byfield = ce.groupby("field")[["usable", "kept"]].sum()
    byfield["parent"] = ce.groupby("field").size()
    byfield["omit_recovery"] = (ce.kept.sum() - byfield.kept) / (len(ce) - byfield.parent)
    save(byfield.reset_index(), "ce_fields")
    rng = np.random.default_rng(20261217)
    weights = rng.multinomial(len(byfield), np.repeat(1 / len(byfield), len(byfield)), size=5000)
    rates = (weights @ byfield.kept) / (weights @ byfield.parent)
    save(
        pd.DataFrame(
            [
                dict(
                    n_groups=len(byfield),
                    kept=ce.kept.mean(),
                    lo=np.quantile(rates, 0.025),
                    hi=np.quantile(rates, 0.975),
                    omit_min=byfield.omit_recovery.min(),
                    omit_max=byfield.omit_recovery.max(),
                )
            ]
        ),
        "ce_group_uncertainty",
    )
    return ce, gal, sq
