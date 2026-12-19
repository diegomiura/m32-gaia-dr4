"""Figures from the catalog pilot. No image simulations."""
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from archive import OUT

ink, muted, teal, plum, gold, light = "#152f43", "#506677", "#007973", "#735096", "#b75227", "#dce6eb"
plt.rcParams.update(
    {
        "font.size": 10,
        "font.family": "DejaVu Sans",
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": muted,
        "ytick.color": muted,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": light,
        "legend.frameon": False,
        "axes.titleweight": "bold",
        "legend.fontsize": 9,
    }
)


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=light, linewidth=0.7)
    ax.tick_params(length=0, pad=6)
    ax.set_facecolor("white")


def finish(f, name):
    f.savefig(OUT / (name + ".png"), dpi=155, facecolor="white")
    plt.close(f)


def distance(grid, h):
    f, ax = plt.subplots(figsize=(9.3, 5.2))
    f.subplots_adjust(left=0.095, right=0.958, bottom=0.245, top=0.765)
    f.text(
        0.055, 0.917, "Where might SDSS miss the shape of a compact galaxy?", fontsize=16, weight="bold"
    )
    f.text(
        0.055,
        0.855,
        "13 Coma galaxies projected to different distances, holding size and luminosity fixed",
        color=muted,
        fontsize=11,
    )
    style(ax)
    ax.axvspan(*grid.loc[grid.z.isin([0.03, 0.05]), "DA_Mpc"].values, color="#e3f3ef", zorder=0)
    x = grid.DA_Mpc
    ax.plot(x, grid.bright, color=plum, lw=1.7, ls="--", label="Bright enough  (g ≤ 22.2)")
    ax.plot(x, grid.small, color=gold, lw=1.7, ls=":", label="Small enough  (2θₑ ≤ 1.4″)")
    ax.plot(x, grid.overlap, color=teal, lw=2.8, label="Both conditions")
    ax.plot(x, grid.strict, color=muted, lw=1.4, ls="-.", label="Both with 2θₑ ≤ 0.7″")
    ax.set(
        xlim=(40, 385),
        ylim=(0, 14.6),
        yticks=[0, 3, 6, 9, 12, 13],
        xlabel="Angular-diameter distance (Mpc)",
        ylabel="Galaxies out of 13",
    )
    ax.scatter(h.DA_Mpc, [13.98] * len(h), color=teal, marker="|", s=58, linewidth=1.1)
    ax.text(162.5, 14.97, "12 hosts", fontsize=9.5, ha="center", weight="bold", color=teal)
    ax.legend(
        loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.225), columnspacing=1.55, handlelength=2.2
    )
    f.text(
        0.055,
        0.049,
        "The shaded region marks z = 0.03–0.05. These geometric estimates do not predict SDSS labels or Gaia detections.",
        fontsize=9.4,
        color=muted,
    )
    finish(f, "distance")


def motion(o, k):
    f, ax = plt.subplots(figsize=(9.3, 5.35))
    f.subplots_adjust(left=0.112, right=0.955, bottom=0.223, top=0.751)
    style(ax)
    b = o[o.baseline & o.unique & o.reliable.eq(True) & o.valid_g.eq(True)]
    co = k[k.in_window & k.retained]
    f.text(
        0.055,
        0.918,
        "Proper motion separates the field sources from known cEs",
        weight="bold",
        fontsize=15.5,
    )
    f.text(
        0.055,
        0.859,
        "All 54 sources passing the optical and Gaia quality cuts near hosts show significant motion.",
        fontsize=11,
        color=muted,
    )
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.axhspan(0.04, 5, color="#e4f3f0", zorder=0)
    ax.axhline(5, color=muted, lw=1.2, ls="--")
    ax.text(15.79, 6.6, "Motion threshold", color=muted, fontsize=9)
    for d, n, marker, color in [
        (b[b.region == "host"], "Host", "o", gold),
        (b[b.region == "sky"], "Comparison", "^", plum),
        (co, "Known cEs, ignoring SDSS label", "o", teal),
    ]:
        ax.scatter(
            d.phot_g_mean_mag,
            d.pm_sig,
            s=29,
            alpha=0.86,
            edgecolors="white",
            linewidths=0.5,
            marker=marker,
            label=f"{n}  ({len(d)})",
            color=color,
        )
    ax.set(
        ylim=(0.04, 3000),
        xlim=(15.65, 20.65),
        xlabel="Gaia G magnitude",
        ylabel="Joint proper-motion significance",
    )
    ax.set_yticks([0.1, 1, 5, 10, 100, 1000], ["0.1", "1", "5", "10", "100", "1,000"])
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.194), columnspacing=1.65)
    f.text(
        0.055,
        0.046,
        "The 61 known cEs lie in the pilot redshift window. All have extended SDSS classifications.",
        fontsize=9.5,
        color=muted,
    )
    finish(f, "motion")
