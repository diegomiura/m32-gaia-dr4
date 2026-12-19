"""Two combined-sample figures. The M32 projection and field 19 image are unchanged."""
import os
from pathlib import Path
import tempfile
import pandas as pd
import numpy as np

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ce26-matplotlib")
)
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import (
    MultipleLocator,
    AutoMinorLocator,
    LogLocator,
    NullFormatter,
)

O = Path(__file__).resolve().parent / "output"
ROOT = O.parents[1]


def read(name):
    return pd.read_csv(ROOT / (name + ".csv"), dtype={"source_id": str, "objID": str})


def save(fig, name):
    fig.savefig(
        O / (name + ".pdf"), metadata={"CreationDate": None, "Author": "Anonymous"}
    )
    fig.savefig(O / (name + ".png"), dpi=320)
    plt.close(fig)


def pair():
    f, axes = plt.subplots(1, 2, figsize=(6.55, 3.35))
    f.subplots_adjust(left=0.092, right=0.974, wspace=0.27, top=0.90, bottom=0.265)
    return f, axes


highlight = dict(
    color="#b53519", edgecolors="white", lw=0.6, marker="D", s=45, zorder=5
)
motion = dict(marker="^", s=14, edgecolor="#2166ac", lw=0.65, facecolors="none")
gals = dict(s=11, color=".15", lw=0, marker="o", alpha=0.84)


field3 = dict(color="#78559d", edgecolors="white", lw=0.7, marker="P", s=74, zorder=6)


def selection():
    d = read("quality_search/output/optical")
    r = d[d.outcome.eq("proper motion")]
    unmatched = d[~d.matched]
    flagged = d[d.matched & ~d.quality]
    t = d[d.candidate].set_index("hostfield")
    ce = read("quality_search/output/published")
    ce = ce[ce.quality]
    assert [len(k) for k in [r, unmatched, flagged, t, ce]] == [111, 13, 7, 2, 62]
    assert len(d) == 133 and (unmatched.psfMag_r >= 21).all()
    fig, (a, b) = pair()
    fig.set_size_inches(6.55, 3.60)
    fig.subplots_adjust(bottom=0.30)
    a.set(
        xlim=(-2, 153),
        ylim=(-14.86, -20.14),
        title="(a) Optical selection",
        xlabel="Projected separation (kpc)",
        ylabel=r"$M_r$ at host distance (mag)",
    )
    a.xaxis.set_major_locator(MultipleLocator(30))
    a.yaxis.set_major_locator(MultipleLocator(1))
    a.xaxis.set_minor_locator(AutoMinorLocator(3))
    a.yaxis.set_minor_locator(AutoMinorLocator(5))
    assert d.R_kpc.between(*a.get_xlim()).all()
    assert d.Mr_if_host.between(*sorted(a.get_ylim())).all()
    a.scatter(
        unmatched.R_kpc,
        unmatched.Mr_if_host,
        s=21,
        c="0.25",
        marker="x",
        lw=0.9,
        zorder=3,
        label="No Gaia match (13)",
    )
    a.scatter(
        flagged.R_kpc,
        flagged.Mr_if_host,
        marker="s",
        s=25,
        lw=0.95,
        edgecolors="#a05a00",
        facecolors="none",
        zorder=4,
        label="Unreliable astrometry (7)",
    )
    a.scatter(r.R_kpc, r.Mr_if_host, **motion, label="High motion (111)")
    b.set(
        xlim=(16.03, 21.14),
        yscale="log",
        ylim=(0.14, 1600),
        title="(b) Gaia astrometry",
        xlabel=r"Mean Gaia $G$ (mag)",
        ylabel=r"Proper-motion statistic $S_\mu$",
    )
    b.xaxis.set_major_locator(MultipleLocator(1))
    b.xaxis.set_minor_locator(AutoMinorLocator(5))
    b.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
    b.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    b.yaxis.set_minor_formatter(NullFormatter())
    b.scatter(r.phot_g_mean_mag, r.pm_sig, **motion)
    b.scatter(ce.phot_g_mean_mag, ce.pm_sig, **gals, label="Published cEs (62)")
    for k, style in [(19, highlight), (3, field3)]:
        a.scatter(t.loc[k, "R_kpc"], t.loc[k, "Mr_if_host"], **style)
        b.scatter(
            t.loc[k, "phot_g_mean_mag"], t.loc[k, "pm_sig"], **style, label=f"Field {k}"
        )
    b.axhline(5, lw=0.85, color=".15", ls="--")
    b.annotate(r"$S_\mu=5$", (16.25, 5), xytext=(0, 3), textcoords="offset points")
    z = pd.concat([r, ce, t])
    assert (
        z.phot_g_mean_mag.between(*b.get_xlim()).all()
        and z.pm_sig.between(*b.get_ylim()).all()
    )
    fig.legend(
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.51, 0.003),
        handlelength=1.2,
        handletextpad=0.3,
        columnspacing=2.3,
        labelspacing=0.45,
    )
    save(fig, "fig2-selection")


def comparison():
    d = read("quality_search/output/all_fits")
    ce, pm, q, s, t = [
        d[d.population.eq(k)] for k in ["CZ15", "host", "QSO", "STAR", "candidate"]
    ]
    ref = t[t.hostfield.eq(19)].iloc[0]
    other = t[t.hostfield.eq(3)].iloc[0]
    assert [len(k) for k in [ce, pm, q, s, t]] == [62, 111, 706, 14, 2]
    assert d.amplitude.between(0.001, 1.5).all() and d.R2.between(0, 1).all()
    fig, (a, b) = pair()
    a.set(
        title="(a) Published cEs and rejected sources",
        ylabel=r"Variance explained, $R^2$",
    )
    b.set(title="(b) Stars and quasars passing astrometry")
    for ax in (a, b):
        ax.set(
            xscale="log",
            xlim=(0.001, 1.5),
            ylim=(-0.045, 1.05),
            xlabel=r"Peak-to-peak range $\Delta G_{\rm pp}$ (mag)",
        )
        ax.set_xticks([0.001, 0.01, 0.1, 1], ["0.001", "0.01", "0.1", "1"])
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.plot(
            [ref.amplitude, ref.amplitude, 1.5],
            [1.05, ref.R2, ref.R2],
            ls=":",
            color=".25",
            lw=0.85,
            zorder=0,
        )
        ax.scatter([ref.amplitude], [ref.R2], **highlight)
        ax.scatter([other.amplitude], [other.R2], **field3)
    a.scatter(ce.amplitude, ce.R2, **gals, label="Published cEs (62)")
    a.scatter(pm.amplitude, pm.R2, **motion, label="Significant motion (111)")
    b.scatter(
        q.amplitude,
        q.R2,
        s=6,
        c=".42",
        edgecolors="none",
        alpha=0.68,
        label="Quasars (706)",
    )
    b.scatter(
        s.amplitude,
        s.R2,
        marker="s",
        s=22,
        lw=0.9,
        facecolors="white",
        edgecolors="#08704b",
        label="Stars (14)",
        zorder=3,
    )
    for x in [a, b]:
        x.legend(
            loc="upper left",
            handlelength=1.1,
            handletextpad=0.35,
            borderpad=0.1,
            fontsize=8.4,
            labelspacing=0.32,
        )
    fig.legend(
        a.collections[:2],
        ["Field 19 (near UGC 8266)", "Field 3 (near UGC 9813)"],
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.008),
        handlelength=1.2,
        handletextpad=0.4,
    )
    save(fig, "fig4-comparison")


if __name__ == "__main__":
    mpl.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 9.5,
            "axes.labelsize": 10.5,
            "axes.titlesize": 10,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
        }
    )
    selection()
    comparison()
