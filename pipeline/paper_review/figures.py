"""Make the AASTeX figures from the archived tables with Matplotlib.

Run python -B paper_review/figures.py from the project root. Use the vector
PDF outputs for the manuscript and the PNG outputs for quick inspection.
"""
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ce26-matplotlib"))
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge
from matplotlib.ticker import AutoMinorLocator, LogLocator, MultipleLocator, NullFormatter
import numpy as np
from scipy.interpolate import PchipInterpolator

from audit import read

OUT = Path(__file__).resolve().parent / "figures"
WIDTH = 6.42  # inches, close to the final AASTeX width
STYLE = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.labelsize": 10.5,
    "axes.linewidth": 0.8,
    "axes.titlesize": 10.5,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 4, "ytick.major.size": 4,
    "xtick.minor.size": 2, "ytick.minor.size": 2,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "legend.handletextpad": 0.45,
    "legend.labelspacing": 0.25,
    "legend.borderaxespad": 0.3,
    "pdf.fonttype": 42,
}


def finish(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", metadata={"Author": "Anonymous", "CreationDate": None})
    fig.savefig(OUT / f"{name}.png", dpi=360)
    plt.close(fig)


def distances():
    table = read("pilot/output/projections")
    track = read("paper_review/output/m32_grid")
    hosts = read("paper_review/output/m32_projection")
    assert table.groupby("name").z.nunique().tolist() == [91] * 13
    assert len(hosts) == 26 and len(track) == 91
    # Use the same cosmology grid as the projections. D_A increases monotonically
    # over this redshift interval, so the upper scale has a unique inverse.
    assert np.all(np.diff(track.DA_Mpc) > 0)
    to_mpc = PchipInterpolator(track.z, track.DA_Mpc)
    to_z = PchipInterpolator(track.DA_Mpc, track.z)
    assert np.rint(to_mpc([0.030, 0.050])).tolist() == [124, 202]
    fig, (size, model, mag) = plt.subplots(1, 3, figsize=(WIDTH, 2.81), sharex=True)
    fig.subplots_adjust(left=0.087, right=0.979, bottom=0.17, top=0.785, wspace=0.415)
    for ax in (size, model, mag):
        ax.set_xlim(0.010, 0.100)
        ax.set_xlabel(r"Redshift $z$")
        ax.xaxis.set_major_locator(MultipleLocator(0.03))
        ax.xaxis.set_minor_locator(MultipleLocator(0.005))
        ax.tick_params(axis="x", which="both", top=False)
        upper = ax.secondary_xaxis("top", functions=(to_mpc, to_z))
        upper.set_xlabel(r"$D_{\rm A}$ (Mpc)", labelpad=4)
        upper.xaxis.set_major_locator(MultipleLocator(100))
        upper.xaxis.set_minor_locator(MultipleLocator(25))
        upper.tick_params(axis="x", which="both", bottom=False, pad=2)
        ax.axvspan(0.030, 0.050, color="0.91", lw=0, zorder=0)
    size.set_title("(a) Angular size")
    model.set_title("(b) M32 model")
    mag.set_title("(c) Coma cEs")

    # A log scale accommodates the largest angular sizes at the near end of the grid.
    size.set_yscale("log")
    size.set_ylim(0.1, 7)
    size.set_ylabel(r"$2\theta_{\rm e}$ (arcsec)")
    ticks = [0.1, 0.2, 0.5, 1, 2, 5]
    size.set_yticks(ticks, [str(v) for v in ticks])
    size.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    size.yaxis.set_minor_formatter(NullFormatter())
    model.set_ylim(22.2, 16.0)
    model.set_ylabel(r"Total $r$ (mag)")
    mag.set_ylim(25.2, 15.0)
    mag.set_ylabel(r"Total $g$ (mag)")
    for ax in (model, mag):
        ax.yaxis.set_major_locator(MultipleLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(4))

    for name, group in table.groupby("name"):
        group = group.sort_values("z")
        size.plot(group.z, 2 * group.theta_e_as, color="0.5", lw=0.65)
        mag.plot(group.z, group.g_pred, color="0.38", lw=0.65)
    size.plot(track.z, track.model_2Re_arcsec, color="tab:blue", lw=1.8, label="M32", zorder=4)
    size.legend(loc="upper right", handlelength=1.35)
    model.plot(track.z, track.model_r_total, color="tab:blue", lw=1.6)
    model.plot(hosts.z, hosts.model_r_total, "o", ms=3.3, mfc="white", mec="k", mew=0.65)
    for value, pattern in [(1.4, "--"), (0.7, ":")]:
        size.axhline(value, color="k", lw=0.9, ls=pattern)
        size.annotate(str(value) + r"$^{\prime\prime}$", (0.097, value), xytext=(0, 2),
                      textcoords="offset points", ha="right", va="bottom", fontsize=8.5)
    mag.axhline(22.2, color="k", lw=0.9, ls="--")
    mag.annotate("22.2", (0.013, 22.2), xytext=(0, -3), textcoords="offset points",
                 ha="left", va="top", fontsize=8.5)
    finish(fig, "fig1-distance")


def map26():
    hosts = read("extension/output/hosts_26")
    fig, (sky, plane) = plt.subplots(1, 2, figsize=(WIDTH, 2.85),
                                    gridspec_kw={"width_ratios": [1.43, 1]})
    fig.subplots_adjust(left=0.088, right=0.987, bottom=0.185, top=0.96, wspace=0.26)
    sky.set(xlim=(237, 158), ylim=(16, 49),
            xlabel=r"Right ascension $\alpha$ (deg)", ylabel=r"Declination $\delta$ (deg)")
    sky.xaxis.set_major_locator(MultipleLocator(10))
    sky.xaxis.set_minor_locator(MultipleLocator(2))
    sky.yaxis.set_major_locator(MultipleLocator(5))
    sky.yaxis.set_minor_locator(MultipleLocator(1))
    assert len(hosts) == hosts.field.nunique() == 26
    sky.plot(hosts.ra, hosts.dec, "ko", ms=3.45, mew=0)
    for idx, offset in {3: (-3, 5), 19: (4, 3), 20: (-5, -11), 23: (-5, 5)}.items():
        row = hosts.loc[hosts.field == idx].iloc[0]
        sky.annotate(str(idx), (row.ra, row.dec), xytext=offset,
                     textcoords="offset points", fontsize=8.5)

    # Draw both annuli in physical units at the same scale on both axes.
    outer = np.sqrt(250**2 + 150**2 - 25**2)
    plane.set(xlim=(-340, 340), ylim=(-340, 340), aspect="equal",
              xlabel=r"$x$ (kpc)", ylabel=r"$y$ (kpc)")
    for axis in (plane.xaxis, plane.yaxis):
        axis.set_major_locator(MultipleLocator(200))
        axis.set_minor_locator(MultipleLocator(50))
    for r0, r1 in [(25, 150), (250, outer)]:
        plane.add_patch(Wedge((0, 0), r1, 0, 360, width=r1-r0,
                              facecolor="0.82", edgecolor="k", lw=0.7))
    plane.plot(0, 0, "ko", ms=2.6)
    for ax, label in [(sky, "(A)"), (plane, "(B)")]:
        ax.text(0.035, 0.955, label, transform=ax.transAxes, ha="left", va="top")
    finish(fig, "fig2-fields")


def motion():
    fields = read("extension/output/field_audit_26")
    known = read("validation/output/ce_window")
    near = fields.loc[fields.astrometry_pass & fields.region.eq("host")]
    outer = fields.loc[fields.astrometry_pass & fields.region.eq("sky")]
    ces = known.loc[known.usable]
    assert (len(near), len(outer), len(ces)) == (95, 93, 61)
    quasars = outer.loc[outer.gaia_pass]
    assert len(quasars) == 1 and quasars.iloc[0]["class"] == "QSO"
    qso = quasars.iloc[0]

    fig, ax = plt.subplots(figsize=(WIDTH, 2.72))
    fig.subplots_adjust(left=0.102, right=0.985, bottom=0.19, top=0.96)
    ax.set_yscale("log")
    ax.set(xlim=(15.65, 20.65), ylim=(0.135, 5300),
           xlabel=r"Gaia $G$ (mag)", ylabel=r"Proper-motion statistic $S_\mu$")
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.xaxis.set_minor_locator(MultipleLocator(0.1))
    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    ax.yaxis.set_minor_formatter(NullFormatter())

    for data, label, marker, face, edge, size, level in [
        (near, "Near hosts", "o", "k", "k", 3.1, 3),
        (outer, "Outer annuli", "s", "none", "0.40", 3.8, 2),
        (ces, "Published cEs", "^", "tab:blue", "tab:blue", 3.8, 2)
    ]:
        ax.plot(data.phot_g_mean_mag, data.pm_sig, marker=marker, ms=size, ls="none",
                mfc=face, mec=edge, mew=0.65, zorder=level, label=f"{label} ({len(data)})")
    ax.axhline(5, color="k", lw=0.9, ls="--")
    ax.annotate(r"$S_\mu=5$", (15.75, 5), xytext=(0, 2), textcoords="offset points",
                ha="left", va="bottom", fontsize=9)
    ax.plot(qso.phot_g_mean_mag, qso.pm_sig, "s", ms=5, mec="k", mfc="white", zorder=5)
    ax.annotate("Quasar", (qso.phot_g_mean_mag, qso.pm_sig), xytext=(18.6, 0.46),
                ha="right", va="center", arrowprops=dict(arrowstyle="->", lw=0.7, shrinkB=4))
    ax.legend(loc="lower left", handlelength=1.1)
    finish(fig, "fig3-motion")


def recovery():
    data = read("validation/output/ce_window")
    sdss = [len(data), data.primary.sum(), data.point.sum(), data.point_clean.sum()]
    gaia = [len(data)] + [data[key].sum() for key in ("matched", "unique", "bright", "usable", "kept")]
    assert sdss == [122, 122, 0, 0] and gaia == [122, 121, 114, 76, 61, 61]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.30), sharex=True)
    fig.subplots_adjust(left=0.177, right=0.983, bottom=0.215, top=0.86, wspace=0.57)
    for ax, name, counts, labels in [
        (axes[0], "SDSS", sdss, ["Published", "Primary match", "Point source", "Clean point source"]),
        (axes[1], "Gaia DR4", gaia, ["Published", r"Match within $1^{\prime\prime}$",
          "Unique match", r"Reliable $G\leq20.5$", "Usable astrometry", "Motion consistent"])
    ]:
        y = np.arange(len(counts))
        bars = ax.barh(y, counts, height=0.60, color="0.8", edgecolor="k", linewidth=0.7)
        ax.bar_label(bars, padding=2, fontsize=8.5)
        ax.set_yticks(y, labels)
        ax.tick_params(axis="y", length=0, labelsize=9)
        ax.set(xlim=(0, 150), ylim=(len(counts)-0.45, -0.55), xlabel="Number of cEs")
        ax.set_title(name, pad=4)
        ax.xaxis.set_major_locator(MultipleLocator(30))
        ax.xaxis.set_minor_locator(MultipleLocator(10))
    finish(fig, "fig4-recovery")


if __name__ == "__main__":
    with mpl.rc_context(STYLE):
        distances()
        map26()
        motion()
        recovery()
