"""Plot all published cEs and the original field 19 controls in the same units."""
from pathlib import Path
import os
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

D = Path(__file__).resolve().parent
O = D / "output"


def main():
    data = pd.read_csv(O / "published_scans.csv")
    ref = pd.read_csv(O / "target.csv").iloc[0]
    stars = pd.read_csv(D.parent / "field19/output/scan_comparison.csv").iloc[1:]
    assert len(data) == 61 and len(stars) == 8
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "font.size": 9.5,
            "mathtext.fontset": "stix",
            "axes.labelsize": 10.5,
            "axes.titlesize": 10.5,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
            "axes.linewidth": 0.8,
        }
    )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.55, 3.25))
    fig.subplots_adjust(left=0.087, right=0.984, bottom=0.255, top=0.90, wspace=0.30)
    ax.set(
        xscale="log",
        xlabel=r"Peak-to-peak range $\Delta G_{\rm pp}$ (mag)",
        ylabel=r"Variance explained, $R^2$",
        ylim=(-0.045, 1.045),
        title="(a) Fit to all transits",
    )
    ax.set_xlim(0.003, max(1.3, data.amplitude.max() * 1.32))
    ax.set_xticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    bx.set(
        xlabel=r"Median Gaia $G$ (mag)",
        ylabel="Prediction score",
        title="(b) Visits held out",
        xlim=(16.95, max(20.65, data.median_g.max() + 0.12)),
        ylim=(min(-0.18, data.cv.min() - 0.055, stars.cv.min() - 0.055), 1.05),
    )
    bx.axhline(0, color="0.35", ls="--", lw=0.7, zorder=0)
    bx.xaxis.set_major_locator(MultipleLocator(1))
    bx.xaxis.set_minor_locator(AutoMinorLocator(4))
    for a, x, y, xt in [
        (ax, "amplitude", "R2", "amplitude"),
        (bx, "median_g", "cv", "G"),
    ]:
        a.yaxis.set_major_locator(MultipleLocator(0.2))
        a.yaxis.set_minor_locator(AutoMinorLocator(2))
        a.scatter(
            data[x],
            data[y],
            s=13,
            marker="o",
            color="0.18",
            linewidths=0,
            alpha=0.87,
            label="Published cEs (61)",
        )
        a.scatter(
            stars[xt],
            stars[y],
            s=18,
            marker="^",
            facecolor="none",
            edgecolor="#2068a0",
            lw=0.85,
            label="Nearby stars (8)",
        )
        a.scatter(
            ref[x],
            ref[y],
            s=42,
            marker="D",
            color="#ab321b",
            edgecolor="white",
            lw=0.7,
            zorder=5,
            label="Source near UGC 8266",
        )
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        handlelength=1.3,
        handletextpad=0.3,
        columnspacing=1.4,
        bbox_to_anchor=(0.52, 0.001)
    )
    fig.savefig(
        O / "fig6-scans.pdf", metadata={"Author": "Anonymous", "CreationDate": None}
    )
    fig.savefig(O / "fig6-scans.png", dpi=360)
    plt.close(fig)


if __name__ == "__main__":
    main()
