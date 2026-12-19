"""Plot all published cEs and proper-motion rejections in the same units."""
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
    base = D.parent / "ce_scans/output"
    data = pd.read_csv(base / "published_scans.csv", dtype={"source_id": str})
    ref = pd.read_csv(base / "target.csv", dtype={"source_id": str}).iloc[0]
    stars = pd.read_csv(O / "rejected_scans.csv", dtype={"source_id": str})
    assert len(data) == 61 and len(stars) == 95
    assert len(set(data.source_id) | set(stars.source_id) | {ref.source_id}) == 157
    assert (stars.amplitude > 0).all()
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
    left = min(0.003, stars.amplitude.min() * 0.68)
    ax.set_xlim(
        left, max(1.3, data.amplitude.max() * 1.32, stars.amplitude.max() * 1.32)
    )
    ticks = [10.0**k for k in range(-6, 1) if 10.0**k > left]
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.plot(
        [ref.amplitude, ref.amplitude, ax.get_xlim()[1]],
        [ax.get_ylim()[1], ref.R2, ref.R2],
        color="0.45",
        lw=0.7,
        ls=":",
        zorder=0,
    )
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    bx.set(
        xlabel=r"Median Gaia $G$ (mag)",
        ylabel="Prediction score",
        title="(b) Visits held out",
        xlim=(
            min(16.1, stars.median_g.min() - 0.2),
            max(20.65, data.median_g.max() + 0.12, stars.median_g.max() + 0.15),
        ),
        ylim=(min(-0.18, data.cv.min() - 0.055, stars.cv.min() - 0.055), 1.05),
    )
    bx.axhline(0, color="0.35", ls="--", lw=0.7, zorder=0)
    bx.xaxis.set_major_locator(MultipleLocator(1))
    bx.xaxis.set_minor_locator(AutoMinorLocator(4))
    for a, x, y, xt in [
        (ax, "amplitude", "R2", "amplitude"),
        (bx, "median_g", "cv", "median_g"),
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
            s=13,
            marker="^",
            facecolor="none",
            edgecolor="#2068a0",
            lw=0.65,
            label="Rejected for proper motion (95)",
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
        columnspacing=1.0,
        bbox_to_anchor=(0.52, 0.001),
    )
    fig.savefig(
        O / "fig6-scans.pdf", metadata={"Author": "Anonymous", "CreationDate": None}
    )
    fig.savefig(O / "fig6-scans.png", dpi=360)
    plt.close(fig)


if __name__ == "__main__":
    main()
