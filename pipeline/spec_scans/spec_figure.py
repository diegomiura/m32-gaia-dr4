"""Compare the spectral controls separately in the two sets of fields."""
from pathlib import Path
import os
import tempfile
import numpy as np
import pandas as pd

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


def plot(data, ref, output, final=True):
    if final:
        assert data.source_id.nunique() == len(data) == 609
    assert data.amplitude.gt(0).all() and data.R2.between(0, 1).all()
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
    fig, axes = plt.subplots(1, 2, figsize=(6.55, 3.15), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.087, right=0.982, bottom=0.25, top=0.897, wspace=0.075)
    xmin = min(0.005, data.amplitude.min() * 0.67)
    xmax = max(1.38, data.amplitude.max() * 1.33)
    ticks = [10.0**k for k in range(-6, 2) if xmin < 10.0**k < xmax]
    for ax, (key, title) in zip(
        axes,
        [
            ("Table 4", "(a) Three comparison fields"),
            ("Appendix C", "(b) Twelve ranking fields"),
        ],
    ):
        d = data[data["sample"] == key]
        s = d[d["class"] == "STAR"]
        q = d[d["class"] == "QSO"]
        ax.set(xscale="log", ylim=(-0.045, 1.045), xlim=(xmin, xmax), title=title)
        ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.plot(
            [ref.amplitude, ref.amplitude, xmax],
            [1.045, ref.R2, ref.R2],
            ls=":",
            lw=0.75,
            color=".4",
            zorder=0,
        )
        ax.scatter(
            q.amplitude,
            q.R2,
            s=10.5,
            color="0.16",
            alpha=0.76,
            linewidths=0,
            label="Quasars",
        )
        ax.scatter(
            s.amplitude,
            s.R2,
            s=24,
            marker="^",
            facecolor="white",
            edgecolor="#1765a0",
            lw=0.95,
            label="Stars",
            zorder=3,
        )
        ax.scatter(
            ref.amplitude,
            ref.R2,
            marker="D",
            s=40,
            facecolor="#ab321b",
            edgecolor="white",
            lw=0.65,
            zorder=4,
            label="Source near UGC 8266",
        )
        ax.text(
            0.04,
            0.94,
            f"{len(s)} stars, {len(q)} quasars",
            va="top",
            transform=ax.transAxes,
            fontsize=9,
        )
    axes[0].set_ylabel(r"Variance explained, $R^2$")
    fig.text(
        0.53,
        0.119,
        r"Peak-to-peak range $\Delta G_{\mathrm{pp}}$ (mag)",
        ha="center",
        fontsize=10.5,
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        handletextpad=0.35,
        columnspacing=1.35,
        handlelength=1.3,
        bbox_to_anchor=(0.53, 0.002),
    )
    fig.savefig(
        output.with_suffix(".pdf"),
        metadata={"Author": "Anonymous", "CreationDate": None},
    )
    fig.savefig(output.with_suffix(".png"), dpi=360)
    plt.close(fig)


if __name__ == "__main__":
    table = pd.read_csv(O / "spectroscopic_scans.csv", dtype={"source_id": str})
    benchmark = pd.read_csv(D.parent / "ce_scans/output/target.csv").iloc[0]
    plot(table, benchmark, O / "fig7-spectra")
