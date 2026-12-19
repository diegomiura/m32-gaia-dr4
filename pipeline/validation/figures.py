"""Draw descriptive figures from unrounded outputs."""
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

OUT = Path(__file__).resolve().parent / "output"
ink = "#18324a"
gray = "#546a7d"
teal = "#04776e"
copper = "#ac4d24"
paper = "#eaf0f3"
plt.rcParams.update(
    {
        "font.size": 10,
        "font.family": "DejaVu Sans",
        "text.color": ink,
        "axes.labelcolor": gray,
        "xtick.color": gray,
        "ytick.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#9aacb6",
        "axes.titleweight": "bold",
        "pdf.fonttype": 42,
        "axes.axisbelow": True,
    }
)


def write(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=185, facecolor="white")
    fig.savefig(OUT / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def calibration():
    fig = plt.figure(figsize=(9, 6.4))
    d = pd.read_csv(OUT / "recovery_counts.csv").query("radius==1 and sample=='CZ15_window'").iloc[0]
    ax = fig.add_axes([0.244, 0.575, 0.65, 0.285])
    fig.text(0.04, 0.935, "A    Which known cEs survive the selection?", fontsize=14, weight="bold")
    names = [
        "SDSS primary",
        "SDSS point source",
        "Gaia match",
        "Unique Gaia match",
        "Reliable G ≤ 20.5",
        "Usable astrometry",
        "Motion compatible",
    ]
    values = d[["primary", "point", "matched", "unique", "bright", "usable", "kept"]].to_numpy(int)
    y = np.array([7, 6, 4.5, 3.5, 2.5, 1.5, 0.5])
    ax.barh(y, [122] * len(y), color=paper, height=0.62)
    ax.barh(y, values, color=[copper, copper] + [teal] * 5, height=0.62)
    for p, k in zip(y, values):
        ax.text(125, p, str(k), va="center", fontsize=10, weight="bold")
    ax.set_yticks(y, names)
    ax.tick_params(axis="both", length=0, pad=9)
    ax.set_xlim(0, 138)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    fig.text(
        0.04,
        0.53,
        "Separate SDSS and Gaia paths from the same 122 published cEs at 0.030 ≤ z ≤ 0.050.",
        fontsize=10,
        color=gray,
    )
    fig.text(
        0.04, 0.45, "B    How does the Gaia fit compare within each pair?", fontsize=13, weight="bold"
    )
    ax = fig.add_axes([0.244, 0.16, 0.68, 0.235])
    data = pd.read_csv(OUT / "pairs.csv").query("design=='strict'")
    ax.axvline(0, color=ink, lw=1, ls="--")
    names = []
    for y, (group, label) in enumerate(
        [("galaxy", "Field galaxies"), ("quasar", "Quasars"), ("star", "Stars")]
    ):
        s = data[data.group.eq(group)]
        v = (s.ce_astrometric_gof_al - s.other_astrometric_gof_al).to_numpy()
        names.append(f"{label}  ({len(v)})")
        jit = np.random.default_rng(71 + y).uniform(-0.21, 0.21, len(v))
        ax.scatter(v, y + jit, s=16, c=teal if y == 0 else "#4478a0", alpha=0.62, edgecolors="none")
        ax.scatter(np.median(v), y, s=68, c=ink, marker="D", edgecolor="white", zorder=5)
    ax.set_yticks([0, 1, 2], names)
    ax.set_ylim(-0.55, 2.55)
    ax.tick_params(axis="y", length=0, pad=9)
    ax.set_xlabel("Along-scan goodness of fit, cE minus control", labelpad=7)
    ax.grid(axis="x", color=paper)
    fig.text(
        0.04,
        0.035,
        "Each dot is a pair. Diamonds mark medians. Positive values indicate a poorer fit for the cE.",
        fontsize=10,
        color=gray,
    )
    write(fig, "calibration")


def external():
    d = pd.read_csv(OUT / "target_ranks.csv")
    d = d[d["sample"].eq("extended_allowed")]
    fig = plt.figure(figsize=(9, 4.25))
    fig.text(0.04, 0.91, "Which published targets reached the review list?", fontsize=14, weight="bold")
    fig.text(
        0.04,
        0.83,
        "Four isolated active cEs  /  Both SDSS morphologies allowed  /  10% per field, rounded up",
        fontsize=10,
        color=gray,
    )
    names = ["cEAGN1", "cEAGN2", "cEAGN3", "cEAGN4"]
    for j, k in enumerate(["optical", "veto", "gof", "ruwe"]):
        sub = d[d.method.eq(k)].set_index("name")
        x = 0.215 + j * 0.19
        fig.text(
            x + 0.088,
            0.70,
            ["Optical", "Motion veto", "Veto + GoF", "Veto + RUWE"][j],
            ha="center",
            weight="bold",
        )
        for i, n in enumerate(names):
            y = 0.555 - i * 0.113
            v = sub.loc[n]
            if j == 0:
                fig.text(0.04, y + 0.045, n, ha="left", va="center", weight="bold")
            bg = teal if v.selected else paper if v.eligible else "#f5f1ee"
            fig.add_artist(plt.Rectangle((x, y), 0.176, 0.092, facecolor=bg, transform=fig.transFigure))
            txt = (
                f"{int(v['rank'])} / {v.slots}"
                if pd.notna(v["rank"])
                else ("Vetoed" if v.eligible else "Outside colors")
            )
            fig.text(
                x + 0.088,
                y + 0.045,
                txt,
                ha="center",
                va="center",
                color="white" if v.selected else ink,
            )
    fig.text(
        0.04,
        0.125,
        "Cells show rank / available slots. Green marks selection. Lower ranks are better.",
        color=gray,
    )
    fig.text(
        0.04,
        0.058,
        "All four have extended SDSS labels. None entered the clean point-source test.",
        color=gray,
    )
    write(fig, "transfer")


def draw():
    calibration()
    external()


if __name__ == "__main__":
    draw()
