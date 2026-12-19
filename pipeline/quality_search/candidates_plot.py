"""Make a field chart and photometric diagnostics from the archived measurements."""
from pathlib import Path
import sys
import os
import tempfile

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ce26-matplotlib")
)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from field19.look import load, ImageNormalize, AsinhStretch, plt, np, pd, OUT
from field19.angle import regression

DEST = ROOT / "quality_search/output"
from matplotlib.ticker import AutoMinorLocator, MultipleLocator
from matplotlib.patches import Circle


def main():
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "font.size": 11,
            "mathtext.fontset": "stix",
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "axes.titlesize": 12,
            "legend.frameon": False,
            "legend.fontsize": 10,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 7.2))
    fig.subplots_adjust(
        bottom=0.091, top=0.94, left=0.096, right=0.972, wspace=0.285, hspace=0.36
    )
    field, ap, scan19, scan3 = axes.flat
    # A linear WCS approximation over 70 arcsec, North up and East left.
    img, w, p = load("ps1_i")
    x0, y0 = w.world_to_pixel_values(197.848188, 34.42536539)
    hx, hy = w.world_to_pixel_values(197.844318354, 34.4180435674)
    a, b = int(x0 - 37 / p), int(x0 + 37 / p)
    c, d = int(y0 - 42 / p), int(y0 + 18 / p)
    lim = [
        (a - 0.5 - x0) * p,
        (b - 0.5 - x0) * p,
        (c - 0.5 - y0) * p,
        (d - 0.5 - y0) * p,
    ]
    sub = img[c:d, a:b]
    rms = np.nanmedian(abs(img - np.nanmedian(img))) * 1.483
    field.imshow(
        sub,
        origin="lower",
        cmap="gray_r",
        extent=lim,
        norm=ImageNormalize(
            vmin=-2 * rms, vmax=np.nanmax(sub), stretch=AsinhStretch(0.012)
        ),
    )
    color = "#ab321b"
    field.add_patch(Circle((0, 0), 2.5, fill=False, color=color, lw=1))
    field.annotate(
        "Field 19 source",
        (2.3, 1.4),
        xytext=(7, 8),
        color=color,
        ha="left",
        arrowprops={"arrowstyle": "-", "lw": 0.9, "color": color},
    )
    field.annotate(
        "UGC 8266",
        ((hx - x0) * p + 4, (hy - y0) * p - 3),
        xytext=(26, -37),
        ha="center",
        arrowprops={"arrowstyle": "-", "lw": 0.9},
    )
    field.plot([-31, -21], [-36, -36], lw=1.5, color="black")
    field.text(-26, -34.5, r"$10^{\prime\prime}$", ha="center", va="bottom")
    field.text(-34, 14, "N up, E left", ha="left", va="top", fontsize=9)
    field.set(xticks=[], yticks=[], title="(a) Pan-STARRS $i$ band")
    for ax, label, fname, col in [
        (scan19, "(c) Field 19", OUT / "angles.csv", color),
        (scan3, "(d) Field 3", ROOT / "search150/output/faint_transits.csv", "#65468a"),
    ]:
        data = pd.read_csv(fname)
        co, pred, r2 = regression(data)
        np.testing.assert_allclose(pred, data.fit_mag, atol=1.0e-7, rtol=0)
        mid = data.g_mag.mean()
        angles = np.linspace(0, 180, 361)
        a = 2 * np.deg2rad(angles)
        ax.scatter(
            data.angle,
            data.g_mag - mid,
            s=16,
            facecolors="none",
            edgecolors="0.15",
            lw=0.75,
        )
        ax.plot(
            angles,
            co[0] + co[1] * np.sin(a) + co[2] * np.cos(a) - mid,
            color=col,
            lw=1.55,
        )
        ax.set(
            xlabel="Gaia scan angle (deg)",
            ylabel=r"$G-\langle G\rangle$ (mag)",
            ylim=(0.32, -0.285),
            xticks=np.arange(0, 181, 30),
            xlim=(-3, 183),
            title=f"{label}, {len(data)} transits",
        )
        assert (data.g_mag - mid).between(-0.275, 0.31).all()
        ax.text(
            0.5,
            0.045,
            r"$\Delta G_{\rm pp}=$"
            + f"{2*np.linalg.norm(co[1:]):.3f} mag    "
            + r"$R^2=$"
            + f"{r2:.3f}",
            ha="center",
            va="bottom",
            transform=ax.transAxes,
        )
    df = pd.read_csv(OUT / "profiles.csv")
    df = df[df.ok & (df.bg1 == 3) & (df.order == 1)]
    for j, k in enumerate(["ps1_g", "ps1_r", "ps1_i", "north_r"]):
        part = df[df.image == k]
        s = part[~part.target]
        xx = np.linspace(-0.16, 0.16, len(s))
        ap.scatter(
            xx + j,
            s.conc,
            color="0.40",
            facecolors="none",
            s=15,
            lw=0.8,
            label="Stars" if j == 0 else None,
        )
        ap.scatter(
            j,
            part[part.target].conc.values[0],
            s=35,
            marker="D",
            color=color,
            zorder=4,
            label="Field 19" if j == 0 else None,
        )
    ap.set(
        xlim=(-0.5, 3.5),
        xticks=range(4),
        xticklabels=["PS1 $g$", "PS1 $r$", "PS1 $i$", "Legacy $r$"],
        ylabel=r"$F(<1^{\prime\prime})\,/\,F(<2^{\prime\prime})$",
        title="(b) Field 19 light concentration",
        ylim=(0.6, 0.822),
    )
    ap.legend(loc="upper center", ncol=2, handletextpad=0.2, columnspacing=1)
    ap.set_xlabel("Image after local background subtraction")
    for ax in [scan19, scan3, ap]:
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        if ax != ap:
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    fig.savefig(DEST / "fig3-candidates.png", dpi=175)
    fig.savefig(
        DEST / "fig3-candidates.pdf",
        metadata={"Author": "Anonymous", "CreationDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
