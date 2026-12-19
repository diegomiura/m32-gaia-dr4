from astropy.io import fits
from astropy.wcs import WCS
from astropy.table import Table
from astropy.coordinates import SkyCoord
from astropy.wcs import FITSFixedWarning
import warnings

warnings.simplefilter("ignore", FITSFixedWarning)
from pathlib import Path
import numpy as np
import pandas as pd
import os

os.environ.setdefault("MPLCONFIGDIR", str(Path(".mplconfig").resolve()))
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from astropy.visualization import AsinhStretch, ImageNormalize

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
OUT = HERE / "output"


def load(name):
    img, hd = fits.getdata(RAW / (name + ".fits"), header=True)
    w = WCS(hd)
    pix = 3600 * np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))
    return img, w, pix


def cat():
    d = Table.read(
        HERE.parent / "extension/raw/fields.vot", format="votable"
    ).to_pandas()
    d["target"] = d.SOURCE_ID == 1467818890319461120
    d["dist"] = (
        SkyCoord(d.ra, d.dec, unit="deg")
        .separation(SkyCoord(197.848188, 34.42536539, unit="deg"))
        .arcsec
    )
    u = d.pmra / d.pmra_error
    v = d.pmdec / d.pmdec_error
    rho = d.pmra_pmdec_corr
    d["Smu"] = np.sqrt((u * u + v * v - 2 * rho * u * v) / (1 - rho**2))
    d = (
        d[
            d.target
            | (
                d.dist.lt(250)
                & d.Smu.ge(10)
                & d.ruwe.lt(1.4)
                & d.unreliable_astrometry.eq(False)
                & d.unreliable_g_photometry.eq(False)
                & d.phot_g_mean_mag.between(16.5, 20.5)
            )
        ]
        .sort_values("dist")
        .copy()
    )
    return d


if __name__ == "__main__":
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, key in zip(axes, ["ps1_i", "ps1_r", "north_r"]):
        a, w, p = load(key)
        x, y = w.world_to_pixel_values(197.848188, 34.42536539)
        sub = a[
            int(y) - int(44 / p) : int(y) + int(30 / p),
            int(x) - int(37 / p) : int(x) + int(37 / p),
        ]
        sigma = np.nanmedian(abs(a - np.nanmedian(a))) * 1.483
        ax.imshow(
            sub,
            origin="lower",
            norm=ImageNormalize(
                vmin=-2 * sigma, vmax=np.nanmax(sub), stretch=AsinhStretch(0.01)
            ),
            extent=[-37, 37, -44, 30],
            cmap="gray_r",
        )
        ax.set_title(key)
        c = cat()
        xx, yy = w.world_to_pixel_values(c.ra, c.dec)
        ax.plot((xx - x) * p, (yy - y) * p, "o", mec="r", mfc="none", ms=10)
        ax.set_xlim(-37, 37)
        ax.set_ylim(-44, 30)
    fig.tight_layout()
    fig.savefig(OUT / "inspect.png", dpi=110)
