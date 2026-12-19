"""Exploratory concentration check. No classification or physical size fit."""
from look import *
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates
from scipy.stats import median_abs_deviation as mad

images = ["ps1_g", "ps1_r", "ps1_i", "north_r"]
names = ["Pan-STARRS $g$", "Pan-STARRS $r$", "Pan-STARRS $i$", "Legacy North $r$"]


def surface(x, y, v, ri, ro, order):
    use = (np.hypot(x, y) >= ri) & (np.hypot(x, y) < ro) & np.isfinite(v)
    design = [x * 0 + 1, x, y]
    if order == 2:
        design.extend([x * x, x * y, y * y])
    A = np.stack(design, axis=-1)
    for _ in range(5):
        beta = np.linalg.lstsq(A[use], v[use], rcond=None)[0]
        resid = v - A @ beta
        rms = mad(resid[use], scale="normal")
        use = use & (abs(resid) < 3 * rms)
    return resid, rms


def profile(im, w, p, row, r1=3.0, r2=5.0, order=1):
    x0, y0 = w.world_to_pixel_values(row.ra, row.dec)
    n = int(np.ceil(7 / p))
    ix, iy = int(round(float(x0))), int(round(float(y0)))
    if not (n <= ix < im.shape[1] - n and n <= iy < im.shape[0] - n):
        return
    v = im[iy - n : iy + n + 1, ix - n : ix + n + 1].astype(float)
    y, x = np.mgrid[-n : n + 1, -n : n + 1] * p
    xx = x + (ix - x0) * p
    yy = y + (iy - y0) * p
    if not np.isfinite(v[np.hypot(xx, yy) < 2.6]).all():
        return
    for _ in range(2):
        data, rms = surface(xx, yy, v, r1, r2, order)
        keep = np.hypot(xx, yy) < 1.65
        xv, yv, z = xx[keep], yy[keep], data[keep]
        peak = z.max()

        def err(a):
            amp, xc, yc, sigma = a
            return (
                amp * np.exp(-((xv - xc) ** 2 + (yv - yc) ** 2) / (2 * sigma**2))
                - z / peak
            )

        fit = least_squares(
            err, [1, 0, 0, 0.6], bounds=([0, -0.85, -0.85, 0.24], [2, 0.85, 0.85, 1.35])
        )
        A, dx, dy, sig = fit.x
        xx -= dx
        yy -= dy
    dist = np.hypot(xx, yy)
    # Fractional pixels from a uniform 12 by 12 subpixel grid.
    inside = dist < 2.5
    subs = (np.arange(12) + 0.5) / 12 - 0.5
    dx, dy = np.meshgrid(subs, subs)
    rad = np.hypot(xx[inside, None] + p * dx.ravel(), yy[inside, None] + p * dy.ravel())
    flux = [
        (data[inside] * (rad < r).mean(axis=1)).sum() for r in [0.75, 1, 1.5, 2, 2.25]
    ]
    f075, f1, f15, f2, f225 = flux
    off = np.hypot(xx[n, n] - (ix - x0) * p, yy[n, n] - (iy - y0) * p)

    # Gaussian core ellipticity relative to the local stellar population.
    # x increases to the west, y north in these nearly axis-aligned cutouts.
    def residual(par):
        amp, cx, cy, s1, s2, cor = par
        east = (-xv - cx) / s1
        north = (yv - cy) / s2
        return (
            amp
            * np.exp(
                -0.5
                * (east**2 - 2 * east * north * cor + north**2)
                / (1 - cor**2)
            )
            - z / peak
        )

    step = least_squares(
        residual,
        [A, -fit.x[1], fit.x[2], sig, sig, 0],
        bounds=([0, -0.85, -0.85, 0.2, 0.2, -0.85], [2, 0.85, 0.85, 1.6, 1.6, 0.85]),
    )
    a, b, rho = step.x[-3:]
    q = (b * b - a * a) / (b * b + a * a)
    u = (2 * a * b * rho) / (b * b + a * a)
    out = dict(
        sid=row.SOURCE_ID,
        dist=row.dist,
        target=row.target,
        G=row.phot_g_mean_mag,
        pmstat=row.Smu,
        bg1=r1,
        bg2=r2,
        order=order,
        offset=off,
        snr_peak=peak / rms,
        core_fwhm=sig * 2.35482,
        f1=f1,
        f2=f2,
        conc=f1 / f2,
        small=f075 / f15,
        large=f1 / f225,
        q=q,
        u=u,
        major_pa=np.degrees(np.arctan2(u, q) / 2) % 180,
    )
    return out


def run():
    d = cat()
    entries = []
    for k in images:
        im, w, p = load(k)
        for b in [(3, 5, 1), (2.5, 4, 1), (4, 6, 1), (3, 5, 2)]:
            for row in d.itertuples():
                result = profile(im, w, p, row, *b)
                if result:
                    entries.append(dict(image=k, **result))
    df = pd.DataFrame(entries)
    df["ok"] = (df.snr_peak >= 10) & (df.offset < 0.75) & (df.f2 > 0)
    df.to_csv(OUT / "profiles.csv", index=False, float_format="%.9g")
    print("Rows selected: peak/rms >= 10, centroid <0.75 arcsec, positive outer flux")
    for k in images:
        sub = df[(df.image == k) & df.ok]
        for b, z in sub.groupby(["bg1", "bg2", "order"]):
            u = z[z.target].iloc[0]
            others = z[~z.target]
            print(
                k,
                b,
                len(others),
                *(
                    round(x, 3)
                    for x in [
                        u.conc,
                        others.conc.min(),
                        others.conc.median(),
                        others.conc.max(),
                        u.core_fwhm,
                        others.core_fwhm.median(),
                        others.core_fwhm.max(),
                    ]
                )
            )
    return df


if __name__ == "__main__":
    run()
