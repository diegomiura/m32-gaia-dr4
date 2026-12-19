"""Check the pilot magnitude limit retrospectively and fit the field 3 light curve."""
import numpy as np
import pandas as pd
from get_faint import ROOT, HERE, CACHE, source, verify
from scan150 import propagated_check, write
from analyze import analyze, match, read_scans, reference
from audit import verify_matches
from plots import mpl, plt, save, AutoMinorLocator


def quality_by_magnitude():
    # Start before imposing the G cut. Neither the value of the measured
    # motion nor its consistency with zero is a quality requirement here.
    types = {'source_id': str, 'objID': str}
    ce = pd.read_csv(ROOT / 'validation/output/ce_window.csv', dtype=types)
    ps = pd.read_csv(HERE / 'output/sources.csv', dtype=types)
    ps = ps[ps.pass_optical].copy()
    assert (len(ce), len(ps)) == (122, 119)
    audit, bins = [], []
    for label, d, target, expected in [
        ('CZ15', ce, 'usable', [(11,11), (32,37), (18,28), (1,15), (0,23)]),
        ('SDSS point sources', ps, 'pass_usable', [(73,73), (12,12), (15,15), (13,18), (0,1)]),
    ]:
        sel = (d['unique'].eq(True) & d.unreliable_g_photometry.eq(False)
               & np.isfinite(d.phot_g_mean_mag) & (d.phot_g_mean_mag >= 0))
        assert not d.loc[~sel, target].any()
        d = d.loc[sel].copy()
        assert d.source_id.is_unique and d.source_id.notna().all()
        rho = d.pmra_pmdec_corr
        x, y = d.pmra / d.pmra_error, d.pmdec / d.pmdec_error
        mu2 = x**2 + (y - rho*x)**2 / (1 - rho**2)
        pi = (d.parallax - d.tentative_parallax_bias) / d.parallax_error
        good = (d.unreliable_astrometry.eq(False)
                & d.astrometry_origin.eq('all_source_astrometry')
                & d.astrometric_params.isin([31,95])
                & d[['pmra_error','pmdec_error','parallax_error']].gt(0).all(axis=1)
                & rho.abs().lt(1) & np.isfinite(mu2) & np.isfinite(pi))
        assert (good == d.reliable).all()
        assert ((good & (d.phot_g_mean_mag <= 20.5)) == d[target]).all()
        np.testing.assert_allclose(np.sqrt(mu2[good]), d.pm_sig[good], atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(pi[good], d.plx_sig[good], atol=1e-6, rtol=1e-6)
        edges = [0,19.5,20,20.5,21,np.inf]
        intervals = ['[0,19.5]', '(19.5,20]', '(20,20.5]', '(20.5,21]', '(21,inf)']
        group = pd.cut(d.phot_g_mean_mag, edges, labels=intervals, include_lowest=True)
        assert group.notna().all()
        for name, pair in zip(intervals, expected, strict=True):
            mask = group.eq(name)
            count, size = int(good[mask].sum()), int(mask.sum())
            assert (count, size) == pair
            bins.append(dict(sample=label, G_bin=name, astrometry_ok=count, total=size,
                             fraction=count/size))
        audit.append(pd.DataFrame(dict(sample=label, source_id=d.source_id, G=d.phot_g_mean_mag,
                                       G_bin=group, astrometry_ok=good, primary_usable=d[target])))
    report = pd.DataFrame(bins)
    print(report.to_string(index=False))
    write(report, 'magnitude_bins')
    write(pd.concat(audit, ignore_index=True), 'magnitude_audit')


def compare_plot(ref, faint, visits):
    """Same axes and centering convention, with the fit evaluated over a full cycle."""
    first = pd.read_csv(ROOT/'field19/output/angles.csv', dtype={'source_id':str})
    assert set(first.source_id)=={ref['source_id']}
    mpl.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix',
                         'font.size':10,'axes.titlesize':11,'pdf.fonttype':42,
                         'xtick.direction':'in','ytick.direction':'in','xtick.top':True,
                         'ytick.right':True})
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.0, 3.0))
    fig.subplots_adjust(left=.103, right=.98, bottom=.19, top=.865, wspace=.09)
    for ax, name, data, fit in zip(axes, ['Near UGC 8266', 'Field 3'],
                                   [first,visits], [ref,faint], strict=True):
        v = data.dropna(subset=['angle','g_mag'])
        assert len(v)==fit['n']
        def model(deg):
            x = np.deg2rad(2*deg)
            return fit['a'] + fit['b']*np.sin(x) + fit['c']*np.cos(x)
        np.testing.assert_allclose(model(v.angle), v.fit_mag, atol=1.e-7, rtol=0)
        mid = v.g_mag.mean()
        angle = np.linspace(0,180,361)
        ax.scatter(v.angle, v.g_mag-mid, s=10, lw=0, c='0.15', alpha=.83)
        ax.plot(angle, model(angle)-mid, color='#b53519', lw=1.35)
        ax.set(title=f"{name}  ($N={len(v)}$)", xlim=(-3,183), xticks=np.arange(0,181,30),
               xlabel='Gaia scan angle (deg)')
        ax.xaxis.set_minor_locator(AutoMinorLocator(3))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.text(.5,.04, r'$\Delta G_{\rm pp}=$'+f"{fit['amplitude']:.3f} mag"+
                r'     $R^2=$'+f"{fit['R2']:.3f}", ha='center', transform=ax.transAxes)
    axes[0].set(ylabel=r'$G-\langle G\rangle$ (mag)', ylim=(.34,-.29))
    save(fig, 'fig-faint')


def faint_scan():
    verify()
    obj = source()
    sid = obj['source_id']
    scans = read_scans([CACHE/f'scan_00_{i}.csv' for i in (1,2)])
    visit = match(CACHE/f'epoch_{sid}.csv', scans, sid, float(obj['gaia_ra']), float(obj['gaia_dec']))
    fit = analyze(visit)
    fields = ['gaia_ra','gaia_dec','ref_epoch','pmra','pmdec','phot_g_mean_mag','R_kpc','pm_sig','plx_sig']
    meta = {k: float(obj[k]) for k in fields}
    df = pd.DataFrame([dict(source_id=sid, objID=obj['objID'], hostfield=int(obj['hostfield']),
                            **meta, **fit)])
    verify_matches(HERE, df, visit, raw_dir=CACHE)
    propagated_check(df, visit, scans, raw=CACHE)
    ref = reference()
    assert fit['status']=='ok' and fit['n_raw']==fit['n']==56 and fit['groups']==35
    assert fit['shared_rows']==0 and fit['n_8ccd']==55
    assert fit['amplitude'] < ref['amplitude'] and fit['R2'] < ref['R2']
    assert [round(fit[k],3) for k in ('amplitude','R2','amplitude_8ccd','R2_8ccd')]==[.036,.055,.034,.057]
    assert 0 < fit['cv'] < .001 and fit['cv_8ccd'] < 0
    print(df.T.to_string(header=False))
    write(df, 'faint_scan')
    write(visit, 'faint_transits')
    compare_plot(ref, fit, visit)


if __name__=='__main__':
    quality_by_magnitude()
    faint_scan()
