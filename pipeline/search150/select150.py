"""Recreate one catalog out to 150 kpc from the two original sets of queries."""
import os
from pathlib import Path
import sys
import tempfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'search150/output'
sys.path.insert(0, str(ROOT / 'extension'))
import collect
import analyze as pilot
from collect import A, F, IDS


def save(d, name):
    d.to_csv(OUT / (name + '.csv'), index=False, float_format='%.12g')


def run():
    os.environ.pop('PILOT_ONLINE', None)
    OUT.mkdir(exist_ok=True)
    # Rerun the original SDSS and Gaia matches before any filtering by radius.
    samples = pilot.diagnostics(A.gaia_spectra())
    stars = samples[samples['class'].eq('STAR')]
    with tempfile.TemporaryDirectory() as wd:
        F.OUT = Path(wd)
        a = pilot.field_measurements(F.hosts(), stars)
    hosts = collect.hosts()
    collect.configure()
    b = pilot.field_measurements(hosts, stars)
    d = pd.concat([a,b], ignore_index=True)
    d = d[d.R_kpc.le(150)].copy()
    assert d.objID.is_unique and d.hostfield.nunique() == 26
    d = d.drop(columns='region').sort_values(['hostfield','R_kpc']).reset_index(drop=True)
    inner = d.R_kpc.lt(25)
    steps = [
        ('SDSS primary point sources', d.type.eq(6)),
        ('Frame coverage and bright-star masks', d.footprint & d.outside_mask),
        ('Clean and precise photometry',d.good_optical),
        ('Colors and inferred luminosity', d.plausible),
        ('Gaia match within one arcsec', d.matched),
        ('Unique Gaia match',d.unique),
        ('Reliable mean G at most 20.5',d.valid_g.eq(True)),
        ('Usable astrometry',d.reliable.eq(True)),
        ('Proper motion and parallax cuts', d.quiet.eq(True)),
        ('No spectral conflict or known cE', ~d.spec_conflict & ~d.known)]
    keep = pd.Series(True, index=d.index)
    columns = ['point','area','quality','optical','matched_1','unambiguous','brightness','usable','low_motion','target']
    d['first_exclusion'] = 'retained'
    rows = []
    for (label, rule), name in zip(steps, columns, strict=True):
        d.loc[keep & ~rule, 'first_exclusion'] = label
        keep &= rule
        d['pass_'+name] = keep.copy()
        rows.append([label, keep.sum(), (keep & inner).sum(), (keep & ~inner).sum()])
    counts = pd.DataFrame(rows, columns=['criterion','within150','below25','from25to150'])
    # Compare with the original cumulative data and the two radial audits.
    prev = pd.read_csv(ROOT/'extension/output/counts_26.csv')
    assert counts.from25to150.tolist() == prev.host_all.tolist()[:len(rows)]
    checks = pd.concat([pd.read_csv(ROOT / k / 'output/radius_quality_audit.csv', dtype=IDS)
                        for k in ('pilot','extension')])
    seed = checks[checks.clean.eq(1)]
    optical = d[d.pass_optical]
    assert set(seed.objID)==set(optical.objID) and len(optical)==119
    assert set(seed.source_id)==set(optical.source_id) and optical.source_id.is_unique
    assert (d.loc[d.pass_optical & ~d.pass_usable, 'phot_g_mean_mag']>20.5).all()
    u = d[d.pass_usable]
    assert len(u) == 100
    # Independently check the two-dimensional motion and signed parallax.
    e = u[['pmra_error','pmdec_error']].to_numpy()
    cov = e[:,:,None]*e[:,None,:]
    cov[:,0,1] *= u.pmra_pmdec_corr.to_numpy()
    cov[:,1,0] = cov[:,0,1]
    v = u[['pmra','pmdec']].to_numpy()
    sm = np.sqrt(np.einsum('ij,ijk,ik->i',v,np.linalg.inv(cov),v))
    sp = (u.parallax-u.tentative_parallax_bias)/u.parallax_error
    np.testing.assert_allclose(sm,u.pm_sig,rtol=1e-6)
    np.testing.assert_allclose(sp,u.plx_sig)
    assert np.array_equal((sm<5)&(abs(sp)<5),u.pass_low_motion)
    assert (sm>=5).sum()==99 and (sp>=5).sum()==35
    assert u.loc[u.pass_target,'source_id'].tolist()==['1467818890319461120']
    assert not (d.pass_target & d.high_fit_residual.eq(True)).any()
    assert not (d.pass_target & ~inner).any()
    assert np.all(d.loc[inner & d.pass_optical,'R_kpc']>16)
    assert d.loc[u.index,'specObjID'].isna().all()
    print(counts.to_string(index=False))
    print('Motion floor', min(sm[sm>=5]), 'optical PSF width', optical.psfWidth_r.median())
    print('Locations with R<10 kpc',len(d[d.R_kpc<10]))
    save(d,'sources')
    save(counts,'counts')
    cols = ['hostfield','host_objID','host_z','objID','source_id','ra','dec','R_kpc','r0','gr','ri','Mr_if_host',
            'phot_g_mean_mag','pm_sig','plx_sig','fit_pct','star_p95','pass_usable','pass_target','first_exclusion']
    save(optical[cols],'optical')
    save(u[u.pass_target][cols],'candidate')

if __name__ == '__main__':
    run()
