"""Extend the existing 95 fits and compare all four groups with SDSS J131123.56+342531.3."""
from get_inner import verify, sample, RAW, ROOT, OUT, HERE
from analyze import analyze, match, read_scans, reference, summaries
from audit import verify_matches, vectors, read
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, str(ROOT/'pm_scans'))
from pm_analyze import counts

def write(t, name):
    t.to_csv(OUT/(name+'.csv'), index=False, float_format='%.12g')

def propagated_check(d, visits, scans, raw=RAW):
    # Independent positional check following pm_scans/pm_audit.py.
    scans = scans.drop_duplicates().sort_values("time").reset_index(drop=True)
    t = scans.time.to_numpy()
    xyz = vectors(scans.ra, scans.dec)
    largest_shift = 0.0
    nchange = 0
    for r in d.itertuples():
        z = visits[(visits.reason == "used") & (visits.source_id == r.source_id)]
        # Read time at full precision from the input file for this check.
        phot = (
            read(raw / f"epoch_{r.source_id}.csv")
            .set_index("transit_id")
            .loc[z.transit_id]
        )
        tt = phot.g_obs_time.to_numpy()
        dt = 2000.0 + (tt + 2455197.5 - 2451545.0) / 365.25 - r.ref_epoch
        shift = dt * np.hypot(r.pmra, r.pmdec) / 1000
        largest_shift = max(largest_shift, np.max(np.abs(shift)))
        aa = r.gaia_ra + dt * r.pmra / 3.6e6 / np.cos(np.radians(r.gaia_dec))
        bb = r.gaia_dec + dt * r.pmdec / 3.6e6
        p = vectors(aa, bb)
        lo, hi = np.searchsorted(t, [tt - 120 / 86400, tt + 120 / 86400])
        ix = [
            a + np.argmin(((xyz[a:b] - pos) ** 2).sum(axis=1))
            for a, b, pos in zip(lo, hi, p)
        ]
        tab = scans.iloc[ix]
        nchange += np.count_nonzero(
            (tab.fov.to_numpy() != z.fov.to_numpy())
            | (np.abs(tab.time.to_numpy() - z.pointing_bjd.to_numpy()) > 1.0e-8)
        )
    print(
        "Maximum proper-motion displacement in arcsec",
        largest_shift,
        "assignments changed",
        nchange,
    )
    assert nchange == 0

def main():
    verify()
    ref = reference()
    scan = read_scans([RAW / f'scan_00_{k}.csv' for k in (1,2)])
    original = pd.read_csv(ROOT/'pm_scans/output/rejected_scans.csv',dtype={'objID':str,'source_id':str})
    assert len(original)==95
    fits, visits = [], []
    for s in sample():
        sid = s['source_id']
        table = match(RAW / f'epoch_{sid}.csv', scan, sid, float(s['gaia_ra']),float(s['gaia_dec']))
        row = {k:s[k] if k in ['source_id','objID'] else float(s[k]) for k in original.columns[:14]}
        row['hostfield']=int(row['hostfield'])
        row.update(analyze(table))
        fits.append(row)
        visits.append(table)
    new = pd.DataFrame(fits)
    measurements = pd.concat(visits, ignore_index=True)
    verify_matches(HERE, new, measurements)
    propagated_check(new, measurements, scan)
    new['in_local_eight'] = new.source_id.isin(pd.read_csv(ROOT/'field19/output/scan_comparison.csv',dtype=str).sid.iloc[1:])
    new['within_half_mag'] = (new.median_g-ref['median_g']).abs() <= 0.5
    for k in ['amplitude','R2','cv']:
        new[k+'_ge_field19'] = new[k]>=ref[k]
    new['both_ge_field19'] = new.amplitude_ge_field19 & new.R2_ge_field19
    new['cv_positive'] = new.cv>0
    assert set(original)==set(new)
    d = pd.concat([original,new],ignore_index=True).sort_values(['hostfield','R_kpc'])
    src = read(OUT/'optical.csv')
    rejected = src[src.pass_usable & (src.pm_sig>=5)]
    assert d.source_id.tolist()==rejected.source_id.tolist() and len(d)==99
    assert d.status.eq('ok').all() and d.source_id.is_unique and d.in_local_eight.sum()==2
    ce = read(ROOT/'ce_scans/output/published_scans.csv')
    spec = read(ROOT/'spec_scans/output/spectroscopic_scans.csv')
    assert len(set(ce.source_id)|set(spec.source_id)|set(d.source_id)|{ref['source_id']})==770
    groups = [('Published cEs',ce),('Rejected for proper motion',d),('Stars',spec[spec['class']=='STAR']),('Quasars',spec[spec['class']=='QSO'])]
    summary = pd.DataFrame([r for label,objs in groups for r in counts(label,objs,ref)])
    assert summary.n_objects.eq(summary.n_fit).all()
    write(summary,'comparison')
    write(summaries(d,ref),'summary')
    write(new,'added_scans')
    write(measurements,'added_transits')
    write(d,'rejected_scans')
    print(new[['hostfield','source_id','n_raw','n','amplitude','R2','cv','groups','within_half_mag']].to_string(index=False))
    print(d[['n_raw','n','median_g','groups','amplitude','R2','cv','max_dt_s','max_sep_deg','shared_rows']].agg(['min','median','max','sum']).to_string())
    print(summary[summary.method.eq('all G')].to_string(index=False))

if __name__=='__main__':
    main()
