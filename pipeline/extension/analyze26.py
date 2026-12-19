"""Reproduce the later 14-host search and tabulate both cohorts, with no network calls."""
import os
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

from collect import A, F, ROOT, HERE, RAW, OUT, PILOT, IDS, hosts, collect, verify

os.environ.pop("PILOT_ONLINE", None)
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir())/"ce26-matplotlib"))
import analyze as P
import control_checks as controls
import run as pilot_run
import review

def read(name, folder=OUT):
    return pd.read_csv(folder/(name+'.csv'),dtype=IDS,low_memory=False)

def save(df,name):
    df.to_csv(OUT/(name+'.csv'),index=False,float_format="%.12g")

def process():
    h=hosts()
    # Fetch no new calibration objects. Read and verify the pilot responses before changing paths.
    A.RAW=ROOT/'pilot/raw'
    calib=P.diagnostics(A.gaia_spectra())
    stars=calib[calib['class']=='STAR']
    collect(h)
    P.OUT=controls.OUT=pilot_run.OUT=review.OUT=OUT
    review.RAW=RAW
    controls.hosts=lambda: h
    save(h,'hosts')
    opt=F.optical(h)
    frame=F.frame_data(h)
    assert set(opt.hostfield)==set(frame.hostfield)==set(h.field)
    assert opt.objID.is_unique
    assert F.dr4(h).source_id.is_unique
    area=P.areas(h,opt,frame)
    print("Frame coverage",area.frame_fraction.min(),area.frame_fraction.max())
    assert len(area)==28 and np.allclose(area.groupby('field').area_deg2.std(),0)
    audit,counts=P.select_fields(h,stars)
    pilot_run.catalogs(audit,area)
    controls.stress_test(stars)
    sens=review.checks(audit).copy()
    save(sens,'sensitivity')
    print('Sensitivity',sens.groupby(['region','reason']).size())
    cols=['region','hostfield','objID','source_id','R_kpc','phot_g_mean_mag','pm_sig','plx_sig','fit_pct','star_p95','class','spec_z','loss']
    print("Objects reaching the spectrum step:")
    print(audit.loc[audit.gaia_pass,cols].to_string(index=False))
    print("Pilot optical criteria met, no usable astrometry:")
    print(audit.loc[audit.baseline & ~audit.astrometry_pass].groupby(['region','loss']).size())
    print("Minimum motion statistic:", audit.loc[audit.astrometry_pass].groupby('region').pm_sig.min())
    assert not audit.selected.any() or audit.loc[audit.selected,'review'].all()
    assert not set(sens.objID)&set(audit.loc[audit.selected,'objID'])
    assert not audit.loc[audit.selected,'spec_conflict'].any()
    assert not audit.loc[audit.selected,'known'].any()
    for col in ['objID','source_id','specObjID']:
        assert read('field_audit')[col].fillna('').tolist()==audit[col].fillna('').tolist()
    for kind,filename in [('host','candidates'),('sky','comparison')]:
        assert counts[kind].is_monotonic_decreasing
        assert counts[kind].iloc[-1]==len(read(filename))
    return h,area,audit,counts

def overlaps(new):
    checks=[]
    for name,folder in [('field_audit',PILOT)]+[(n, ROOT/'validation/output') for n in
        ['references','galaxies','star_quasar','validation_full']]:
        old=read(name,folder)
        _,sep,_=A.coords(new).match_to_catalog_sky(A.coords(old))
        row=dict(previous=name,previous_rows=len(old),new_rows=len(new),
                 separation_min_arcsec=min(sep.arcsec),within_2arcsec=int((sep.arcsec<=2).sum()))
        for key in ['objID','source_id']:
            row[key+'_overlap']=len(set(new[key].dropna()) & set(old[key].dropna()))
        checks.append(row)
    checks=pd.DataFrame(checks)
    print(checks.to_string(index=False))
    save(checks,'overlap_checks')
    assert not checks[['objID_overlap','source_id_overlap','within_2arcsec']].to_numpy().any()

def combined():
    frames={}
    for name in ['hosts','by_field','field_audit','candidates','comparison']:
        parts=[]
        for cohort,folder in [('pilot',PILOT),('extension',OUT)]:
            d=read(name,folder).drop(columns='within_bin',errors='ignore')
            d.insert(0,'cohort',cohort)
            parts.append(d)
        assert parts[0].columns.equals(parts[1].columns)
        frames[name]=pd.concat(parts,ignore_index=True)
        save(frames[name],name+'_26')
    o=frames['field_audit']
    h=frames['hosts']
    area=frames['by_field']
    assert h.field.tolist()==list(range(1,27)) and h.objID.is_unique
    assert o.objID.is_unique and o.host_objID.eq(o.hostfield.map(h.set_index('field').objID)).all()
    assert o.loc[o.astrometry_pass,'source_id'].is_unique
    assert len(area)==52 and not area.duplicated(['field','region']).any()
    assert np.allclose(area.groupby('field').area_deg2.std(),0)
    assert area.frame_fraction.between(0,1).all()
    assert (A.coords(h).match_to_catalog_sky(A.coords(h),nthneighbor=2)[1].deg>.4).all()
    assert ((F.C2/h.scale+65)/3600<.2).all()
    for name in ['objID','host_objID','source_id','specObjID']:
        assert o[name].fillna('').tolist()==read('field_audit_26')[name].fillna('').tolist()
    overlaps(o[o.cohort=='extension'])
    # Recompute motion and parallax from the individual measurements.
    t=o[o.astrometry_pass]
    v=t[['pmra','pmdec']].to_numpy(float)
    e=t[['pmra_error','pmdec_error']].to_numpy(float)
    cov=e[:,:,None]*e[:,None,:]
    cov[:,0,1]*=t.pmra_pmdec_corr.to_numpy()
    cov[:,1,0]=cov[:,0,1]
    s2=np.einsum('ni,nij,nj->n',v,np.linalg.inv(cov),v)
    np.testing.assert_allclose(s2,t.pm_sig**2,rtol=1e-5)
    sp=(t.parallax-t.tentative_parallax_bias)/t.parallax_error
    np.testing.assert_allclose(sp,t.plx_sig,rtol=1e-5,atol=1e-6)
    assert np.array_equal((s2<25)&(abs(sp)<5),t.gaia_pass)
    assert o.loc[o.baseline & o.matched,'gaia_sep_as'].le(1).all()
    # Reconstruct each cumulative count from the first recorded reason for loss.
    counts=read('counts',PILOT).merge(read('counts'),on='stage',suffixes=('_pilot','_extension'),validate='1:1')
    index={s:i for i,s in enumerate(list(counts.stage)+['selected'])}
    assert o.loss.isin(index).all()
    for reg in ['host','sky']:
        counts[reg+'_all']=counts[reg+'_pilot']+counts[reg+'_extension']
        for cohort in ['pilot','extension','all']:
            sub=o[(o.region==reg)&((cohort=='all')|(o.cohort==cohort))]
            loss=sub.loss.map(index)
            assert counts[reg+'_'+cohort].tolist()==[int((loss>i).sum()) for i in range(len(counts))]
        cat=frames['candidates' if reg=='host' else 'comparison']
        assert counts[reg+'_all'].iloc[-1]==len(cat)
    save(counts,'counts_26')
    print(counts.to_string(index=False))
    low=area.loc[area.frame_fraction<.90,'field'].unique()
    print('Below 90% in either region:',low)
    print('Observed primary sources outside modeled frames:',o.loc[~o.footprint].groupby(['hostfield','region']).size())
    rows=[]
    for label in ['pilot','extension','all','extension_above90','all_above90']:
        a=area if label.startswith('all') else area[area.cohort==label.split('_')[0]]
        if label.endswith('above90'):
            a=a[~a.field.isin(low)]
        for region,b in a.groupby('region'):
            s=o[(o.region==region)&o.hostfield.isin(b.field)]
            u=s[s.astrometry_pass]
            for col,flag in [('primary','type'),('optical','baseline'),('usable','astrometry_pass'),('quiet','gaia_pass'),('selected','selected')]:
                expected=s.groupby('hostfield')[flag].count() if flag=='type' else s.groupby('hostfield')[flag].sum()
                assert np.array_equal(b[col].to_numpy(),b.field.map(expected).fillna(0).to_numpy())
            rows.append(dict(sample=label,region=region,fields=len(b),area_deg2=b.area_deg2.sum(),
                usable_deg2=b.usable_deg2.sum(),frame_min=b.frame_fraction.min(),primary=len(s),
                optical=s.baseline.sum(),usable=len(u),unclassified=s.baseline.sum()-len(u),
                pm_ge5=u.pm_sig.ge(5).sum(),min_pm_sig=u.pm_sig.min(),quiet=u.gaia_pass.sum(),
                review=u.review.sum(),selected=u.selected.sum()))
    rows=pd.DataFrame(rows)
    save(rows,'summary_26')
    print(rows.to_string(index=False))
    missing=o[(o.region=='host')&o.baseline&~o.astrometry_pass]
    assert missing.phot_g_mean_mag.gt(20.5).all()
    save(missing[['cohort','hostfield','objID','source_id','ra','dec','R_kpc','gr','ri','Mr_if_host',
        'phot_g_mean_mag','loss','class','spec_z','zWarning']],'unclassified_26')
    save(o[o.gaia_pass],'motion_compatible_26')

if __name__=='__main__':
    process()
    combined()
