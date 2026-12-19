"""Recompute distances, eligibility and descriptive results used by the manuscript."""
from pathlib import Path
import os
from scipy.integrate import quad
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'paper_review/output'
OUT.mkdir(exist_ok=True)
def read(rel):
    return pd.read_csv(ROOT/(rel+'.csv'),dtype={k:str for k in ['objID','source_id','specObjID','host_objID','ls_id','ce_source_id','other_source_id']},low_memory=False)
def save(df,name):
    df.to_csv(OUT/(name+'.csv'),index=False,float_format='%.12g')
def close(a,b,**kw):
    np.testing.assert_allclose(a,b,**kw)
def eq(a,b):
    np.testing.assert_array_equal(a,b)
def dist(z):
    # Independent flat, pressureless matter + Lambda integrals, in Mpc.
    dc=299792.458/70*quad(lambda t:1/np.sqrt(.3*(1+t)**3+.7),0,z)[0]
    return dc/(1+z),dc*(1+z)
def project():
    q=read('pilot/output/projections')
    h=read('extension/output/hosts_26')
    for f in [q,h]:
        da,dl=np.array([dist(z) for z in f.z]).T
        close(da,f.DA_Mpc,rtol=1e-8)
        if f is h:
            close(5*np.log10(dl)+25,f.DM,atol=1e-8)
            close(f.petroMag_r-f.extinction_r-5*np.log10(dl)-25,f.Mr_proxy,atol=1e-7)
            close(da*1e3*np.pi/648000,f.scale,rtol=1e-8)
            continue
        theta=648000/np.pi*f.re_kpc/(1000*da)
        g=f.Mg+5*np.log10(dl)+25
        close(dl,f.DL_Mpc,rtol=1e-8)
        close(theta,f.theta_e_as,rtol=2e-8)
        close(g,f.g_pred,atol=1e-7)
        eq((2*theta<=1.4)&(g<=22.2),f.overlap)
        eq((2*theta<=.7)&(g<=22.2),f.strict)
    assert len(q)==1183 and q.name.nunique()==13 and q.z.nunique()==91
    grid=q.groupby('z')[['small','bright','overlap','strict']].sum()
    eq(grid.values,read('pilot/output/distance')[grid.columns].values)
    w=grid.loc[.03:.05]
    eq([w.overlap.min(),w.overlap.max(),w.strict.min(),w.strict.max()],[8,11,2,3])
    print('Projection example',q[(q.name=='GMP3308') & (q.z==.04)].to_string(index=False))
    return h
def audit_fields(h):
    a=read('extension/output/field_audit_26')
    # Reconstruct angular separations using the haversine formula.
    rad=np.deg2rad
    x=np.sin(rad(a.dec-a.host_dec)/2)**2+np.cos(rad(a.dec))*np.cos(rad(a.host_dec))*np.sin(rad(a.ra-a.host_ra)/2)**2
    r=2*np.arcsin(np.sqrt(x))*1000*a.hostfield.map(h.set_index('field').DA_Mpc)
    close(r,a.R_kpc,rtol=0,atol=.001)
    outer=np.sqrt(250**2+150**2-25**2)
    eq(r.between(25,150),a.region.eq('host'))
    eq(r.between(250,outer),a.region.eq('sky'))
    optical=a.type.eq(6)&a.footprint&a.outside_mask&a.clean.eq(1)&a.psfMag_r.lt(21)
    for band in 'gri':
        m=a['psfMag_'+band]-a['extinction_'+band]
        optical &= m.between(0,30)&a['psfMagErr_'+band].between(0,.15,inclusive='neither')
        close(m,a[band+'0'],atol=1e-5)
    eq(optical,a.good_optical & a.footprint & a.outside_mask)
    color=(a.g0-a.r0).between(.45,1.10)&(a.r0-a.i0).between(.1,.6)&(a.r0-a.DM).between(-20,-15)
    eq(optical&color,a.baseline)
    unique=a.gaia_sep_as.le(1)&a.gaia_n2.eq(1)&~a.source_id.duplicated(False)
    eq(unique,a['unique'])
    take=a.baseline&unique&a.phot_g_mean_mag.between(0,20.5)&a.unreliable_g_photometry.eq(False)
    use=take&a.astrometry_origin.eq('all_source_astrometry')&a.astrometric_params.isin([31,95])&a.unreliable_astrometry.eq(False)
    use &= a[['parallax_error','pmra_error','pmdec_error']].gt(0).all(axis=1)&np.isfinite(a.pm_sig)&np.isfinite(a.plx_sig)
    eq(use,a.astrometry_pass)
    u=a[use]
    v=u[['pmra','pmdec']].to_numpy()
    e=u[['pmra_error','pmdec_error']].to_numpy()
    cov=e[:,:,None]*e[:,None,:]
    cov[:,0,1]*=u.pmra_pmdec_corr.to_numpy()
    cov[:,1,0]=cov[:,0,1]
    assert np.linalg.eigvalsh(cov).min()>0
    sm=np.sqrt(np.einsum('ni,nij,nj->n',v,np.linalg.inv(cov),v))
    sp=(u.parallax-u.tentative_parallax_bias)/u.parallax_error
    close(sm,u.pm_sig,rtol=1e-5)
    close(sp,u.plx_sig,rtol=1e-5,atol=1e-6)
    eq((sm<5)&(abs(sp)<5),u.gaia_pass)
    quiet=use&a.pm_sig.lt(5)&a.plx_sig.abs().lt(5)
    veto=a.zWarning.eq(0)&(a['class'].isin(['QSO','STAR'])|(299792.458*(a.spec_z-a.host_z)/(1+a.host_z)).abs().gt(1000))
    eq(veto,a.spec_conflict)
    a['diagnostic_only']=quiet&~veto&~a.known
    a['original']=a.diagnostic_only&a.fit_pct.gt(a.star_p95)
    eq(a.diagnostic_only,a.review)
    eq(a.original,a.selected)
    tab=read('extension/output/counts_26')
    rows=[]
    for region in ['host','sky']:
        for cohort in ['pilot','extension','all']:
            sel=a.region.eq(region)&(a.cohort.eq(cohort) if cohort!='all' else True)
            counts=[sum(sel&step) for step in [a.type.eq(6),a.footprint&a.outside_mask,optical,a.baseline,
                 a.baseline&a.matched,a.baseline&unique,take,use,quiet,a.diagnostic_only,a.original]]
            eq(counts,tab[region+'_'+cohort])
            rows.append([region,cohort,*counts[7:]])
    result=pd.DataFrame(rows,columns=['region','cohort','usable','motion_compatible','diagnostic_only','original'])
    print(result.to_string(index=False))
    save(result,'rule_comparison')
    cols=['cohort','hostfield','objID','source_id','region','R_kpc','baseline','astrometry_pass','gaia_pass','spec_conflict','known','fit_pct','star_p95','diagnostic_only','original']
    save(a[cols],'rule_audit')
    save(a[a.diagnostic_only&a.region.eq('host')][cols],'diagnostic_only_candidates')
    eq(a.loc[quiet,'objID'].tolist(),['1237662224075128989'])
    assert a.loc[quiet,'class'].iloc[0]=='QSO' and a.loc[quiet,'zWarning'].iloc[0]==0
    near=a.region.eq('host')
    assert not a.loc[near&use,'specObjID'].notna().any()
    assert a.loc[near&use,'pm_sig'].min()>17.8
    assert a.loc[near&use,'hostfield'].nunique()==26
    outside=near&optical&~color&unique&a.quiet.eq(True)&a.valid_g.eq(True)
    eq([outside.sum(),(outside&veto).sum(),(outside&a.gr.lt(.45)).sum()],[8,6,8])
    save(a[outside][cols+['gr','class','spec_z','zWarning']],'outside_color')
    f=read('submission_check/faint_check')
    assert set(f.objID)==set(a[near&a.baseline&~use].objID)
    eq(f.G21_check.value_counts().sort_index().values,[1,1,12,5])
    raw=pd.concat([read(k+'/output/radius_quality_audit') for k in ['pilot','extension']],ignore_index=True)
    inner=raw[(raw.zone=='inner')&raw.clean.eq(1)]
    eq([len(inner),inner.motion_ok.sum(),inner.pm_sig.ge(5).sum(),len(raw[raw.clean.eq(0)])],[5,1,4,1])
    aux=read('paper_review/output/supplementary_sources')
    eq(aux.objID,[f.loc[f.G21_check.eq('motion compatible'),'objID'].item(),inner.loc[inner.motion_ok,'objID'].item()])
    assert aux.fit_pct.eq(0).all() and aux.star_p95.eq(0).all()
    leg=read('paper_review/output/legacy').merge(read('paper_review/output/flags')[['ls_id','fitbits']],on='ls_id',validate='1:1')
    leg=leg[leg.sep_as<1]
    assert len(leg)==2 and leg.type.eq('PSF').all()
    eq(leg.fitbits.values&1,[0,1])
    eq(leg.maskbits,[0,4096])
    vis=read('paper_review/output/visits')
    assert len(vis)==2 and vis.type.eq(6).all() and vis.clean.eq(1).all() and vis['mode'].eq(1).all()
    assert vis[vis.hostfield==19].names.str.contains('DEBLENDED_AS_PSF').all()
    flux=read('paper_review/output/flux')
    assert set(flux.source_id)==set(aux.source_id)
    result=aux.merge(flux[['source_id','G_err_formal']],on='source_id',validate='1:1').merge(
         leg[['hostfield','type','sep_as','maskbits','fitbits','release']],on='hostfield',validate='1:1')
    for j in range(2):
        ps=read('paper_review/output/ps1'+str(j))
        near=ps[ps.sep_as.le(1)&ps.rMeanPSFMag.gt(0)&ps.rMeanKronMag.gt(0)].sort_values('sep_as')
        assert len(near)==1 and near.iloc[0].objID==ps.loc[ps.sep_as.idxmin(),'objID']
        for column in ('objID','sep_as','rMeanPSFMag','rMeanKronMag','rMeanPSFMagErr','rMeanKronMagErr'):
            result.loc[j,'ps1_'+column]=near.iloc[0][column]
        assert read('paper_review/output/mast'+str(j)).empty
    result['ps1_r_difference']=result.ps1_rMeanPSFMag-result.ps1_rMeanKronMag
    close(result.ps1_r_difference,[-.1973,.2475],atol=1e-5)
    close(result.ps1_sep_as,[.0391,.0509],atol=1e-4)
    assert result.ps1_objID.map(type).eq(str).all()
    save(result,'archive_checks')
    area=read('extension/output/by_field_26')
    eq(area.loc[area.frame_fraction.lt(.9),'field'].tolist(),[20])
    eq(area.loc[area.frame_fraction.lt(.9),'region'].tolist(),['sky'])
    for reg,denom in [('host',94),('sky',93)]:
        assert len(u[u.region.eq(reg)&u.hostfield.ne(20)])==denom
        close(area[area.region==reg].usable_deg2.sum(),.234781 if reg=='host' else .231439,atol=1e-6)
    print('Mean observed G and formal errors',result[['hostfield','phot_g_mean_mag','G_err_formal']].to_string(index=False))
def controls():
    d=read('validation/output/ce_window')
    assert len(d)==122 and d.primary.all() and d.type.eq(3).all()
    eq([d[k].sum() for k in ['matched','unique','bright','usable','kept','point_clean']],[121,114,76,61,61,0])
    pairs=read('submission_check/paired_image_test')
    assert set(pairs.ce_source_id)==set(d.loc[d.usable,'source_id'])
    eq([pairs.ce_high_fit_residual.sum(),pairs.other_high_fit_residual.sum(),
        (pairs.ce_high_fit_residual & pairs.other_high_fit_residual).sum(),pairs.ce_star_p95.eq(0).sum(),
        (pairs.ce_fit_pct==pairs.ce_star_p95).sum()],[7,4,1,59,53])
    rows=read('validation/output/references')
    prev=rows[rows['first']&rows.study.ne('Rey21')]
    eq([len(prev),prev.primary.sum(),prev.point.sum(),prev.point_clean.sum(),prev.covered.sum()],[248,227,2,0,239])
    t=read('validation/output/comparison_counts').set_index('group')
    eq(t.loc[['star','quasar','galaxy'],['parent','usable','reject','kept']].to_numpy(),
       [[613,398,391,7],[615,311,2,309],[3079,366,12,354]])
    b=read('validation/output/validation_primary')
    for s,targets in [('stellar',[0,0,0,0]),('extended_allowed',[0,2,2,2])]:
        eq(b[b['sample']==s].set_index('method').loc[['optical','veto','gof','ruwe'],'targets'],targets)
    pairs=read('validation/output/pairs')
    stats=read('validation/output/contrasts')
    for group in ['star','quasar','galaxy']:
        p=pairs[pairs.group.eq(group)&pairs.design.eq('strict')]
        for metric in ['astrometric_gof_al','ruwe','fit_pct']:
            diff=p['ce_'+metric]-p['other_'+metric]
            r=stats[stats.group.eq(group)&stats.design.eq('strict')&stats.metric.eq(metric)].iloc[0]
            close(diff.median(),r.median_difference,atol=3e-6)
            eq([(diff>0).sum(),(diff==0).sum()],[r.higher,r.ties])
    print('Reference, comparison and ranking checks passed.')
if __name__=='__main__':
    audit_fields(project())
    controls()
