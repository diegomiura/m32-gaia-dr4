"""Check membership, measured quantities and the historical tables for the G-limited search."""
import csv
import math
from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
def load(name):
    return pd.read_csv(ROOT/(name+'.csv'),dtype={'objID':str,'source_id':str,'specObjID':str})

def table_rows(block):
    return [[c.strip() for c in row.split(' & ')] for row in re.split(r'\\\\\s*\n',block.strip())]

def main():
    paper=(ROOT/'search150/previous_tables.md').read_text()
    flow,target,scans=map(table_rows,re.findall(r'\\startdata\s*(.*?)\s*\\enddata',paper,re.S))
    d=load('search150/output/sources')
    assert d.objID.is_unique and len(d)==1246 and d.hostfield.nunique()==26
    # Spherical haversine calculation independent of SkyCoord and the query radius.
    def sep(ra,dec,a,b):
        x,y,u,v=map(np.radians,(ra,dec,a,b))
        return np.degrees(2*np.arcsin(np.sqrt(np.sin((y-v)/2)**2+np.cos(y)*np.cos(v)*np.sin((x-u)/2)**2)))*3600
    raw=pd.concat([pd.read_csv(ROOT/f'{k}/raw/stars.csv',comment='#',dtype={'objID':str})
                   for k in ('pilot','extension')],ignore_index=True)
    h=load('extension/output/hosts_26').set_index('field').loc[raw.hostfield].reset_index(drop=True)
    sizes=sep(raw.ra,raw.dec,h.ra,h.dec)*h.scale
    assert set(raw.objID[sizes<=150])==set(d.objID)
    assert sum(sizes<10)==16 and sum(sizes<25)==80
    f=load('search150/output/counts')
    assert [int(r[1].replace(',','')) for r in flow]==f.within150.iloc[[0,1,2,3,5,7,8,9]].tolist()
    assert np.array_equal(f.within150,f.below25+f.from25to150)
    assert f.within150.tolist()==[1246,1207,531,119,119,119,100,100,1,1]
    opt=d[d.pass_optical]
    assert len(opt)==119 and opt.objID.is_unique and opt.source_id.is_unique
    assert opt['unique'].all() and abs(opt.R_kpc.min()-16.3)<.05
    assert len(opt[opt.phot_g_mean_mag>20.5])==19
    assert set(opt[~opt.pass_usable].objID)==set(load('submission_check/faint_check').objID)
    assert np.allclose([opt.psfWidth_r.min(),opt.psfWidth_r.median(),opt.psfWidth_r.max()],[1.08,1.35,1.68],atol=.005)
    u=opt[opt.pass_usable]
    assert len(u)==100 and (u.pm_sig>=5).sum()==99 and (u.plx_sig>=5).sum()==35
    assert len(u[u.pass_target])==1
    t=u[u.pass_target].iloc[0]
    assert t.R_kpc<25 and t.fit_pct==t.star_p95==0
    assert (t.objID,t.source_id)==(target[0][1],target[1][1])
    assert t.objID=='1237665128548597774' and t.source_id=='1467818890319461120'
    gerr=load('paper_review/output/archive_checks').set_index('source_id').loc[t.source_id,'G_err_formal']
    vals=[[t.ra,t.dec],[t.gaia_sep_as],[t.R_kpc],[t.r0,t.psfMagErr_r],
          [t.gr,math.hypot(t.psfMagErr_g,t.psfMagErr_r),t.ri,math.hypot(t.psfMagErr_r,t.psfMagErr_i)],
          [t.phot_g_mean_mag,gerr],[t.pmra,t.pmra_error,t.pmdec,t.pmdec_error],
          [t.parallax-t.tentative_parallax_bias,t.parallax_error],[t.pm_sig,t.plx_sig]]
    for row,cols in zip(target[2:],vals,strict=True):
        tokens=re.findall(r'-?\d+\.\d+',row[1])
        for token,val in zip(tokens,cols,strict=True):
            assert round(val,len(token.split('.')[1]))==float(token),(row,token,val)
    print('Parent IDs, selection, exclusions and all printed candidate measurements verified.')
    ce=load('ce_scans/output/published_scans')
    pm=load('search150/output/rejected_scans')
    sq=load('spec_scans/output/spectroscopic_scans')
    ref=load('ce_scans/output/target').iloc[0]
    assert ref.source_id==t.source_id and [round(ref[k],3) for k in ['amplitude','R2','cv']]==[.283,.764,.758]
    assert set(pm.source_id)==set(u[u.pm_sig>=5].source_id)
    additions=load('search150/output/added_scans')
    assert set(additions.source_id)==set(pm.loc[pm.R_kpc<25,'source_id']) and additions.n.sum()==359
    assert [round(x,3) for x in [additions.amplitude.min(),additions.amplitude.max(),additions.R2.max()]]==[.002,.010,.019]
    assert [round(x,3) for x in [pm.amplitude.median(),pm.R2.median(),pm.amplitude.max(),pm.R2.max()]]==[.009,.022,.062,.213]
    assert [len(x) for x in (ce,pm,sq)]==[61,99,609]
    assert len(set(ce.source_id)|set(pm.source_id)|set(sq.source_id)|{t.source_id})==770
    assert [x.n.sum() for x in (ce,pm,sq)]==[4471,9176,47041]
    assert [x.n_raw.sum() for x in (ce,pm,sq)]==[4472,9176,47086]
    assert max(x.max_dt_s.max() for x in (ce,pm,sq))<=38 and max(x.max_sep_deg.max() for x in (ce,pm,sq))<=.421
    spectral=pd.concat([load('validation/output/'+name) for name in ('validation_full','star_quasar')])
    spectral=spectral[spectral['class'].isin(['STAR','QSO'])]
    assert spectral.specObjID.nunique()==len(spectral)==2420
    assert spectral[spectral.usable].source_id.nunique()==1383
    for label,nums in [('STAR',[1149,780,9,771]),('QSO',[1271,603,600,3])]:
        v=spectral[spectral['class']==label]
        assert [len(v),v.usable.sum(),v.kept.sum(),v.reject.sum()]==nums
        assert set(v[v.kept].source_id)==set(sq[sq['class']==label].source_id)
    groups=[ce,pm,sq[sq['class']=='STAR'],sq[sq['class']=='QSO']]
    assert [g.point_photometry_color.sum() for g in groups[2:]]==[1,29]
    summary=load('search150/output/comparison')
    assert len(summary)==24
    for i,(g,row) in enumerate(zip(groups,scans,strict=True)):
        for narrow in [False,True]:
            x=g[(g.median_g-ref.median_g).abs()<=.5] if narrow else g
            for j,suffix in enumerate(['','_8ccd','_unique']):
                r=summary.iloc[6*i+3*int(narrow)+j]
                a=x['amplitude'+suffix]>=ref['amplitude'+suffix]
                b=x['R2'+suffix]>=ref['R2'+suffix]
                result=[len(x),a.sum(),b.sum(),(a&b).sum(),(x['cv'+suffix]>0).sum()]
                assert result==[r.n_fit,r.amplitude_ge,r.R2_ge,r.both_ge,r.cv_positive]
                if not narrow and not suffix:
                    assert list(map(int,row[1:]))==result
                    print(row[0],result)
                assert result[3]==([[27,24,27],[10,8,10]][int(narrow)][j] if i==0 else 0)
                if narrow: assert len(x)==[30,19,8,256][i]
    print('Verified all groups, denominators, 24 comparisons and printed Table 3.')
if __name__=='__main__':
    main()
