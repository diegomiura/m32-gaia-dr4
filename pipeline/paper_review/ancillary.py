"""Post-selection archive queries on the two off-criterion sources. Default is offline."""
from datetime import datetime, timezone
from pathlib import Path
import concurrent.futures as futures
import hashlib, io, json, sys
import pandas as pd
import numpy as np
import requests
from astropy.coordinates import SkyCoord
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'pilot'))
import archive
RAW=HERE/'raw'
OUT=HERE/'output'
OUT.mkdir(exist_ok=True)
RAW.mkdir(exist_ok=True)
ids={'source_id':str,'objID':str,'specObjID':str,'ls_id':str,'targetid':str}
def read(path):
    return pd.read_csv(ROOT/path,dtype=ids)
def request(key,url,params,post=False,fmt='csv'):
    f=RAW/(key+'.'+fmt)
    m=RAW/(key+'.json')
    req=dict(url=url,params=params,post=post)
    if not f.exists() and '--fetch' in sys.argv:
        headers={'X-DL-AuthToken':'anonymous.0.0.anon_access'} if key in ('legacy','flags') else {}
        if post:
            r=requests.post(url,data=params,headers=headers,timeout=(45,90))
        else:
            for attempt in range(5):
                try:
                    r=requests.get(url,params=params,headers=headers,timeout=(22,75))
                    break
                except requests.exceptions.ConnectTimeout:
                    if attempt==4:raise
        if not r.ok: raise ValueError(r.status_code,r.content[:550])
        if key in ('legacy','flags') and not r.content.startswith(b'ls_id,'): raise ValueError(r.content[:350])
        if fmt=='txt':assert isinstance(r.json(),list)
        elif key.startswith('ps1'): assert b'raMean' in r.content[:500]
        elif key not in ('legacy','flags'):archive.parse(r.content,fmt)
        f.write_bytes(r.content)
        m.write_text(json.dumps(dict(request=req,sha256=archive.digest(r.content),utc=datetime.now(timezone.utc).isoformat()),indent=2)+'\n')
    meta=json.loads(m.read_text())
    assert req==meta['request'] and archive.digest(f.read_bytes())==meta['sha256']
    if fmt=='txt':return json.loads(f.read_bytes())
    if key in ('legacy','flags') or key.startswith('ps1'):return pd.read_csv(f,dtype={**ids,'objID':str})
    return archive.parse(f.read_bytes(),fmt)
def targets():
    faint=read('extension/output/field_audit_26.csv')
    inner=read('extension/output/radius_quality_audit.csv')
    a=faint[faint.objID=='1237665549969588976']
    b=inner[inner.objID=='1237665128548597774']
    assert len(a)==len(b)==1
    cols=['hostfield','objID','source_id','ra','dec','R_kpc','host_z','gr','ri','Mr_if_host','phot_g_mean_mag','gaia_sep_as','pm_sig','plx_sig','fit_pct','star_p95','ruwe','specObjID']
    d=pd.concat([a[cols],b[cols]],ignore_index=True)
    assert d.specObjID.isna().all()
    return d
def survey(key):
    t=targets()
    if key=='visits':
        pts=','.join(f'({r.hostfield},{r.ra:.9f}E0,{r.dec:.9f}E0)' for r in t.itertuples())
        q=f"""SELECT q.idx,p.objID,p.ra,p.dec,p.mode,p.type,p.clean,p.mjd,p.run,p.camcol,p.field,p.parentID,p.nChild,
p.psfMag_r,p.cModelMag_r,dbo.fPhotoFlagsN(p.flags) AS names,dbo.fPhotoFlagsN(p.flags_r) AS rflags,f.psfWidth_r
FROM (VALUES {pts}) AS q(idx,x,y) CROSS APPLY dbo.fGetNearbyObjAllEq(q.x,q.y,0.05) n
JOIN PhotoObjAll p ON p.objID=n.objID JOIN Field f ON p.fieldID=f.fieldID"""
        x=request(key,archive.SDSS,dict(cmd=q,format='csv'))
        assert set(t.objID)<=set(x.objID)
    elif key in ('legacy','flags'):
        clause=' OR '.join(f'q3c_radial_query(ra,dec,{r.ra},{r.dec},0.003)' for r in t.itertuples())
        sql='SELECT ls_id,release,ra,dec,type,ref_cat,ref_id,flux_g,flux_r,flux_z,psfsize_r,shape_r,maskbits,nobs_r FROM ls_dr10.tractor WHERE '+clause
        if key=='flags': sql='SELECT ls_id,ra,dec,fitbits FROM ls_dr10.tractor WHERE '+clause
        x=request(key,'https://datalab.noirlab.edu/query/query',dict(sql=sql,ofmt='csv',**{'async':'False'}))
    elif key=='flux':
        sql='SELECT source_id,phot_g_mean_mag,phot_g_mean_flux,phot_g_mean_flux_error,phot_g_n_obs,unreliable_g_photometry FROM gaiadr4.gaia_source WHERE source_id IN ('+','.join(t.source_id)+')'
        x=request(key,archive.GAIA,dict(LANG='ADQL',REQUEST='doQuery',FORMAT='votable',MAXREC='100',QUERY=sql),True,'vot')
        x['G_err_formal']=2.5/np.log(10)*x.phot_g_mean_flux_error/x.phot_g_mean_flux
        assert set(x.source_id)==set(t.source_id)
    elif key.startswith('ps1'):
        obj=t.iloc[int(key[-1])]
        params=dict(ra=float(obj.ra),dec=float(obj.dec),radius=3/3600,columns='[objID,raMean,decMean,nDetections,rMeanPSFMag,rMeanPSFMagErr,rMeanKronMag,rMeanKronMagErr]')
        x=request(key,'https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.csv',params)
        x['sep_as']=SkyCoord(x.raMean.values,x.decMean.values,unit='deg').separation(archive.coords(t)[int(key[-1])]).arcsec
        print(x.to_string(index=False))
    elif key.startswith('mast'):
        obj=t.iloc[int(key[-1])]
        rec=request(key,'https://mast.stsci.edu/api/v0.1/caom/cone',dict(ra=round(float(obj.ra),8),dec=round(float(obj.dec),8),radius=0.0003,format='json'),fmt='txt')
        x=pd.DataFrame([[obj.objID,r.get('obs_collection'),r.get('obs_id'),r.get('instrument_name'),r.get('filters'),r.get('t_exptime')] for r in rec if r.get('obs_collection') in ('HST','HLA','JWST') and r.get('dataproduct_type')=='image'],columns=['objID','collection','obs_id','instrument','filters','exposure'])
        print('MAST',obj.objID,len(rec),'archive records',len(x),'HST/HLA/JWST images')
    if key in ('visits','legacy','flags'):
        i,sep,_=archive.coords(x).match_to_catalog_sky(archive.coords(t))
        x['sep_as']=sep.arcsec
        x['hostfield']=t.hostfield.to_numpy()[i]
        x=x.sort_values(['hostfield','sep_as'])
        print(key,x[x.sep_as<1].to_string(index=False),flush=True)
    x.to_csv(OUT/(key+'.csv'),index=False)
    print(key,len(x),flush=True)
def desi():
    t=targets()
    for i,cohort in enumerate(('pilot','extension')):
        f=ROOT/cohort/'raw/desi.txt'
        meta=json.loads(f.with_suffix('.json').read_text())
        assert archive.digest(f.read_bytes())==meta['sha256']
        d=pd.read_csv(f,dtype=ids)
        r=t.iloc[i]
        assert f'{r.ra:.7f},{r.dec:.7f},0.003' in meta['request']['params']['sql']
        assert not len(d) or archive.coords(d).separation(archive.coords(t)[i]).arcsec.min()>1
    t.to_csv(OUT/'supplementary_sources.csv',index=False)
if __name__=='__main__':
    desi()
    keys=[k for k in sys.argv[1:] if k!='--fetch'] or ['visits','legacy','flags','flux','mast0','mast1','ps10','ps11']
    with futures.ThreadPoolExecutor(max_workers=4) as pool:
        pending={pool.submit(survey,k):k for k in keys}
        errors=[]
        for f in futures.as_completed(pending):
            if f.exception():errors.append((pending[f],repr(f.exception())[:450]))
    if errors: raise RuntimeError(errors)

