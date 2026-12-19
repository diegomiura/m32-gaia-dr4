"""Post-selection check on the extra fields. No inputs to the selection."""
import os, sys
import pandas as pd
from collect import A, OUT, IDS, configure, verify

def run(fetch=False):
    verify()
    configure()
    import review
    if fetch:
        os.environ['PILOT_ONLINE']='1'
    else:
        os.environ.pop('PILOT_ONLINE',None)
    inner=pd.read_csv(OUT/'radius_quality_audit.csv',dtype=IDS)
    inner=inner.loc[(inner.zone=='inner') & inner.motion_ok].copy()
    inner['reason']='inside 25 kpc'
    d=pd.concat([inner,pd.read_csv(OUT/'sensitivity.csv',dtype=IDS)],ignore_index=True)
    assert d.objID.is_unique
    k=review.desi(d)
    print('DESI DR1 rows in 10.8 arcsec cones',len(k))
    if len(k):
        ix,sep,_=A.coords(d).match_to_catalog_sky(A.coords(k))
        matches=k.iloc[ix].reset_index(drop=True).add_prefix('desi_')
        matches['desi_sep_as']=sep.arcsec
        matches.loc[sep.arcsec>1,:]=None
        d=pd.concat([d,matches],axis=1)
    fields=['hostfield','objID','source_id','ra','dec','R_kpc','reason','class','zWarning','spec_z','pm_sig','fit_pct','star_p95']
    d=d[fields+[x for x in d if x.startswith('desi_')]]
    d.to_csv(OUT/'followup.csv',index=False)
    print(d.to_string(index=False))
    review.imaging(inner)

if __name__=='__main__':
    run(sys.argv[1:]==['--fetch'])
