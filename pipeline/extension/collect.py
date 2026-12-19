"""Load the fixed extension host sample and query only its public survey data."""
from datetime import datetime
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'pilot'))
import archive as A
import fields as F

RAW = HERE / 'raw'
OUT = HERE / 'output'
PILOT = ROOT / 'pilot/output'
for folder in (RAW, OUT):
    folder.mkdir(exist_ok=True)
IDS = {k: str for k in ('objID','specObjID','source_id','host_objID','bestObjID','host_field_id')}

def verify():
    for line in (HERE / 'protocol.sha256').read_text().splitlines():
        digest, name = line.split('  ', 1)
        if A.digest((ROOT / name).read_bytes()) == digest:
            continue
        # A platform can change the last decimal of a recomputed distance.
        # Only four *derived* CSVs have a frozen copy for numerical comparison.
        original = ROOT / "_frozen" / name
        if not original.is_file() or A.digest(original.read_bytes()) != digest:
            raise ValueError('Input differs from the pre-search record: '+name)
        from catalog_check import equivalent
        equivalent(ROOT / name, original)
        print("Numerical match to frozen record, byte difference:", name)

def hosts():
    verify()
    fixed = pd.read_csv(ROOT/'host_feasibility/additional_hosts.csv', dtype=IDS)
    parent = A.parse((ROOT / 'pilot/raw/luminous.csv').read_bytes(), 'csv')
    h = fixed[['proposed_field','specObjID','objID']].rename(columns={'proposed_field':'field'}).merge(
        parent, on=['objID','specObjID'],validate='1:1')
    assert h.field.tolist() == list(range(13,27))
    h['DA_Mpc'] = A.COS.angular_diameter_distance(h.z.to_numpy()).value
    h['DM'] = A.COS.distmod(h.z.to_numpy()).value
    h['Mr_proxy'] = h.petroMag_r - h.extinction_r - h.DM
    h['gr0'] = h.modelMag_g - h.extinction_g - h.modelMag_r + h.extinction_r
    h['scale'] = h.DA_Mpc*1000/206264.806247
    h['R90_kpc'] = h.scale*h.petroR90_r
    h['zbin'] = pd.cut(h.z, np.linspace(F.Z1,F.Z2,5),labels=False,include_lowest=True)
    for k in ['ra','dec','z','Mr_proxy','gr0','R90_kpc']:
        np.testing.assert_allclose(h[k],fixed[k],atol=1e-9,rtol=0)
    assert (h.z.between(F.Z1,F.Z2)&h.Mr_proxy.le(-22.5)&h.gr0.between(.65,1.1)&h.R90_kpc.le(F.R1)).all()
    return h

def configure():
    A.RAW = RAW
    A.OUT = OUT

def collect(h):
    configure()
    errors=[]
    for k,f in [('stars', F.optical),('imaging_frames', F.frame_data),('spectra', F.spectroscopy),('fields',F.dr4)]:
        try:
            frame=f(h)
            meta=json.loads((RAW/(k+'.json')).read_text())
            assert datetime.fromisoformat(meta['utc']) >= datetime.fromisoformat((HERE/'frozen_utc.txt').read_text().strip())
            print(k,len(frame),'records',meta['sha256'][:12],flush=True)
        except Exception as error:
            if 'NameResolutionError' in repr(error) or 'nodename nor servname' in repr(error):
                raise
            print(k, str(error)[:350],flush=True)
            errors.append(k)
    if errors:
        raise RuntimeError('Missing or invalid responses: '+str(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--fetch']:
        os.environ['PILOT_ONLINE']='1'
    else:
        os.environ.pop('PILOT_ONLINE',None)
    collect(hosts())
