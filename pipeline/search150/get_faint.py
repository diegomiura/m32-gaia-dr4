"""Fetch or verify the Gaia DR4 DataLink and commanded pointings for the faint check."""
import csv
import sys
from get_inner import ROOT, HERE, checked, requests_for_sample

CACHE = HERE / 'faint'

def source():
    with (ROOT/'submission_check/faint_check.csv').open() as f:
        match, = [row for row in csv.DictReader(f) if row['G21_check']=='motion compatible']
    with (HERE/'output/sources.csv').open() as f:
        obj, = [r for r in csv.DictReader(f) if r['source_id']==match['source_id']]
    assert obj['source_id']=='1214088234109721472' and obj['objID']==match['objID']=='1237665549969588976'
    assert obj['hostfield']=='3' and 20.5 < float(obj['phot_g_mean_mag']) <= 21
    assert all(obj[k]=='True' for k in ('pass_optical','unique','reliable','quiet'))
    assert all(obj[k]=='False' for k in ('unreliable_g_photometry','pass_usable','known','spec_conflict'))
    return obj

def verify(online=False):
    CACHE.mkdir(exist_ok=True)
    for key,req in requests_for_sample([source()]):
        print(key,checked(key,req,online,CACHE),flush=True)

if __name__=='__main__':
    verify('--fetch' in sys.argv)
