"""Get or verify Gaia DR4 records for the four additional motion rejections."""
import csv
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'search150'
RAW, OUT = HERE / 'raw', HERE / 'output'
sys.path.insert(0, str(ROOT / 'ce_scans'))
from fetch import requests_for_sample, checked

def sample():
    sources = []
    for cohort in ['pilot', 'extension']:
        with (ROOT / cohort / 'output/radius_quality_audit.csv').open() as f:
            sources.extend(r for r in csv.DictReader(f) if r['zone']=='inner'
                           and r['clean']=='1' and r['good_motion_data']=='True')
    assert len(sources)==5 and all(float(r['R_kpc'])<25 for r in sources)
    result = [r for r in sources if float(r['pm_sig'])>=5]
    assert len(result)==4 and len({r['source_id'] for r in result})==4
    assert {r['hostfield'] for r in result}=={'2','3','7','22'}
    return result

def verify(online=False):
    RAW.mkdir(exist_ok=True)
    for key,req in requests_for_sample(sample()):
        print(key, checked(key,req,online,RAW),flush=True)

if __name__=='__main__':
    verify('--fetch' in sys.argv)
