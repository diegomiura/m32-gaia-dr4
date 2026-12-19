"""Separate, post hoc checks for the manuscript, using the archived 26-host data."""
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'pilot'))
os.environ.pop('PILOT_ONLINE', None)
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'ce26-matplotlib'))
import archive
import analyze
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

G = 'phot_g_mean_mag'
IDS = {x: str for x in ['objID','source_id','ce_source_id','other_source_id',
                        'specObjID','host_objID','ce_objID','other_objID',
                        'ce_specObjID','other_specObjID']}

def read(relpath):
    return pd.read_csv(ROOT / relpath, dtype=IDS, low_memory=False)

def compare():
    # Use the existing pairs as drawn, before applying the motion test.
    controls = read('validation/output/galaxies.csv')
    ce = read('validation/output/ce_window.csv')
    assert len(ce) == 122 and ce.primary.all() and ce.type.eq(3).all()
    pairs = read('validation/output/pairs.csv')
    pairs = pairs[(pairs.group == 'galaxy') & (pairs.design == 'strict')].reset_index(drop=True)
    assert len(pairs) == 61
    assert set(pairs.ce_source_id) == set(ce.loc[ce.usable,'source_id'])
    assert not set(pairs.ce_source_id).intersection(pairs.other_source_id)
    stars = analyze.diagnostics(archive.gaia_spectra())
    stars = stars[stars['class']=='STAR']
    result = pairs[['ce_name','ce_field','other_field']].copy()
    for side,data in [('ce',ce),('other',controls)]:
        ids = pairs[side+'_source_id']
        assert ids.is_unique and not set(ids).intersection(stars.source_id)
        d = data.loc[data.source_id.isin(ids)].set_index('source_id').loc[ids].reset_index()
        assert len(d) == len(pairs) and d.usable.all()
        assert np.array_equal(d.fit_pct, pairs[side+'_fit_pct'])
        np.testing.assert_allclose(d[G], pairs[side+'_'+G], rtol=1e-6)
        d[G] = d[G].astype('float32')  # same precision as the native Gaia VOTable
        w = analyze.benchmark(d,stars)
        assert w.n_star.eq(40).all() and w.star_p95.notna().all()
        assert w.high_fit_residual.equals(w.fit_pct > w.star_p95)
        for col in ['source_id',G,'pm_sig','plx_sig','kept','fit_pct','star_p95','high_fit_residual']:
            result[side+'_'+col] = w[col].values
    # An independent check against the existing pilot's stored per-object thresholds.
    old = read('pilot/output/recovery.csv')
    old = old[(old.ref=='CZ15') & old.in_window & old.gaia_usable]
    assert len(old)==len(result) and set(old.source_id)==set(result.ce_source_id)
    old = old.set_index('source_id').loc[result.ce_source_id]
    for col in ['star_p95','fit_pct','pm_sig','plx_sig']:
        np.testing.assert_allclose(old[col],result['ce_'+col],rtol=1e-5,atol=1e-6)
    assert np.array_equal(old.high_fit_residual,result.ce_high_fit_residual)
    assert result.ce_kept.all() and result.ce_pm_sig.lt(5).all()
    print('Parallax and proper motion pass', result[['ce_kept','other_kept']].sum().to_dict())
    print('Image test passes',result[['ce_high_fit_residual','other_high_fit_residual']].sum().to_dict())
    print('cEs tied at threshold',sum(result.ce_fit_pct == result.ce_star_p95))
    print('cEs with a zero threshold',sum(result.ce_star_p95 == 0))
    result.to_csv(HERE/'paired_image_test.csv',index=False)
    return result

def fields():
    a = read('extension/output/field_audit_26.csv')
    h = a[a.region.eq('host') & a.baseline].copy()
    assert len(h)==114 and h.source_id.is_unique and h['unique'].all()
    bright = h.loc[h.astrometry_pass].copy()
    assert len(bright)==95 and bright.pm_sig.ge(5).all()
    print('Minimum near-host motion statistic',bright.pm_sig.min())
    print('SDSS spectra on these objects',bright.specObjID.notna().sum())
    faint = h.loc[~h.astrometry_pass].copy()
    assert len(faint)==19 and faint[G].gt(20.5).all()
    trial = faint[G].le(21) & faint.unreliable_g_photometry.eq(False) & faint.reliable.eq(True)
    move = trial & faint.pm_sig.ge(5)
    keep = trial & faint.quiet.eq(True)
    assert not (move & keep).any() and (move|keep).equals(trial)
    faint['G21_check'] = np.select(
        [faint[G].gt(21), move, keep], ['beyond G=21','significant proper motion','motion compatible'],
        default='unusable measurements')
    print('Exploratory change to G limit',faint.G21_check.value_counts().to_dict())
    assert not faint.loc[keep,'high_fit_residual'].eq(True).any()
    assert faint.loc[keep, 'star_p95'].notna().all()
    faint[['cohort','hostfield','objID','source_id',G,'reliable','pm_sig','plx_sig',
           'fit_pct','star_p95','G21_check']].to_csv(HERE/'faint_check.csv',index=False)
    return bright

def plot(h,p):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'axes.linewidth':.55,
                         'axes.edgecolor':'#63727d','xtick.major.width':.5,'ytick.major.width':.5,
                         'xtick.major.size':3,'ytick.major.size':3})
    ink,blue,red = '#182f40','#176788','#af451c'
    fig=plt.figure(figsize=(6.42,3.20),facecolor='white')
    fig.text(.022,.94,'A   Proper motion',fontsize=10,fontweight='bold',color=ink)
    fig.text(.605,.94,'B   Gaia image fits',fontsize=10,fontweight='bold',color=ink)
    ax=fig.add_axes([.106,.16,.439,.615])
    ax.set_yscale('log')
    ax.set_ylim(.14,1750)
    ax.set_xlim(16,20.58)
    ax.set_xticks([16,17,18,19,20,20.5],['16','17','18','19','20','20.5'])
    ticks=[.2,1,5,20,100,500]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.set_yticklabels(['0.2','1','5','20','100','500'])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(labelsize=7.4)
    ax.set_xlabel('Gaia $G$ magnitude',labelpad=3)
    ax.set_ylabel('Proper-motion statistic $S_\\mu$',labelpad=2)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#d9e1e4',lw=.48)
    ax.scatter(h[G],h.pm_sig,s=11,c=blue,alpha=.87,edgecolor='white',lw=.28,label='SDSS point sources near hosts (95)')
    ax.scatter(p.ce_phot_g_mean_mag,p.ce_pm_sig,s=14,marker='^',c=red,alpha=.85,
               edgecolor='white',lw=.29,label='Published compact ellipticals (61)')
    ax.axhline(5,color=ink,lw=.9,ls=(0,(4,2)))
    ax.text(16.13,6.7,'Rejection threshold',fontsize=7.4,color=ink)
    ax.legend(loc='lower left',bbox_to_anchor=(-.21,1.035),frameon=False,fontsize=7.6,
              borderpad=0,handletextpad=.32,handlelength=1.4,labelspacing=.35)
    print('Maximum motion statistic for published cEs',max(p.ce_pm_sig))
    assert h.pm_sig.max()<1750 and h[G].min()>16 and p.ce_pm_sig.min()>.14
    # Every matched pair appears in exactly one row.
    a,b=p.ce_high_fit_residual,p.other_high_fit_residual
    bins=[(~a&~b), (a&~b), (~a&b), (a&b)]
    assert sum(x.sum() for x in bins)==len(p)
    ax2=fig.add_axes([.61,.16,.38,.735])
    ax2.set_axis_off()
    ax2.text(.0,.99,'Which members exceeded the',va='top',fontsize=8.0,color=ink)
    ax2.text(.0,.90,'stellar 95th percentile?',va='top',fontsize=8.0,color=ink)
    ax2.text(.0,.715,'Pair outcome',color=ink,weight='bold',fontsize=7.6)
    ax2.text(.99,.715,'Pairs',ha='right',color=ink,weight='bold',fontsize=7.6)
    ax2.axhline(.67,color=ink,lw=.72)
    labels=['Neither galaxy','Only the published cE','Only the comparison galaxy','Both galaxies']
    for j,(lab,mask) in enumerate(zip(labels,bins)):
        y=.58-.133*j
        ax2.text(.0,y,lab,va='center',fontsize=7.5)
        ax2.text(.99,y,str(int(mask.sum())),va='center',ha='right',fontsize=8)
        ax2.axhline(y-.067,color=ink if j==3 else '#ced9df',lw=.6)
    ax2.text(.0,.025,'Total',weight='bold',color=ink,fontsize=8)
    ax2.text(.99,.025,str(len(p)),ha='right',weight='bold',color=ink,fontsize=8)
    out=ROOT/'output/pdf'
    out.mkdir(exist_ok=True,parents=True)
    fig.savefig(out/'gaia-motion-and-image-fits.pdf',metadata={'Title':'Gaia motion and image-fit tests','Author':'Anonymous','CreationDate':None})
    fig.savefig(HERE/'gaia-motion-and-image-fits.png',dpi=400)
    plt.close(fig)

if __name__=='__main__':
    plot(fields(),compare())
