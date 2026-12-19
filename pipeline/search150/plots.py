"""Two combined-sample figures. The M32 projection and field 19 image are unchanged."""
import os
from pathlib import Path
import tempfile
import pandas as pd
import numpy as np

os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'ce26-matplotlib'))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator,AutoMinorLocator,LogLocator,NullFormatter

O=Path(__file__).resolve().parent/'output'
ROOT=O.parents[1]

def read(name):
    return pd.read_csv(ROOT/(name+'.csv'),dtype={'source_id':str,'objID':str})

def save(fig, name):
    fig.savefig(O/(name+'.pdf'),metadata={'CreationDate':None,'Author':'Anonymous'})
    fig.savefig(O/(name+'.png'),dpi=320)
    plt.close(fig)

def pair():
    f,axes=plt.subplots(1,2,figsize=(6.55,3.35))
    f.subplots_adjust(left=.092,right=.974,wspace=.27,top=.90,bottom=.265)
    return f, axes

highlight = dict(color='#b53519',edgecolors='white',lw=.6,marker='D',s=45,zorder=5)
motion = dict(marker='^',s=14,edgecolor='#2166ac',lw=.65,facecolors='none')
gals = dict(s=11,color='.15',lw=0,marker='o',alpha=.84)

def selection():
    d=read('search150/output/optical')
    r=d[d.pass_usable & ~d.pass_target]
    faint=d[~d.pass_usable]
    target=d[d.pass_target]
    ce=read('validation/output/ce_window')
    ce=ce[ce.usable]
    assert [len(k) for k in [r,faint,target,ce]]==[99,19,1,61]
    fig,(a,b)=pair()
    a.set(xlim=(-2,153),ylim=(-14.86,-20.14),title='(a) Optical selection',
          xlabel='Projected separation (kpc)',ylabel=r'$M_r$ at host distance (mag)')
    a.xaxis.set_major_locator(MultipleLocator(30))
    a.yaxis.set_major_locator(MultipleLocator(1))
    a.xaxis.set_minor_locator(AutoMinorLocator(3))
    a.yaxis.set_minor_locator(AutoMinorLocator(5))
    a.scatter(r.R_kpc,r.Mr_if_host,**motion,label='Significant motion (99)')
    a.scatter(faint.R_kpc,faint.Mr_if_host,s=16,c='0.3',marker='x',lw=.9,label=r'$G>20.5$ (19)')
    a.scatter(target.R_kpc,target.Mr_if_host,**highlight)
    b.set(xlim=(16.08,20.7),yscale='log',ylim=(.14,1600),title='(b) Gaia astrometry',
          xlabel=r'Mean Gaia $G$ (mag)',ylabel=r'Proper-motion statistic $S_\mu$')
    b.xaxis.set_major_locator(MultipleLocator(1))
    b.xaxis.set_minor_locator(AutoMinorLocator(5))
    b.yaxis.set_major_locator(LogLocator(base=10,numticks=6))
    b.yaxis.set_minor_locator(LogLocator(base=10,subs=np.arange(2,10)))
    b.yaxis.set_minor_formatter(NullFormatter())
    b.scatter(r.phot_g_mean_mag,r.pm_sig,**motion)
    b.scatter(ce.phot_g_mean_mag,ce.pm_sig,**gals,label='Published cEs (61)')
    b.scatter(target.phot_g_mean_mag,target.pm_sig,**highlight,label='Candidate')
    b.axhline(5,lw=.85,color='.15',ls='--')
    b.annotate(r'$S_\mu=5$',(16.25,5),xytext=(0,3),textcoords='offset points')
    fig.legend(loc='lower center',ncol=4,bbox_to_anchor=(.52,.008),handlelength=1.2,handletextpad=.35,columnspacing=1.0)
    save(fig,'fig2-selection')

def comparison():
    ref=read('ce_scans/output/target').iloc[0]
    ce=read('ce_scans/output/published_scans')
    pm=read('search150/output/rejected_scans')
    spec=read('spec_scans/output/spectroscopic_scans')
    q=spec[spec['class']=='QSO']
    s=spec[spec['class']=='STAR']
    assert [len(k) for k in [ce,pm,q,s]]==[61,99,600,9]
    fig,(a,b)=pair()
    a.set(title='(a) Published cEs and rejected sources',ylabel=r'Variance explained, $R^2$')
    b.set(title='(b) Stars and quasars passing astrometry')
    for ax in (a,b):
        ax.set(xscale='log',xlim=(.001,1.5),ylim=(-.045,1.05),xlabel=r'Peak-to-peak range $\Delta G_{\rm pp}$ (mag)')
        ax.set_xticks([.001,.01,.1,1],['0.001','0.01','0.1','1'])
        ax.xaxis.set_minor_locator(LogLocator(base=10,subs=np.arange(2,10)))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_locator(MultipleLocator(.2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.plot([ref.amplitude,ref.amplitude,1.5],[1.05,ref.R2,ref.R2],ls=':',color='.25',lw=.85,zorder=0)
        ax.scatter([ref.amplitude],[ref.R2],**highlight)
    a.scatter(ce.amplitude,ce.R2,**gals,label='Published cEs (61)')
    a.scatter(pm.amplitude,pm.R2,**motion,label='Significant motion (99)')
    b.scatter(q.amplitude,q.R2,s=6,c='.42',edgecolors='none',alpha=.68,label='Quasars (600)')
    b.scatter(s.amplitude,s.R2,marker='s',s=22,lw=.9,facecolors='white',edgecolors='#08704b',label='Stars (9)',zorder=3)
    for x in [a,b]:
        x.legend(loc='upper left',handlelength=1.1,handletextpad=.35,borderpad=.1,fontsize=8.4,labelspacing=.32)
    fig.legend([a.collections[0]],['Candidate near UGC 8266'],loc='lower center',bbox_to_anchor=(.52,.008),handlelength=1.2,handletextpad=.4)
    save(fig,'fig4-comparison')

if __name__=='__main__':
    mpl.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':9.5,
                         'axes.labelsize':10.5,'axes.titlesize':10,'axes.linewidth':.8,
                         'xtick.direction':'in','ytick.direction':'in','xtick.top':True,
                         'ytick.right':True,'legend.frameon':False,'legend.fontsize':9,'pdf.fonttype':42})
    selection()
    comparison()
