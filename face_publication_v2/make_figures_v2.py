"""Regenerate revised publication figures from aggregate archived results.
Run from repository root: python face_publication_v2/make_figures_v2.py .
Historical figure generation remains separate for provenance.
"""
from pathlib import Path
import sys, shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
R=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve(); P=R/'face_publication_v2'; F=P/'figures'; F.mkdir(parents=True,exist_ok=True); D=R/'face_phase6'
blue='#356A91'; teal='#198578'; orange='#B45A38'; gray='#84919A'; dark='#263847'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':dark,'xtick.color':dark,'ytick.color':dark,'text.color':dark,'axes.titleweight':'bold','axes.titlelocation':'left','figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
def save(fig,name):
 fig.savefig(F/name,dpi=220,bbox_inches='tight',pad_inches=.14); plt.close(fig)
def err(ax,x,med,lo,hi,color,marker='o',label=None):
 ax.errorbar(med,x,xerr=[np.maximum(0,med-lo),np.maximum(0,hi-med)],fmt=marker,color=color,capsize=3,elinewidth=1.5,markersize=5,label=label,zorder=3)
for name in ['01_gigachad','02_range','03_panels','05_cross_culture','08_dating']:
 shutil.copyfile(R/'face_publication/figures'/f'{name}.png',F/f'{name}.png')
# Range restriction external proxy, show negative as well as positive changes.
a=pd.read_csv(D/'external_summary.csv').query("metric=='drop_A'")
fig,ax=plt.subplots(figsize=(7.3,4.3),layout='constrained')
for name,c in [('London',blue),('Lee',teal)]:
 g=a[a.dataset==name].sort_values('proxy_reference_r'); x=g.proxy_reference_r.to_numpy(); y=g['median'].to_numpy()*100
 ax.plot(x,y,'o-',color=c,lw=2,label=name); ax.fill_between(x,g.lower*100,g.upper*100,color=c,alpha=.13)
ax.axhline(0,color=gray,lw=.8); ax.grid(axis='y',alpha=.18); ax.set(xlabel='Correlation of selection proxy with reference consensus',ylabel='Reduction in absolute-agreement ICC (%)',xticks=[0,.3,.5,.7,.9,1]); ax.set_title('Range restriction depends on the selection measure',pad=12); ax.legend(frameon=False,loc='upper left'); save(fig,'02b_external.png')
# Tail calibration, all model and split interval types explicitly labeled.
a=pd.read_csv(D/'tail_model_summary.csv').query("metric=='tail_rate'")
order=['Lee','Kleisner','London','Fiala Cameroon','Fiala Turkey','Kočnar','Jaeger']; names=['Lee','Kleisner','London','Fiala — Cameroon','Fiala — Turkey','Kočnar','Jaeger']
fig,ax=plt.subplots(figsize=(7.7,5.3),layout='constrained'); y=np.arange(len(order))
for model,offset,c,m,label in [('observed',-.23,blue,'o','Observed splits'),('gaussian',0,gray,'s','Gaussian model'),('empirical_shape',.23,teal,'D','Empirical-shape model')]:
 g=a[a.model==model].set_index('dataset').loc[order]; err(ax,y+offset,g['median'].to_numpy()*100,g.lower.to_numpy()*100,g.upper.to_numpy()*100,c,m,label)
ax.set_yticks(y,names); ax.invert_yaxis(); ax.set_xlim(left=-.04); ax.grid(axis='x',alpha=.18); ax.set_xlabel('Personal top-decile credit among consensus bottom-decile faces (%)'); ax.set_title('Observed lower-tail frequencies versus calibrated models',pad=12); ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.15),ncol=3,fontsize=9); save(fig,'04_lower_tail.png')
# Decomposition: original point, crossed bootstrap interval (rather than bootstrap median)
s=pd.read_csv(D/'kramer_bootstrap_summary.csv').query("mode=='crossed'").set_index('metric'); pt=pd.read_csv(D/'kramer_bootstrap.csv').query("mode=='point'").iloc[0]
fig,axes=plt.subplots(2,1,figsize=(7.6,5.5),gridspec_kw={'height_ratios':[4,2]},layout='constrained')
for ax,keys,labels,title in [(axes[0],['shared','rater','interaction','residual'],['Shared face evaluation','Persistent rater tendency','Reproducible rater × face','Block-specific variation'],'Share of total observed variance'),(axes[1],['private_share','rank_private_share'],['Numerical ratings','Within-person ranks'],'Reproducible interaction share of face-specific variation')]:
 yy=np.arange(len(keys)); med=pt[keys].to_numpy(dtype=float)*100; lo=s.loc[keys,'lower'].to_numpy()*100; hi=s.loc[keys,'upper'].to_numpy()*100; err(ax,yy,med,lo,hi,blue); ax.set_yticks(yy,labels); ax.invert_yaxis(); ax.set_xlim(0,70); ax.grid(axis='x',alpha=.18); ax.xaxis.set_major_formatter(PercentFormatter(100)); ax.set_title(title,fontsize=12,pad=9)
fig.suptitle('Reproducible individual variation: crossed uncertainty',fontweight='bold',fontsize=14); save(fig,'06_variance.png')
# recurrence from two-line multilevel header
k=pd.read_csv(R/'face_audit/kramer_matched_benchmark.csv',skiprows=3,header=None,names=['top','bottom','same','same_lo','same_hi','other','other_lo','other_hi','first','first_lo','first_hi']); k=k[k.top==.1].set_index('bottom').loc[[1,.3,.2,.1]]
fig,ax=plt.subplots(figsize=(7.3,3.8),layout='constrained'); y=np.arange(4)
for col,c,m,o,label in [('same',teal,'o',-.13,'Same observer'),('other',gray,'s',.13,'Different observer')]:
 err(ax,y+o,k[col].to_numpy()*100,k[col+'_lo'].to_numpy()*100,k[col+'_hi'].to_numpy()*100,c,m,label)
ax.set_yticks(y,['All 20 faces','Bottom 30% (6 faces)','Bottom 20% (4 faces)','Bottom 10% (2 faces)']); ax.invert_yaxis(); ax.set_xlim(-1,65); ax.xaxis.set_major_formatter(PercentFormatter(100)); ax.grid(axis='x',alpha=.18); ax.set_xlabel('Expected recurrence of top-decile ranking credit'); ax.set_title('Exploratory: recurrence of personal favorites',pad=11); ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.17),ncol=2); save(fig,'07_repeat.png')
# Roth calibration: full and disjoint, separate panel scales same axis, display observed split medians.
a=pd.read_csv(D/'roth_null_summary.csv'); b=pd.read_csv(D/'roth_disjoint_summary.csv'); print(b.head(8).to_string(index=False))
fig,axes=plt.subplots(2,1,figsize=(7.5,4.8),sharex=True,layout='constrained')
for ax,title,ds,metric,mod in [(axes[0],'Leave-one-out reference',a,'delta_auc','shared_only_actor_sd_0'),(axes[1],'Disjoint reference/evaluation panels',b,'null_auc',None)]:
 if mod:
  g=ds[(ds.model==mod)&(ds.metric==metric)].set_index('sex').loc[['F','M']]; ob=ds[(ds.model=='observed')&(ds.metric==metric)].set_index('sex').loc[['F','M']]
 else:
  g=ds[(ds.actor_sd==0)&(ds.metric==metric)].set_index('sex').loc[['F','M']]; ob=ds[(ds.actor_sd==0)&(ds.metric=='observed_auc')].set_index('sex').loc[['F','M']]
 y=np.arange(2); err(ax,y,g['median'].to_numpy(),g.lower.to_numpy(),g.upper.to_numpy(),gray,'s','Shared-only model'); ax.scatter(ob['median'],y,color=teal,s=45,label='Observed',zorder=5); ax.set_yticks(y,['Women','Men']); ax.invert_yaxis(); ax.axvline(0,color=gray,lw=.9,ls='--'); ax.grid(axis='x',alpha=.18); ax.set_title(title,fontsize=11,pad=8)
axes[-1].set_xlabel('Increment in mean within-event AUC'); axes[0].legend(frameon=False,loc='lower right',fontsize=9); fig.suptitle('Does noisy shared attractiveness explain the gain?',fontweight='bold',fontsize=14); save(fig,'08b_roth_null.png')
print('Revised figures:',len(list(F.glob('*.png'))))
