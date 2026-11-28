"""Regenerate publication-polished figures from archived aggregate results.
Run from repository root: python face_publication_v3/make_figures_final.py .
The other five figures are unchanged from make_figures_v3.py; run that script first if needed.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
R=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve(); P=R/'face_publication_v3'; F=P/'figures'; F.mkdir(parents=True,exist_ok=True); D=R/'face_phase6'
blue='#356A91'; teal='#198578'; orange='#B45A38'; gray='#84919A'; dark='#263847'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':dark,'xtick.color':dark,'ytick.color':dark,'text.color':dark,'axes.titleweight':'bold','axes.titlelocation':'left','figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','axes.titlesize':15,'legend.fontsize':12})
def save(fig,name):
    fig.savefig(F/name,dpi=240,bbox_inches='tight',pad_inches=.16); plt.close(fig)
def err(ax,y,med,lo,hi,c=blue,m='o',label=None):
    ax.errorbar(med,y,xerr=[np.maximum(0,med-lo),np.maximum(0,hi-med)],fmt=m,color=c,capsize=3,elinewidth=2,markersize=6,label=label,zorder=3)
# Fig 2: horizontal groups for narrow article columns; random comparator retained without crowded labels.
a=pd.read_csv(R/'face_phase3/range_median.csv'); order=['London harmonized','Lee harmonized','Kocnar pooled complete','Kleisner Czechia block1','Kleisner Czechia block2','Fiala Cameroon block1','Fiala Cameroon block2'];p=a.pivot(index='group',columns='restriction',values='A1').loc[order]
fig,ax=plt.subplots(figsize=(7.1,6.6),layout='constrained');y=np.arange(len(order));w=.22
for i,(col,l,c) in enumerate([('all','All faces',blue),('random15','15 random',gray),('central15','15 similar',orange)]):
    bars=ax.barh(y+(i-1)*w,p[col],w*.91,label=l,color=c)
    if col!='random15': ax.bar_label(bars,labels=[f'{v:.2f}' for v in p[col]],padding=4,fontsize=12)
ax.set_yticks(y,['London','Lee','Kočnar (pooled)','Kleisner 1','Kleisner 2','Cameroon 1','Cameroon 2']);ax.invert_yaxis();ax.set_xlabel('Single-rater absolute-agreement ICC');ax.set_xlim(0,.32);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True);ax.set_title('Agreement falls for similarly rated faces',pad=15);ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.12));save(fig,'02_range.png')
# Fig 2b: negative reductions retained and explained in the image.
a=pd.read_csv(D/'external_summary.csv').query("metric=='drop_A'")
fig,ax=plt.subplots(figsize=(6.8,4.9),layout='constrained')
for name,c in [('London',blue),('Lee',teal)]:
    g=a[a.dataset==name].sort_values('proxy_reference_r');x=g.proxy_reference_r.to_numpy();y=g['median'].to_numpy()*100
    ax.plot(x,y,'o-',color=c,lw=2,label=name);ax.fill_between(x,g.lower*100,g.upper*100,color=c,alpha=.13)
ax.axhline(0,color=gray,lw=1);ax.grid(axis='y',alpha=.18);ax.set(xlabel='Correlation with reference consensus',ylabel='ICC reduction (%)',xticks=[0,.3,.5,.7,.9,1]);ax.set_title('Range restriction depends on selection',pad=12);ax.legend(frameon=False,loc='upper left');ax.text(.02,.025,'Below zero: ICC increases after selection.',transform=ax.transAxes,fontsize=11,color=dark,bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=3));save(fig,'02b_external.png')
# Fig 4: larger labels and direct note on non-comparable interval types.
a=pd.read_csv(D/'tail_model_summary.csv').query("metric=='tail_rate'");order=['Lee','Kleisner','London','Fiala Cameroon','Fiala Turkey','Kočnar','Jaeger'];names=['Lee','Kleisner','London','Cameroon','Turkey','Kočnar','Jaeger']
fig,ax=plt.subplots(figsize=(6.8,7.2));fig.subplots_adjust(left=.24,right=.97,top=.88,bottom=.31);y=np.arange(len(order))
for model,offset,c,m,label in [('observed',-.23,blue,'o','Observed: rater splits'),('gaussian',0,gray,'s','Gaussian: simulations'),('empirical_shape',.23,teal,'D','Empirical shape: simulations')]:
    g=a[a.model==model].set_index('dataset').loc[order];err(ax,y+offset,g['median'].to_numpy()*100,g.lower.to_numpy()*100,g.upper.to_numpy()*100,c,m,label)
ax.set_yticks(y,names);ax.invert_yaxis();ax.set_xlim(left=-.04);ax.grid(axis='x',alpha=.18);ax.set_xlabel('Personal top-decile credit (%)');ax.set_title('Lower-tail preferences vs. models',pad=14);ax.legend(frameon=False,loc='upper left',bbox_to_anchor=(-.02,-.12),ncol=1,fontsize=12);fig.text(.04,.018,'Intervals describe different sources of variability.\nTheir overlap is not a formal hypothesis test.',fontsize=11,color=dark);save(fig,'04_lower_tail.png')
# Fig 6: separate estimands with generous row spacing.
s=pd.read_csv(D/'kramer_bootstrap_summary.csv').query("mode=='crossed'").set_index('metric');pt=pd.read_csv(D/'kramer_bootstrap.csv').query("mode=='point'").iloc[0]
fig,axes=plt.subplots(2,1,figsize=(7.1,7.1),gridspec_kw={'height_ratios':[4,2]});fig.subplots_adjust(left=.40,right=.95,top=.86,bottom=.10,hspace=.68)
for ax,keys,labels,title in [(axes[0],['shared','rater','interaction','residual'],['Shared face\nevaluation','Persistent rater\ntendency','Reproducible\nrater × face','Block-specific\nvariation'],'A. Share of total variance'),(axes[1],['private_share','rank_private_share'],['Numerical ratings','Within-person ranks'],'B. Interaction share of\nreproducible face-specific variance')]:
    yy=np.arange(len(keys));med=pt[keys].to_numpy(dtype=float)*100;lo=s.loc[keys,'lower'].to_numpy()*100;hi=s.loc[keys,'upper'].to_numpy()*100;err(ax,yy,med,lo,hi);ax.set_yticks(yy,labels);ax.set_ylim(len(keys)-.5,-.5);ax.set_xlim(0,70);ax.grid(axis='x',alpha=.18);ax.xaxis.set_major_formatter(PercentFormatter(100));ax.set_title(title,fontsize=13,pad=13)
fig.suptitle('Reproducible rating variation',fontweight='bold',fontsize=16,y=.97);save(fig,'06_variance.png')
# Fig 7 (historical filename): sex-specific scales, two reference designs per panel.
a=pd.read_csv(D/'roth_null_summary.csv');b=pd.read_csv(D/'roth_disjoint_summary.csv')
fig,axes=plt.subplots(2,1,figsize=(7.0,6.2));fig.subplots_adjust(left=.32,right=.95,top=.80,bottom=.13,hspace=.65)
for ax,sex,title,limits in [(axes[0],'F','Women',(-.08,.12)),(axes[1],'M','Men',(-.035,.05))]:
    g=a[(a.sex==sex)&(a.model=='shared_only_actor_sd_0')&(a.metric=='delta_auc')].iloc[0];ob=a[(a.sex==sex)&(a.model=='observed')&(a.metric=='delta_auc')].iloc[0]
    h=b[(b.sex==sex)&(b.actor_sd==0)&(b.metric=='null_auc')].iloc[0];od=b[(b.sex==sex)&(b.actor_sd==0)&(b.metric=='observed_auc')].iloc[0]
    med=np.array([g['median'],h['median']]);lo=np.array([g.lower,h.lower]);hi=np.array([g.upper,h.upper]);obs=np.array([ob['median'],od['median']]);y=np.arange(2)
    err(ax,y,med,lo,hi,gray,'s','Shared-only model');ax.scatter(obs,y,color=teal,s=70,label='Observed',zorder=5)
    for j,v in enumerate(obs): ax.annotate(f'{v:+.3f}',(v,j),xytext=(0,11),textcoords='offset points',ha='center',fontsize=11,color=teal)
    ax.set_yticks(y,['Leave-one-out','Disjoint panels']);ax.set_ylim(1.65,-.65);ax.axvline(0,color=gray,lw=1,ls='--');ax.grid(axis='x',alpha=.18);ax.set_xlim(*limits);ax.set_xticks([-.08,-.04,0,.04,.08,.12] if sex=='F' else [-.03,-.015,0,.015,.03,.045]);ax.set_title(title,fontsize=14,pad=10);ax.set_xlabel('Increment in mean within-event AUC',fontsize=12)
fig.suptitle('Does noisy consensus explain the gain?',fontsize=16,fontweight='bold',y=.98);handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.91),ncol=2,frameon=False);fig.text(.5,.015,'Horizontal scales differ between sexes.',ha='center',fontsize=12,fontweight='bold');save(fig,'08b_roth_null.png')
print('Publication-polished figures regenerated:',5)
