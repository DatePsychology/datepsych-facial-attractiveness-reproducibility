"""Regenerate third-draft figures from archived aggregate results.
Run from repo root: python face_publication_v3/make_figures_v3.py .
Unchanged historical figures retain their original bytes; regenerate via v2 script first if needed.
"""
from pathlib import Path
import sys, shutil
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve(); P=R/'face_publication_v3'; F=P/'figures'; F.mkdir(exist_ok=True)
blue='#356A91'; teal='#198578'; orange='#B45A38'; gray='#84919A'; dark='#263847'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':dark,'xtick.color':dark,'ytick.color':dark,'text.color':dark,'axes.titleweight':'bold','axes.titlelocation':'left','figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
def save(fig,name):
 fig.savefig(F/name,dpi=220,bbox_inches='tight',pad_inches=.14);plt.close(fig)
for name in ['01_gigachad','02b_external','03_panels','06_variance','07_repeat','08_dating','08b_roth_null']:
 shutil.copyfile(R/'face_publication_v2/figures'/f'{name}.png',F/f'{name}.png')
# Figure 2: pooled sample explicitly distinguished.
a=pd.read_csv(R/'face_phase3/range_median.csv'); order=['London harmonized','Lee harmonized','Kocnar pooled complete','Kleisner Czechia block1','Kleisner Czechia block2','Fiala Cameroon block1','Fiala Cameroon block2'];p=a.pivot(index='group',columns='restriction',values='A1').loc[order]
fig,ax=plt.subplots(figsize=(9.4,4.8),layout='constrained');x=np.arange(len(order));w=.24
for i,(col,l,c) in enumerate([('all','All faces',blue),('random15','15 random',gray),('central15','15 similar',orange)]):
 bars=ax.bar(x+(i-1)*w,p[col],w*.93,label=l,color=c);ax.bar_label(bars,labels=[f'{v:.2f}' for v in p[col]],padding=3,fontsize=9)
ax.set_xticks(x,['London','Lee','Kočnar\n10 countries','Kleisner\n1','Kleisner\n2','Cameroon\n1','Cameroon\n2']);ax.set_ylabel('Single-rater absolute-agreement ICC');ax.set_ylim(0,.32);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);ax.set_title('Agreement falls when faces are similarly rated',pad=12);ax.legend(frameon=False,ncol=3,loc='upper right');save(fig,'02_range.png')
# Figure 4: clearly distinguish the interval-generating process for each series.
a=pd.read_csv(R/'face_phase6/tail_model_summary.csv').query("metric=='tail_rate'")
order=['Lee','Kleisner','London','Fiala Cameroon','Fiala Turkey','Kočnar','Jaeger'];names=['Lee','Kleisner','London','Fiala — Cameroon','Fiala — Turkey','Kočnar','Jaeger']
fig,ax=plt.subplots(figsize=(8.4,5.6),layout='constrained');y=np.arange(len(order))
for model,offset,c,m,label in [('observed',-.23,blue,'o','Observed: split variability'),('gaussian',0,gray,'s','Gaussian: simulation spread'),('empirical_shape',.23,teal,'D','Empirical shape: simulation spread')]:
 g=a[a.model==model].set_index('dataset').loc[order];med=g['median'].to_numpy()*100;lo=g.lower.to_numpy()*100;hi=g.upper.to_numpy()*100;ax.errorbar(med,y+offset,xerr=[np.maximum(0,med-lo),np.maximum(0,hi-med)],fmt=m,color=c,capsize=3,elinewidth=1.5,markersize=5,label=label)
ax.set_yticks(y,names);ax.invert_yaxis();ax.set_xlim(left=-.04);ax.grid(axis='x',alpha=.18);ax.set_xlabel('Personal top-decile credit among consensus bottom-decile faces (%)');ax.set_title('Observed lower-tail frequencies versus calibrated models',pad=12);ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.15),ncol=1,fontsize=10);save(fig,'04_lower_tail.png')
# Figure 5: paired, crossed resampling; points reproduce original country comparisons.
a=pd.read_csv(P/'cross_culture_bootstrap.csv').sort_values('point',ascending=False);y=np.arange(len(a));fig,ax=plt.subplots(figsize=(7.7,5.6),layout='constrained');ax.errorbar(a.point,y,xerr=[a.point-a.lower,a.upper-a.point],fmt='o',color=blue,elinewidth=2,capsize=3,markersize=6);ax.set_yticks(y,a.country);ax.invert_yaxis();ax.set_xlim(0,1);ax.set_xlabel('Pearson r with other nine countries’ consensus');ax.grid(axis='x',alpha=.18);ax.set_title('Shared judgments across sampled countries',pad=12);save(fig,'05_cross_culture.png')
print('Third-draft figures:',len(list(F.glob('*.png'))))
