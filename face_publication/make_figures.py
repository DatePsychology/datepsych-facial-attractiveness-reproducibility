from pathlib import Path
import sys
import numpy as np, pandas as pd, matplotlib.pyplot as plt
ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent/'figures'; OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#344054','xtick.color':'#344054','ytick.color':'#344054','axes.titleweight':'bold','figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','legend.frameon':False})
blue='#356A91'; teal='#198578'; orange='#BE6544'; gray='#9AA8B4'; dark='#243444'
def read(phase,f,**kw):return pd.read_csv(ROOT/phase/f,**kw)
def finish(fig,ax,name,title,subtitle=None):
 ax.set_title(title,loc='left',pad=16,fontsize=15,color=dark); ax.grid(axis='x' if name in ['04_lower_tail','05_cross_culture','08_dating'] else 'y',alpha=.15);ax.set_axisbelow(True);fig.tight_layout(pad=1.4);fig.savefig(OUT/(name+'.png'),dpi=210,bbox_inches='tight');plt.close(fig)
def groupbars(labels,series,name,title,ylabel,ylim=None,fmt='.2f',size=(8.2,4.6)):
 fig,ax=plt.subplots(figsize=size);x=np.arange(len(labels));w=.76/len(series)
 for k,(lab,v,c) in enumerate(series):
  bars=ax.bar(x+(k-(len(series)-1)/2)*w,v,w*.91,label=lab,color=c);ax.bar_label(bars,labels=[format(y,fmt) for y in v],padding=3,fontsize=9)
 ax.set_xticks(x,labels);ax.set_ylabel(ylabel);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.14),ncol=min(len(series),3));
 if ylim:ax.set_ylim(*ylim)
 finish(fig,ax,name,title)
# Original frequency table, directly transcribed in prior audit.
m=np.array([8,15,18,5,39,46,27]);f=np.array([10,20,15,2,11,12,6]);pd.DataFrame({'rating':range(1,8),'men':m,'women':f}).to_csv(OUT/'gigachad_counts.csv',index=False)
groupbars([str(i) for i in range(1,8)],[('Men (n=158)',100*m/m.sum(),blue),('Women (n=76)',100*f/f.sum(),orange)],'01_gigachad','One photograph, very different ratings','Share of respondents (%)',(0,35),'.1f')
r=read('face_phase3','range_median.csv'); order=['London harmonized','Lee harmonized','Kocnar pooled complete','Kleisner Czechia block1','Kleisner Czechia block2','Fiala Cameroon block1','Fiala Cameroon block2'];p=r.pivot(index='group',columns='restriction',values='A1').loc[order];groupbars(['London','Lee','Kočnar','Kleisner\n1','Kleisner\n2','Cameroon\n1','Cameroon\n2'],[('All faces',p['all'],blue),('15 random',p.random15,gray),('15 similar',p.central15,orange)],'02_range','Agreement collapses when faces are similarly rated','Single-rater absolute-agreement ICC',(0,.32),'.2f',(9.4,5.0))
a=read('face_audit','panel_restriction.csv');fig,ax=plt.subplots(figsize=(8.4,4.6));
for ds,c in [('London',blue),('Lee',teal)]:
 for sel,sty in [('all','-'),('central15','--')]:
  q=a[(a.dataset==ds)&(a.selection==sel)].sort_values('panel');ax.plot(q.panel,q.pearson,sty,marker='o',lw=2.4,color=c,label=ds+(' — all' if sel=='all' else ' — similar 15'))
ax.set_ylim(0,1.05);ax.set_xticks([1,10,20]);ax.set_xlabel('Raters in test panel');ax.set_ylabel('Pearson r with held-out consensus');ax.legend(loc='lower right');finish(fig,ax,'03_panels','Ten raters recover broad differences, not fine ranks')
t=read('face_audit','tail_sensitivity.csv'); t=t[(t.support==5)&(t.bottom==.1)&(t.top==.1)&(t.reference=='raw')&(t.dataset!='London all women')].sort_values('favorable');fig,ax=plt.subplots(figsize=(8.4,4.8)); labels=t.dataset.str.replace('Fiala ','',regex=False);v=t.favorable*100;bars=ax.barh(labels,v,color=blue);ax.bar_label(bars,labels=[f'{x:.2f}%' for x in v],padding=5);ax.axvline(10,ls='--',color=orange,lw=2,label='Random-selection expectation ≈10%');ax.set_xlim(0,11.2);ax.set_xlabel('Personal top-decile ranking credit (%)');ax.legend(loc='lower right');finish(fig,ax,'04_lower_tail','Collectively low-ranked faces seldom enter personal favorites')
c=read('face_phase3','transport_sensitivity.csv');c=c[c.model=='equal_country_z'].sort_values('consensus_r');fig,ax=plt.subplots(figsize=(8.2,5.2));bars=ax.barh(c.country,c.consensus_r,color=teal);ax.bar_label(bars,labels=[f'{x:.2f}' for x in c.consensus_r],padding=4);ax.set_xlim(0,1.04);ax.set_xlabel('Pearson r with other nine countries’ consensus');finish(fig,ax,'05_cross_culture','Shared judgments travel across sampled countries')
v=read('face_phase4','variance.csv');v=v[(v.target=='M')&(v.group=='adult_women')];vals=v[['shared_face','rater','private_dyad','transient']].mean()*100;fig,ax=plt.subplots(figsize=(8.4,3.4));left=0
for label,x,c in zip(['Shared face','Rater tendency','Private taste','Transient'],vals,[blue,gray,teal,orange]):
 ax.barh([0],[x],left=left,color=c,height=.46,label=label);ax.text(left+x/2,0,f'{x:.1f}%',ha='center',va='center',color='white' if c!=gray else dark,weight='bold',fontsize=12);left+=x
ax.set_xlim(0,100);ax.set_yticks([]);ax.set_xlabel('Share of total observed variance (%)');ax.legend(loc='upper center',bbox_to_anchor=(.5,-.2),ncol=4,fontsize=10);finish(fig,ax,'06_variance','Private taste is real — but not all disagreement')
k=read('face_audit','kramer_matched_benchmark.csv',header=[0,1],index_col=[0,1]);k=k.loc[.1].loc[[1.,.3,.2,.1]];groupbars(['All faces','Bottom 30%','Bottom 20%','Bottom 10%'],[('Same rater',100*k[('same_repeat','median')],teal),('Different rater',100*k[('other_repeat','median')],gray)],'07_repeat','Exceptional preferences can recur, but less often','Expected top-decile overlap (%)',(0,66),'.1f')
ro=read('face_phase4','roth_models.csv');ro=ro[(ro.outcome=='date_again')&(ro.model=='con+own_mean+private')&ro.group.isin(['women','men'])&ro.term.isin(['con','private'])];fig,ax=plt.subplots(figsize=(8.1,3.7));
for i,(g,term) in enumerate([('women','con'),('women','private'),('men','con'),('men','private')]):
 x=ro[(ro.group==g)&(ro.term==term)].iloc[0];ax.errorbar(x.OR,3-i,xerr=[[x.OR-x.lo],[x.hi-x.OR]],fmt='o',capsize=3,lw=2,color=blue if term=='con' else teal);ax.text(x.hi*1.04,3-i,f'{x.OR:.2f}',va='center',fontsize=10)
ax.set_yticks(range(4),['Men · individual deviation','Men · consensus','Women · individual deviation','Women · consensus']);ax.axvline(1,color=gray,ls='--');ax.set_xscale('log');ax.set_xticks([1,2,3,4,5],['1','2','3','4','5']);ax.set_xlim(.9,5.4);ax.set_xlabel('Odds ratio per rating point (log scale)');finish(fig,ax,'08_dating','Both consensus and personal judgments predict interest')
