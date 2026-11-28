"""Publication typography pass: regenerate all ten figures from archived aggregates.
Run from repository root: python face_publication_v3/make_figures_typography.py .
No analysis, data or estimand is changed. Fixed 6.4-inch canvas width, 240 dpi.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, NullLocator, NullFormatter
R=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve(); P=R/'face_publication_v3'; F=P/'figures'; F.mkdir(parents=True,exist_ok=True); D=R/'face_phase6'
blue='#356A91'; teal='#198578'; orange='#B45A38'; gray='#84919A'; dark='#263847'
W=6.4; DPI=240; FONT=14; TITLE=16; NOTE=12.5
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':FONT,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':dark,'xtick.color':dark,'ytick.color':dark,'text.color':dark,'axes.titleweight':'bold','axes.titlelocation':'left','figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','axes.titlesize':TITLE,'axes.labelsize':FONT,'xtick.labelsize':FONT,'ytick.labelsize':FONT,'legend.fontsize':FONT,'legend.frameon':False,'axes.linewidth':.8})
def canvas(h,title):
    fig=plt.figure(figsize=(W,h)); fig.text(.045,1-.20/h,title,fontsize=TITLE,fontweight='bold',va='top');return fig
def axis(fig,left=.17,bottom=.18,right=.96,top=.84):
    return fig.add_axes([left,bottom,right-left,top-bottom])
def grid(ax,dim='x'):
    ax.grid(axis=dim,alpha=.17);ax.set_axisbelow(True)
def save(fig,name):
    fig.savefig(F/name,dpi=DPI);plt.close(fig)
def err(ax,y,med,lo,hi,c=blue,m='o',label=None):
    ax.errorbar(med,y,xerr=[np.maximum(0,med-lo),np.maximum(0,hi-med)],fmt=m,color=c,capsize=3,elinewidth=2,markersize=6,label=label,zorder=3)
def legend(fig,ax,y=.055,ncol=2,**kw):
    h,l=ax.get_legend_handles_labels();fig.legend(h,l,loc='lower center',bbox_to_anchor=(.5,y),ncol=ncol,fontsize=FONT,**kw)
# 1. Same grouped bars, horizontal for larger numeric labels.
a=pd.read_csv(R/'face_publication/figures/gigachad_counts.csv');fig=canvas(5.75,'One photograph, very different ratings');ax=axis(fig,.12,.20,.94,.88);y=np.arange(7)
for col,lab,c,off in [('men','Men (n=158)',blue,-.18),('women','Women (n=76)',orange,.18)]:
    v=100*a[col]/a[col].sum();bars=ax.barh(y+off,v,.32,label=lab,color=c);ax.bar_label(bars,labels=[f'{x:.1f}' for x in v],padding=4,fontsize=13)
ax.set_yticks(y,[str(i) for i in a.rating]);ax.invert_yaxis();ax.set_xlim(0,36);ax.set_xticks([0,10,20,30]);ax.set_xlabel('Share of respondents (%)');ax.set_ylabel('Rating',labelpad=4);grid(ax);legend(fig,ax,.025);save(fig,'01_gigachad.png')
# 2. Keep all groups and bars. Omit labels only for random subset.
a=pd.read_csv(R/'face_phase3/range_median.csv');order=['London harmonized','Lee harmonized','Kocnar pooled complete','Kleisner Czechia block1','Kleisner Czechia block2','Fiala Cameroon block1','Fiala Cameroon block2'];p=a.pivot(index='group',columns='restriction',values='A1').loc[order]
fig=canvas(6.55,'Agreement falls for similarly rated faces');ax=axis(fig,.32,.23,.96,.89);y=np.arange(len(order));w=.23
for i,(col,l,c) in enumerate([('all','All faces',blue),('random15','15 random',gray),('central15','15 similar',orange)]):
    bars=ax.barh(y+(i-1)*w,p[col],w*.91,label=l,color=c)
    if col!='random15':ax.bar_label(bars,labels=[f'{v:.2f}' for v in p[col]],padding=3,fontsize=13)
ax.set_yticks(y,['London','Lee','Kočnar (pooled)','Kleisner 1','Kleisner 2','Cameroon 1','Cameroon 2']);ax.invert_yaxis();ax.set_xlabel('Single-rater absolute-agreement\nICC');ax.set_xlim(0,.34);ax.set_xticks([0,.1,.2,.3]);grid(ax);legend(fig,ax,.025,ncol=3,columnspacing=1,handlelength=1.3);save(fig,'02_range.png')
# 2b. Same simulation bands. Note outside plotting area, unobscured.
a=pd.read_csv(D/'external_summary.csv').query("metric=='drop_A'");fig=canvas(4.95,'Range restriction depends on selection');ax=axis(fig,.18,.24,.95,.84)
for name,c in [('London',blue),('Lee',teal)]:
    g=a[a.dataset==name].sort_values('proxy_reference_r');x=g.proxy_reference_r.to_numpy();y=g['median'].to_numpy()*100;ax.plot(x,y,'o-',color=c,lw=2,label=name);ax.fill_between(x,g.lower*100,g.upper*100,color=c,alpha=.13)
ax.axhline(0,color=gray,lw=1);grid(ax,'y');ax.set(xlabel='Correlation with reference consensus',ylabel='ICC reduction (%)',xticks=[0,.3,.5,.7,.9,1]);ax.legend(loc='upper left');fig.text(.5,.035,'Below zero: ICC increases after selection.',ha='center',fontsize=NOTE);save(fig,'02b_external.png')
# 3. All four series, markers at actual panel sizes, clear two-column legend.
a=pd.read_csv(R/'face_audit/panel_restriction.csv');fig=canvas(4.95,'Broad differences are easier to recover');ax=axis(fig,.17,.30,.96,.85)
for ds,c in [('London',blue),('Lee',teal)]:
    for sel,sty,marker in [('all','-','o'),('central15','--','s')]:
        q=a[(a.dataset==ds)&(a.selection==sel)].sort_values('panel');ax.plot(q.panel,q.pearson,sty,marker=marker,lw=2.2,ms=6,color=c,label=ds+(' · all' if sel=='all' else ' · similar 15'))
ax.set_ylim(0,1.05);ax.set_xticks([1,10,20]);ax.set_xlabel('Raters in test panel');ax.set_ylabel('Pearson r with reference');grid(ax,'y');legend(fig,ax,.025,ncol=2,columnspacing=1.5);save(fig,'03_panels.png')
# 4. Preserve three interval-generating processes and direct caveat.
a=pd.read_csv(D/'tail_model_summary.csv').query("metric=='tail_rate'");order=['Lee','Kleisner','London','Fiala Cameroon','Fiala Turkey','Kočnar','Jaeger'];names=['Lee','Kleisner','London','Cameroon','Turkey','Kočnar','Jaeger'];fig=canvas(6.55,'Lower-tail preferences vs. models');ax=axis(fig,.24,.38,.96,.89);y=np.arange(len(order))
for model,offset,c,m,label in [('observed',-.23,blue,'o','Observed: rater splits'),('gaussian',0,gray,'s','Gaussian: simulations'),('empirical_shape',.23,teal,'D','Empirical shape: simulations')]:
    g=a[a.model==model].set_index('dataset').loc[order];err(ax,y+offset,g['median'].to_numpy()*100,g.lower.to_numpy()*100,g.upper.to_numpy()*100,c,m,label)
ax.set_yticks(y,names);ax.invert_yaxis();ax.set_xlim(left=-.04);grid(ax);ax.set_xlabel('Personal top-decile credit (%)');legend(fig,ax,.115,ncol=1,labelspacing=.35);fig.text(.5,.025,'Intervals describe different sources of variability.\nOverlap is not a formal hypothesis test.',ha='center',fontsize=NOTE);save(fig,'04_lower_tail.png')
# 5. Crossed intervals, same sorted country estimates.
a=pd.read_csv(P/'cross_culture_bootstrap.csv').sort_values('point',ascending=False);y=np.arange(len(a));fig=canvas(5.95,'Shared judgments across sampled countries');ax=axis(fig,.24,.18,.96,.88);err(ax,y,a.point.to_numpy(),a.lower.to_numpy(),a.upper.to_numpy());ax.set_yticks(y,a.country);ax.invert_yaxis();ax.set_xlim(0,1);ax.set_xticks([0,.2,.4,.6,.8,1]);ax.set_xlabel('Pearson r with other countries’ consensus');grid(ax);save(fig,'05_cross_culture.png')
# 6. Same point estimates and crossed intervals, uniform labels, clear separation.
s=pd.read_csv(D/'kramer_bootstrap_summary.csv').query("mode=='crossed'").set_index('metric');pt=pd.read_csv(D/'kramer_bootstrap.csv').query("mode=='point'").iloc[0];fig=canvas(6.95,'Reproducible rating variation');axes=[axis(fig,.42,.51,.96,.83),axis(fig,.42,.12,.96,.30)]
for ax,keys,labels in [(axes[0],['shared','rater','interaction','residual'],['Shared face\nevaluation','Persistent rater\ntendency','Reproducible\nrater × face','Block-specific\nvariation']),(axes[1],['private_share','rank_private_share'],['Numerical ratings','Within-person ranks'])]:
    yy=np.arange(len(keys));med=pt[keys].to_numpy(dtype=float)*100;lo=s.loc[keys,'lower'].to_numpy()*100;hi=s.loc[keys,'upper'].to_numpy()*100;err(ax,yy,med,lo,hi);ax.set_yticks(yy,labels);ax.set_ylim(len(keys)-.5,-.5);ax.set_xlim(0,70);ax.set_xticks([0,20,40,60]);ax.xaxis.set_major_formatter(PercentFormatter(100));grid(ax)
fig.text(.045,.875,'A. Share of total variance',fontsize=FONT,fontweight='bold');fig.text(.045,.365,'B. Interaction share of reproducible\n    face-specific variance',fontsize=FONT,fontweight='bold');save(fig,'06_variance.png')
# 7. Sex-specific horizontal scales retained, numeric annotations and clear legend.
a=pd.read_csv(D/'roth_null_summary.csv');b=pd.read_csv(D/'roth_disjoint_summary.csv');fig=canvas(6.45,'Does noisy consensus explain the gain?');axes=[axis(fig,.32,.58,.96,.78),axis(fig,.32,.15,.96,.35)]
for ax,sex,title,limits in [(axes[0],'F','Women',(-.08,.12)),(axes[1],'M','Men',(-.035,.05))]:
    g=a[(a.sex==sex)&(a.model=='shared_only_actor_sd_0')&(a.metric=='delta_auc')].iloc[0];ob=a[(a.sex==sex)&(a.model=='observed')&(a.metric=='delta_auc')].iloc[0];h=b[(b.sex==sex)&(b.actor_sd==0)&(b.metric=='null_auc')].iloc[0];od=b[(b.sex==sex)&(b.actor_sd==0)&(b.metric=='observed_auc')].iloc[0]
    med=np.array([g['median'],h['median']]);lo=np.array([g.lower,h.lower]);hi=np.array([g.upper,h.upper]);obs=np.array([ob['median'],od['median']]);y=np.arange(2);err(ax,y,med,lo,hi,gray,'s','Shared-only model');ax.scatter(obs,y,color=teal,s=65,label='Observed',zorder=5)
    for j,v in enumerate(obs):ax.annotate(f'{v:+.3f}',(v,j),xytext=(0,10),textcoords='offset points',ha='center',fontsize=13,color=teal)
    ax.set_yticks(y,['Leave-one-out','Disjoint panels']);ax.set_ylim(1.65,-.65);ax.axvline(0,color=gray,lw=1,ls='--');grid(ax);ax.set_xlim(*limits);ax.set_xticks([-.08,-.04,0,.04,.08,.12] if sex=='F' else [-.03,-.015,0,.015,.03,.045]);ax.tick_params(axis='x',labelsize=13);ax.set_title(title,fontsize=FONT,pad=9);ax.set_xlabel('Increment in mean within-event AUC',fontsize=FONT)
handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.90),ncol=2,fontsize=FONT);fig.text(.5,.025,'Horizontal scales differ between sexes.',ha='center',fontsize=NOTE,fontweight='bold');save(fig,'08b_roth_null.png')
# S1. Same recurrence estimates and split intervals.
k=pd.read_csv(R/'face_audit/kramer_matched_benchmark.csv',skiprows=3,header=None,names=['top','bottom','same','same_lo','same_hi','other','other_lo','other_hi','first','first_lo','first_hi']);k=k[k.top==.1].set_index('bottom').loc[[1,.3,.2,.1]];fig=canvas(4.8,'Exploratory: recurrence of favorites');ax=axis(fig,.37,.25,.96,.82);y=np.arange(4)
for col,c,m,o,label in [('same',teal,'o',-.13,'Same observer'),('other',gray,'s',.13,'Different observer')]:err(ax,y+o,k[col].to_numpy()*100,k[col+'_lo'].to_numpy()*100,k[col+'_hi'].to_numpy()*100,c,m,label)
ax.set_yticks(y,['All 20 faces','Bottom 30%\n(6 faces)','Bottom 20%\n(4 faces)','Bottom 10%\n(2 faces)']);ax.invert_yaxis();ax.set_xlim(-1,65);ax.set_xticks([0,20,40,60]);ax.xaxis.set_major_formatter(PercentFormatter(100));grid(ax);ax.set_xlabel('Expected top-decile recurrence');legend(fig,ax,.025,ncol=2,columnspacing=1);save(fig,'07_repeat.png')
# S2. Original odds ratios and log-scale intervals, short wrapped labels.
ro=pd.read_csv(R/'face_phase4/roth_models.csv');ro=ro[(ro.outcome=='date_again')&(ro.model=='con+own_mean+private')&ro.group.isin(['women','men'])&ro.term.isin(['con','private'])];fig=canvas(4.4,'Personal judgments and dating interest');ax=axis(fig,.38,.23,.96,.83)
for i,(g,term) in enumerate([('women','con'),('women','private'),('men','con'),('men','private')]):
    x=ro[(ro.group==g)&(ro.term==term)].iloc[0];ax.errorbar(x.OR,3-i,xerr=[[x.OR-x.lo],[x.hi-x.OR]],fmt='o',capsize=3,lw=2,color=blue if term=='con' else teal);ax.text(x.hi*1.04,3-i,f'{x.OR:.2f}',va='center',fontsize=13)
ax.set_yticks(range(4),['Men · individual\ndeviation','Men · consensus','Women · individual\ndeviation','Women · consensus']);ax.axvline(1,color=gray,ls='--');ax.set_xscale('log');ax.set_xticks([1,2,3,4,5],['1','2','3','4','5']);ax.xaxis.set_minor_locator(NullLocator());ax.xaxis.set_minor_formatter(NullFormatter());ax.set_xlim(.9,5.8);ax.set_ylim(-.5,3.5);ax.set_xlabel('Odds ratio per point (log scale)');grid(ax);save(fig,'08_dating.png')
print('Regenerated ten figures from unchanged aggregate inputs.')
