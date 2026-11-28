"""Shared-only conditional posterior predictive calibration with genuinely disjoint reference/test raters."""
import pathlib,sys,zipfile,numpy as np,pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,brier_score_loss
ROOT=pathlib.Path(sys.argv[1]);OUT=pathlib.Path(__file__).parent;rng=np.random.default_rng(626102)
with zipfile.ZipFile(ROOT/'5 - Processed data.zip') as z:
 d=pd.read_csv(z.open('5 - Processed data/DatingResp.csv'),sep='\t');p=pd.read_csv(z.open('5 - Processed data/totalvisual2.csv'),sep=';')
p['slot']=p.Stimulus.str.split('.').str[0].astype(int);d['slot']=(d.partner-1)%10+1;p['own_mean']=p.groupby('Subj').attract_rating.transform('mean');p['centered']=p.attract_rating-p.own_mean;key=['Group','FilePath','Stimulus'];p['photo']=p.groupby(key).ngroup();m=p.merge(d,left_on=['Group','Subj','slot'],right_on=['Group','pp','slot'],validate='one_to_one');assert len(m)==482
R=[]
for sex in ['F','M']:
 z=m[m.sex==sex].copy().reset_index(drop=True);z['index']=np.arange(len(z));ids=z.Subj.unique();q=p[p.Subj.isin(ids)].copy();photo=q.groupby('photo').centered.agg(['mean','size','var']);res=(photo['var']*(photo['size']-1)).sum()/(photo['size']-1).sum();vs=[]
 for ev,gg in q.groupby('Group'):
  ph=gg.groupby('photo').centered.agg(['mean','size']);vs.append([len(ph)-1,ph['mean'].var()-res*np.mean(1/ph['size'])])
 vf=max(.001,np.average([i[1] for i in vs],weights=[i[0] for i in vs]));var=1/(1/vf+photo['size']/res);post=var*photo['size']/res*photo['mean'];z['latent']=z.photo.map(post);evs=sorted(z.Group.unique());event=pd.get_dummies(z.Group,drop_first=True).to_numpy(float);X=np.column_stack([z.latent,z.own_mean,event]);y=z.date_again.to_numpy(int);fit=LogisticRegression(C=1000,max_iter=1000).fit(X,y);actor=pd.factorize(z.Subj)[0]
 def scores(y,base,ext,g):
  a=[]
  for ev in np.unique(g):
   te=g==ev;tr=~te
   if len(np.unique(y[te]))<2 or len(np.unique(y[tr]))<2:continue
   v=LogisticRegression(C=1,max_iter=1000).fit(base[tr],y[tr]).predict_proba(base[te])[:,1];w=LogisticRegression(C=1,max_iter=1000).fit(ext[tr],y[tr]).predict_proba(ext[te])[:,1];a.append([ev,roc_auc_score(y[te],w)-roc_auc_score(y[te],v),brier_score_loss(y[te],v)-brier_score_loss(y[te],w)])
  return pd.DataFrame(a,columns=['event','delta_auc','delta_brier'])
 for i in range(240):
  pp=[]
  for ev,g in q.groupby('Group'):
   jj=rng.permutation(g.Subj.unique());ref=g[g.Subj.isin(jj[:len(jj)//2])];test=g[g.Subj.isin(jj[len(jj)//2:])].copy();ref=ref.groupby(key).centered.mean().rename('ref');test=test.join(ref,on=key);test['dev']=test.centered-test.ref;pp.append(test)
  s=pd.concat(pp).dropna(subset=['ref','dev']).merge(z[['Group','Subj','slot','index']],on=['Group','Subj','slot'],validate='one_to_one');ix=s['index'].to_numpy();base=s[['ref','own_mean']].to_numpy();ext=s[['ref','own_mean','dev']].to_numpy();g=s.Group.to_numpy();obs=scores(y[ix],base,ext,g)
  for sd in [0,.75]:
   f=post+rng.normal(size=len(post))*np.sqrt(var);xx=X.copy();xx[:,0]=z.photo.map(f);yy=rng.binomial(1,expit(fit.decision_function(xx)+sd*rng.normal(size=len(ids))[actor]));null=scores(yy[ix],base,ext,g);v=obs.merge(null,on='event',suffixes=('_obs','_null'))
   if len(v):R.append([sex,i,sd,len(v),*v.iloc[:,1:].mean().to_numpy()])
 print(sex,'done',flush=True)
pd.DataFrame(R,columns='sex draw actor_sd events observed_auc observed_brier null_auc null_brier'.split()).to_csv(OUT/'roth_disjoint_null.csv',index=False)
