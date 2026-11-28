import pathlib,sys,zipfile,io,tempfile,numpy as np,pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,brier_score_loss
from scipy.special import expit
ROOT=pathlib.Path(sys.argv[1]);REPO=pathlib.Path(sys.argv[2]);OUT=pathlib.Path(__file__).parent;sys.path.insert(0,str(REPO/'face_audit'));from read_rda import Reader
rng=np.random.default_rng(602601)
with zipfile.ZipFile(ROOT/'98vrd-osfstorage-archive(1).zip') as z:
 with zipfile.ZipFile(io.BytesIO(z.read('GAP_harmonize.zip'))) as q:
  nm=next(n for n in q.namelist() if n.endswith('_kramer24a_demographics.rda'))
  with tempfile.NamedTemporaryFile() as f:f.write(q.read(nm));f.flush();demo=Reader(f.name).read()['demos']
demo['age']=pd.to_numeric(demo.RaterAge,errors='coerce');K=[];ids0=None
for scale,w in pd.read_excel(ROOT/'raw data.xlsx',sheet_name=None).items():
 d=w.merge(demo,left_on='PID',right_on='RaterID');d=d[(d.RaterSex=='f')&(d.age>=18)];fs=sorted(c[:-2] for c in w if c.startswith('M') and c.endswith('_1'))
 if len(d)<12:continue
 assert ids0 is None or fs==ids0;ids0=fs;a=d[[f+'_1' for f in fs]].to_numpy(float);b=d[[f+'_2' for f in fs]].to_numpy(float);K.append((a,b))
def center(x):return x-x.mean(0)-x.mean(1)[:,None]+x.mean()
def dec(a,b):
 n,m=a.shape;p=(center(a)*center(b)).sum()/((n-1)*(m-1));f=np.cov(a.mean(0),b.mean(0),ddof=1)[0,1]-p/n;r=np.cov(a.mean(1),b.mean(1),ddof=1)[0,1]-p/m
 def total(x):return np.var(x.mean(0),ddof=1)+np.var(x.mean(1),ddof=1)+(center(x)**2).sum()/((n-1)*(m-1))*(1-1/n-1/m)
 t=(total(a)+total(b))/2;return [f/t,r/t,p/t,(t-f-r-p)/t,p/(p+f)]
B=[]
for mode in ['point','rater_only','face_only','crossed']:
 for i in range(1 if mode=='point' else 3000):
  j=rng.integers(20,size=20) if mode in ['face_only','crossed'] else np.arange(20);v=[];w=[]
  for a,b in K:
   k=rng.integers(len(a),size=len(a)) if mode in ['rater_only','crossed'] else np.arange(len(a));aa=a[np.ix_(k,j)];bb=b[np.ix_(k,j)];v.append(dec(aa,bb));w.append(dec(rankdata(aa,axis=1),rankdata(bb,axis=1)))
  B.append([mode,i,*np.mean(v,0),np.mean(w,0)[-1]])
pd.DataFrame(B,columns='mode draw shared rater interaction residual private_share rank_private_share'.split()).to_csv(OUT/'kramer_bootstrap.csv',index=False);print('Kramer done',flush=True)
# Roth: conditional Gaussian shared-only model on the actual observed rating design. Fit covariance components across all panels of each sex.
with zipfile.ZipFile(ROOT/'5 - Processed data.zip') as z:
 d=pd.read_csv(z.open('5 - Processed data/DatingResp.csv'),sep='\t');p=pd.read_csv(z.open('5 - Processed data/totalvisual2.csv'),sep=';')
p['slot']=p.Stimulus.str.split('.').str[0].astype(int);d['slot']=(d.partner-1)%10+1;p['own_mean']=p.groupby('Subj').attract_rating.transform('mean');p['centered']=p.attract_rating-p.own_mean
key=['Group','FilePath','Stimulus'];g=p.groupby(key).attract_rating;p['consensus']=(g.transform('sum')-p.attract_rating)/(g.transform('size')-1);p['con']=p.consensus-p.groupby('Subj').consensus.transform('mean');p['private']=p.centered-p.con
p['photo']=p.groupby(key).ngroup();m=p.merge(d,left_on=['Group','Subj','slot'],right_on=['Group','pp','slot'],validate='one_to_one');assert len(m)==482
flow=d.merge(m[['Group','pp','slot']],on=['Group','pp','slot'],how='left',indicator=True);flow.groupby(['Group','sex','_merge'],observed=True).date_again.agg(['size','mean']).reset_index().to_csv(OUT/'roth_flow.csv',index=False)
# conditional on observed ratings: posterior of shared face effect from all raters, no outcome dependence on rating error.
# Event-specific intercepts, general actor rating tendency. Sensitivity adds random actor logit intercept calibrated only illustratively.
R=[];P=[]
for sex in ['F','M']:
 z=m[m.sex==sex].copy().reset_index(drop=True);ids=z.Subj.unique();q=p[p.Subj.isin(ids)].copy();photo=q.groupby('photo').centered.agg(['mean','size','var']);res=(photo['var']*(photo['size']-1)).sum()/(photo['size']-1).sum();between=photo.groupby(photo.index.map(q.drop_duplicates('photo').set_index('photo').Group)).mean(numeric_only=True) # panel mean zero by construction
 # estimate variance of face mean after subtracting measurement variance, weighted across panels
 vs=[]
 for ev,gg in q.groupby('Group'):
  ph=gg.groupby('photo').centered.agg(['mean','size']);vs.append([len(ph)-1,ph['mean'].var()-res*np.mean(1/ph['size'])])
 vf=max(.001,np.average([i[1] for i in vs],weights=[i[0] for i in vs]));var=1/(1/vf+photo['size']/res);post=var*photo['size']/res*photo['mean'];z['latent']=z.photo.map(post);evs=sorted(z.Group.unique());event=pd.get_dummies(z.Group,drop_first=True).to_numpy(float);a=z.own_mean.to_numpy();a-=a.mean();X=np.column_stack([z.latent,a,event]);y=z.date_again.to_numpy(int);fit=LogisticRegression(C=1000,max_iter=1000).fit(X,y);P.append([sex,len(z),len(ids),len(photo),res,vf,fit.coef_[0,0],fit.coef_[0,1],photo['size'].mean()]);base=z[['con','own_mean']].to_numpy();ext=z[['con','own_mean','private']].to_numpy();actor=pd.factorize(z.Subj)[0]
 def evaluate(y):
  dA=[];dB=[]
  for ev in evs:
   te=z.Group.to_numpy()==ev;tr=~te
   if len(np.unique(y[te]))<2 or len(np.unique(y[tr]))<2:continue
   a1=LogisticRegression(C=1,max_iter=1000).fit(base[tr],y[tr]).predict_proba(base[te])[:,1];a2=LogisticRegression(C=1,max_iter=1000).fit(ext[tr],y[tr]).predict_proba(ext[te])[:,1];dA.append(roc_auc_score(y[te],a2)-roc_auc_score(y[te],a1));dB.append(brier_score_loss(y[te],a1)-brier_score_loss(y[te],a2))
  mod=LogisticRegression(C=1000,max_iter=1000).fit(np.column_stack([ext,event]),y);c,_,b=mod.coef_[0,:3];return [np.mean(dA),np.mean(dB),b,c-b,b-(c-b)/photo['size'].mean()]
 R.append([sex,'observed',0,*evaluate(y)])
 for sd in [0,.75,1.5]:
  for i in range(1000):
   f=post+rng.normal(size=len(post))*np.sqrt(var);xx=X.copy();xx[:,0]=z.photo.map(f);lin=fit.decision_function(xx)+sd*rng.normal(size=len(ids))[actor];yy=rng.binomial(1,expit(lin));
   if len(np.unique(yy))<2:continue
   R.append([sex,f'shared_only_actor_sd_{sd}',i,*evaluate(yy)])
 print('Roth',sex,flush=True)
pd.DataFrame(P,columns='sex decisions actors photos noise_variance face_variance outcome_face_coef outcome_tendency_coef mean_full_panel'.split()).to_csv(OUT/'roth_null_calibration.csv',index=False)
pd.DataFrame(R,columns='sex model draw delta_auc delta_brier beta_own beta_consensus precision_contrast'.split()).to_csv(OUT/'roth_null_draws.csv',index=False)
