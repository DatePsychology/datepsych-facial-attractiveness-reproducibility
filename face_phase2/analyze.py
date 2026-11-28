import numpy as np, pandas as pd, zipfile, io, pathlib, sys
from scipy.stats import rankdata, spearmanr
import statsmodels.api as sm
P=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else '/mnt/data'); O=pathlib.Path(__file__).parent
rng=np.random.default_rng(20261128)
with zipfile.ZipFile(P/'5047666.zip') as z:
 l=pd.read_csv(z.open('london_faces_ratings.csv')); f=pd.read_csv(z.open('london_faces_info.csv'),dtype={'face_id':str})
with zipfile.ZipFile(P/'xuz9r-osfstorage-archive(1).zip') as z:
 with zipfile.ZipFile(io.BytesIO(z.read('data_and_analysis.zip'))) as a:
  lee={s:pd.read_csv(a.open('3dsk_'+s+'_att.csv')) for s in ['men','women']}; met=pd.read_csv(a.open('3dsk_facial_metrics.csv')).set_index('stim_id')
assert l.shape==(2513,105) and set(l.columns[3:])==set('X'+f.face_id)
assert all(d.shape==(200,53) for d in lee.values())
mat={}; ids={}
for target in ['male','female']:
 cols=list('X'+f.loc[f.face_gender==target,'face_id']); ids['London',target]=cols
 for sex,pref in [('female','men'),('male','women'),('male','men'),('female','women'),('female','all'),('male','all')]:
  sel=(l.rater_age>=18)&(l.rater_sex==sex)&((l.rater_sexpref==pref) if pref!='all' else True)
  mat['London',target,sex,pref]=l.loc[sel,cols].to_numpy(float)
 d=lee['men' if target=='male' else 'women']; cols=list(d.columns[3:]); ids['Lee',target]=cols
 assert set(cols)==set(met[met.face_sex==target.title()].index)
 for sex,pref in [('female','men'),('male','women')]: mat['Lee',target,sex,pref]=d.loc[(d.sex==sex)&(d.sexpref==pref),cols].to_numpy(float)
assert all(np.isfinite(x).all() and x.min()>=1 and x.max()<=7 for x in mat.values())
def icc(x): # rater x face; transposed for ANOVA targets x raters conceptually
 k,n=x.shape; g=x.mean(); fm=x.mean(0); rm=x.mean(1); a=k*np.sum((fm-g)**2)/(n-1); b=n*np.sum((rm-g)**2)/(k-1); e=np.sum((x-rm[:,None]-fm+g)**2)/((k-1)*(n-1));
 return np.array([(a-e)/(a+(k-1)*e+k*(b-e)/n),(a-e)/(a+(k-1)*e),(a-e)/(a+(b-e)/n),(a-e)/a,(a-e)/k,(b-e)/n,e])
def booticc(x,B=500):
 k,n=x.shape; return np.quantile([icc(x[np.ix_(rng.integers(k,size=k),rng.integers(n,size=n))])[0] for _ in range(B)],[.025,.975])
rows=[]; names=['A1','C1','Ak','Ck_alpha','face_var','rater_var','residual_var']
for key,x in mat.items():
 for ori in ['correct','reversed']:
  y=x if ori=='correct' else x.T; vals=icc(y); row=dict(zip(['dataset','target','rater','pref'],key),orientation=ori,raters=y.shape[0],faces=y.shape[1],**dict(zip(names,vals)))
  if ori=='correct': row.update(zip(['boot_lo','boot_hi'],booticc(y)))
  rows.append(row)
pd.DataFrame(rows).to_csv(O/'icc.csv',index=False)
# sex contrasts
rows=[]; face_rows=[]
for ds,t in ids:
 for m,fem in [('women','men'),('men','men'),('all','all')]:
  if (ds,t,'male',m) not in mat: continue
  a,b=mat[ds,t,'male',m],mat[ds,t,'female',fem]; n=a.shape[1]; dif=a.mean(0)-b.mean(0)
  bs=[]
  for _ in range(500):
   j=rng.integers(n,size=n); bs.append(a[np.ix_(rng.integers(len(a),size=len(a)),j)].mean()-b[np.ix_(rng.integers(len(b),size=len(b)),j)].mean())
  rows.append([ds,t,m,fem,len(a),len(b),a.mean(),b.mean(),dif.mean(),*np.quantile(bs,[.025,.975]),dif.min(),dif.max(),np.mean(dif>0),np.corrcoef(a.mean(0),b.mean(0))[0,1]])
  for j,v in enumerate(dif): face_rows.append([ds,t,m,fem,j,v])
pd.DataFrame(rows,columns='dataset target male_pref female_pref nm nf male_mean female_mean gap lo hi min max frac_pos consensus_r'.split()).to_csv(O/'sex.csv',index=False)
pd.DataFrame(face_rows,columns='dataset target male_pref female_pref face_index gap'.split()).to_csv(O/'face_gaps.csv',index=False)
# only primary groups for predictive, range, tail; both targets
pr=[]; rr=[]; tr=[]; pred=[]
for key,x in mat.items():
 ds,t,s,p=key
 if (s,p) not in [('female','men'),('male','women')]: continue
 n=x.shape[1]; k=x.shape[0]
 for it in range(250):
  ix=rng.permutation(k); ref=x[ix[:k//2]]; test=x[ix[k//2:]]; mu=ref.mean(0); order=np.argsort(mu,kind='stable'); q=int(np.ceil(.2*n));
  # individual prediction based on independent means (all test raters)
  pred.append([*key,it,np.mean(np.abs(test-mu)),np.sqrt(np.mean((test-mu)**2)),np.sqrt(np.mean((test-ref.mean())**2))])
  for h in [1,5,10,20,40]:
   if h>len(test): continue
   est=test[rng.choice(len(test),h,replace=False)].mean(0); eo=np.argsort(est,kind='stable'); err=est-mu
   r=np.corrcoef(est,mu)[0,1] if est.std()>0 else np.nan
   rho=spearmanr(est,mu).statistic if est.std()>0 else np.nan
   pr.append([*key,it,h,r,rho,np.abs(err).mean(),np.sqrt((err**2).mean()),np.mean(abs(err)<=1),len(set(eo[:q])&set(order[:q]))/q,len(set(eo[-q:])&set(order[-q:]))/q])
  if it<200:
   central=np.argsort(abs(mu-np.median(mu)),kind='stable')[:15]; random=rng.choice(n,15,replace=False)
   for label,j in [('all',np.arange(n)),('central15',central),('random15',random)]: rr.append([*key,it,label,np.std(mu[j],ddof=1),*icc(test[:,j])[:4]])
  ranks=rankdata(test,axis=1,method='average'); top=ranks>=(.9*n+.5)
  for pct in [.1,.2,.3,1.]:
   j=order[:int(np.ceil(n*pct))]; v=test[:,j]; tr.append([*key,it,pct,len(j),v.mean(),np.mean(v>=5),np.mean(v>=6),np.mean(top[:,j]),np.mean(v==1),np.mean(v.std(0,ddof=1))])
for data,cols,name in [(pr,'dataset target rater pref iteration panel pearson spearman mae rmse within1 bottom20 top20','panels'),(rr,'dataset target rater pref iteration restriction ref_sd A1 C1 Ak Ck','range'),(tr,'dataset target rater pref iteration bottom_fraction faces mean positive high personal_top10 floor mean_sd','tail'),(pred,'dataset target rater pref iteration mae rmse_face rmse_constant','individual_prediction')]:
 d=pd.DataFrame(data,columns=cols.split()); d.to_csv(O/(name+'_draws.csv'),index=False); keys=[c for c in ['dataset','target','rater','pref','panel','restriction','bottom_fraction'] if c in d]; vals=[c for c in d.columns if c not in keys+['iteration']]; d.groupby(keys)[vals].agg(['mean','median',lambda z:z.quantile(.05),lambda z:z.quantile(.95)]).to_csv(O/(name+'_summary.csv'))
# Lee morphology, face level, by group and M-F gap
rows=[]
for t in ['male','female']:
 a=mat['Lee',t,'male','women']; b=mat['Lee',t,'female','men']; m=met.loc[ids['Lee',t],['sex_dim','dist','asym']].copy(); m['asym']=met.loc[ids['Lee',t],'asym_z'].clip(upper=3); m=(m-m.mean())/m.std(ddof=1); m['sex_dim2']=m.sex_dim**2
 for outcome,y in [('men',a.mean(0)),('women',b.mean(0)),('gap',a.mean(0)-b.mean(0)),('pooled',(a.mean(0)+b.mean(0))/2)]:
  for model,features in [('unadjusted',['sex_dim']),('linear',['sex_dim','dist','asym']),('quadratic',['sex_dim','sex_dim2','dist','asym'])]:
   X=sm.add_constant(m[features]); fit=sm.OLS(y,X).fit(cov_type='HC3',use_t=True); ci=fit.conf_int(); loo=np.sqrt(np.mean((fit.resid/(1-fit.get_influence().hat_matrix_diag))**2));
   for term in features: rows.append([t,outcome,model,term,fit.params[term],ci.loc[term,0],ci.loc[term,1],fit.pvalues[term],fit.rsquared_adj,loo])
pd.DataFrame(rows,columns='target outcome model term beta lo hi p adj_r2 loo_rmse'.split()).to_csv(O/'morphology.csv',index=False)
print('done')
