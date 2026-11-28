"""Focused post-review checks. Run: python face_publication_v3/review_checks.py DATA_DIR REPO_DIR.
Exact conditional null counts binary tables with fixed margins and observed cells.
Crossed bootstrap jointly resamples faces across countries and independently resamples raters.
"""
import sys, pathlib, zipfile, io, tempfile, itertools, math
from collections import Counter
from functools import lru_cache
import numpy as np, pandas as pd
from scipy.stats import truncnorm
ROOT=pathlib.Path(sys.argv[1]); REPO=pathlib.Path(sys.argv[2]); OUT=pathlib.Path(__file__).parent
sys.path.insert(0,str(REPO/'face_audit')); from read_rda import Reader
with zipfile.ZipFile(ROOT/'5 - Processed data.zip') as z:
 d=pd.read_csv(z.open('5 - Processed data/DatingResp.csv'),sep='\t');p=pd.read_csv(z.open('5 - Processed data/totalvisual2.csv'),sep=';')
p['slot']=p.Stimulus.str.split('.').str[0].astype(int);d['slot']=(d.partner-1)%10+1
m=p.merge(d,left_on=['Group','Subj','slot'],right_on=['Group','pp','slot'],validate='one_to_one');assert len(m)==482

def distribution(a,x):
 mask=np.isfinite(a); assert np.allclose(x[mask],np.round(x[mask])); row=np.nansum(a,axis=1).astype(int); col=np.nansum(a,axis=0).astype(int)
 opts=[]
 for i in range(len(row)):
  opts.append([(tuple(j),int(sum(x[i,k] for k in j))) for j in itertools.combinations(np.flatnonzero(mask[i]),row[i])])
 order=sorted(range(len(row)),key=lambda i:len(opts[i])); opts=[opts[i] for i in order]; mask=mask[order]; remaining=np.vstack([np.cumsum(mask[::-1],axis=0)[::-1],np.zeros((1,len(col)),int)])
 @lru_cache(None)
 def rec(i,c):
  if i==len(row):return Counter({0:1}) if not any(c) else Counter()
  result=Counter()
  for js,score in opts[i]:
   if any(c[j]==0 for j in js):continue
   new=list(c)
   for j in js:new[j]-=1
   if any(v>lim for v,lim in zip(new,remaining[i+1])):continue
   for s,n in rec(i+1,tuple(new)).items():result[s+score]+=n
  return result
 out=rec(0,tuple(col)); rec.cache_clear(); return out

def convolve(a,b):
 c=Counter()
 for x,n in a.items():
  for y,k in b.items():c[x+y]+=n*k
 return c
blocks={}; draws=[]; rows=[]
def report(sex,label,dist,obs):
 n=sum(dist.values()); ge=sum(k for s,k in dist.items() if s>=obs); mean=sum(s*k for s,k in dist.items())/n
 rows.append([sex,label,obs,mean,str(n),str(ge),ge/n])
 for s,k in sorted(dist.items()): draws.append([sex,label,s,str(k),k/n])
for (sex,ev),g in m.groupby(['sex','Group']):
 a=g.pivot(index='pp',columns='partner',values='date_again').to_numpy(); x=g.pivot(index='pp',columns='partner',values='attract_rating').to_numpy(); obs=int(np.nansum(a*x)); dist=distribution(a,x); blocks[sex,ev]=(dist,obs);report(sex,str(ev),dist,obs);print(rows[-1],flush=True)
for sex in ['F','M']:
 events=[e for s,e in blocks if s==sex]
 for omit in [None]+events:
  dist=Counter({0:1});obs=0
  for e in events:
   if e==omit:continue
   x,y=blocks[sex,e];dist=convolve(dist,x);obs+=y
  report(sex,'all' if omit is None else f'omit {omit}',dist,obs)
pd.DataFrame(rows,columns=['sex','event_set','observed','null_mean','total_tables','upper_tail_tables','upper_tail_probability']).to_csv(OUT/'roth_exact.csv',index=False)
pd.DataFrame(draws,columns=['sex','event_set','statistic','count','probability']).to_csv(OUT/'roth_exact_distribution.csv',index=False)
# cross-country resampling, same data restrictions as external_empirical.py
with zipfile.ZipFile(ROOT/'98vrd-osfstorage-archive(1).zip') as z:
 with zipfile.ZipFile(io.BytesIO(z.read('GAP_harmonize.zip'))) as q:
  nm=next(n for n in q.namelist() if n.endswith('_kocnar.rda'))
  with tempfile.NamedTemporaryFile() as f:f.write(q.read(nm));f.flush();d=next(iter(Reader(f.name).read().values()))
d=d[d.RaterSex.eq('f')&d.FaceSex.eq('M')&d.Attractiveness.ge(1)]; X={c:g.pivot(index='RaterID',columns='StimID',values='Attractiveness') for c,g in d.groupby('Country')}; countries=list(X); cols=X[countries[0]].columns; A=[X[c].reindex(columns=cols).to_numpy(float) for c in countries];assert all(x.shape[1]==60 for x in A)
def corr(means):
 z=means-means.mean(axis=1,keepdims=True);z/=z.std(axis=1,keepdims=True); ref=(z.sum(axis=0)-z)/(len(z)-1);ref-=ref.mean(axis=1,keepdims=True);ref/=ref.std(axis=1,keepdims=True);return (z*ref).mean(axis=1)
point=corr(np.stack([np.nanmean(a,axis=0) for a in A])); rng=np.random.default_rng(161128);boot=[]
for i in range(3000):
 j=rng.integers(60,size=60); means=np.stack([np.nanmean(a[rng.integers(len(a),size=len(a))][:,j],axis=0) for a in A]);boot.append(corr(means))
boot=np.array(boot);df=pd.DataFrame({'country':countries,'point':point,'lower':np.quantile(boot,.025,axis=0),'upper':np.quantile(boot,.975,axis=0),'raters':[len(a) for a in A]});df.to_csv(OUT/'cross_culture_bootstrap.csv',index=False);pd.DataFrame(boot,columns=countries).to_csv(OUT/'cross_culture_draws.csv',index=False); print(df,flush=True); historical=pd.read_csv(REPO/'face_phase3/transport_sensitivity.csv').query('model=="equal_country_z"').set_index('country'); assert np.allclose(point,historical.loc[countries,'consensus_r']); diff=boot[:,countries.index('Estonia')]-boot[:,countries.index('Portugal')]; pd.DataFrame([{'comparison':'Estonia minus Portugal','point':point[countries.index('Estonia')]-point[countries.index('Portugal')],'lower':np.quantile(diff,.025),'upper':np.quantile(diff,.975)}]).to_csv(OUT/'cross_culture_contrast.csv',index=False)
# summary algebra; conditional norm assumptions, standardized alpha, finite reference.
rows=[]
for sex,mu,sd,alpha,n in [('Men',2.98,.8,.9,1439),('Women',3.35,.66,.89,335)]:
 v=truncnorm.var((3-mu)/sd,(4-mu)/sd);q=1-.7**2*(1-v);r=.19;drop=1-q/(1-r+q*r)
 rows.append([sex,v,drop,alpha/(15-alpha*14),alpha/(n-alpha*(n-1))])
pd.DataFrame(rows,columns=['sex','retained_variance','ICC_drop_at_r_0.7','alpha_15_items','alpha_raters_as_items']).to_csv(OUT/'norm_alpha.csv',index=False)
a=pd.read_csv(REPO/'face_audit/icc_restriction.csv');b=pd.read_csv(REPO/'face_audit/panel_restriction.csv');rows=[]
for ds,n in [('London',492),('Lee',50)]:
 r=a.query('dataset==@ds and selection=="central15"').C1.iloc[0];R=lambda k:k*r/(1+(k-1)*r);rows.append([ds,n,r,math.sqrt(R(10)),math.sqrt(R(10)*R(n)),b.query('dataset==@ds and selection=="central15" and panel==10').pearson.iloc[0]])
pd.DataFrame(rows,columns=['dataset','reference_n','ICC_C1','perfect_reference_r','finite_reference_r','observed_r']).to_csv(OUT/'finite_reference.csv',index=False)
