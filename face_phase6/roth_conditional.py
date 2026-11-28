"""Sensitivity null: binary responses independent conditional on additive actor + target logits.
Condition on margins and assignment mask; 2x2 swaps produce a uniform stationary distribution.
Exploratory MCMC diagnostic, not independent replication or causal identification.
"""
import pathlib,sys,zipfile,itertools,numpy as np,pandas as pd
ROOT=pathlib.Path(sys.argv[1]);OUT=pathlib.Path(__file__).parent
with zipfile.ZipFile(ROOT/'5 - Processed data.zip') as z:
 d=pd.read_csv(z.open('5 - Processed data/DatingResp.csv'),sep='\t');p=pd.read_csv(z.open('5 - Processed data/totalvisual2.csv'),sep=';')
p['slot']=p.Stimulus.str.split('.').str[0].astype(int);d['slot']=(d.partner-1)%10+1
m=p.merge(d,left_on=['Group','Subj','slot'],right_on=['Group','pp','slot'],validate='one_to_one');assert len(m)==482
rng=np.random.default_rng(202606);blocks=[];meta=[]
for (sex,ev),g in m.groupby(['sex','Group']):
 a=g.pivot(index='pp',columns='partner',values='date_again').to_numpy();x=g.pivot(index='pp',columns='partner',values='attract_rating').to_numpy();n,k=a.shape;cycles=[]
 for i,j in itertools.combinations(range(n),2):
  for u,v in itertools.combinations(range(k),2):
   ix=np.array([i*k+u,i*k+v,j*k+u,j*k+v]);
   if np.isfinite(a.ravel()[ix]).all():cycles.append(ix)
 cycles=np.array(cycles);arr=a.ravel();xr=x.ravel();delta=xr[cycles[:,0]]-xr[cycles[:,1]]-xr[cycles[:,2]]+xr[cycles[:,3]];obs=np.nansum(arr*xr);blocks.append((sex,ev,arr,xr,cycles,delta,obs));meta.append([sex,ev,n,k,int(np.isfinite(a).sum()),len(cycles),int(np.nansum(a)),obs])
rows=[];diagn=[]
for sex,ev,arr,xr,cyc,delta,obs in blocks:
 for chain in range(4):
  y=arr.copy();t=obs;accept=0;out=[];steps=10000+300*1000;ii=rng.integers(len(cyc),size=steps)
  for k,c in enumerate(ii):
   ix=cyc[c];a,b,c1,d=y[ix]
   if a==d and b==c1 and a!=b:
    t+=(1-2*a)*delta[c];y[ix]=1-y[ix];accept+=1
   if k>=10000 and (k-10000)%300==0:out.append(t)
  assert np.allclose(np.nansum(y*xr),t);assert np.array_equal(np.nansum(y.reshape(-1,meta[[i[:2] for i in meta].index([sex,ev])][3]),axis=0),np.nansum(arr.reshape(-1,meta[[i[:2] for i in meta].index([sex,ev])][3]),axis=0))
  diagn.append([sex,ev,chain,accept/steps,np.mean(out),np.std(out),obs]);rows.extend([sex,ev,chain,i,v,obs] for i,v in enumerate(out))
pd.DataFrame(meta,columns='sex event actors targets n cycles yes observed'.split()).to_csv(OUT/'roth_margin_blocks.csv',index=False)
pd.DataFrame(diagn,columns='sex event chain accept_rate mean sd observed'.split()).to_csv(OUT/'roth_margin_diagnostics.csv',index=False)
pd.DataFrame(rows,columns='sex event chain draw statistic observed'.split()).to_csv(OUT/'roth_margin_draws.csv',index=False)
