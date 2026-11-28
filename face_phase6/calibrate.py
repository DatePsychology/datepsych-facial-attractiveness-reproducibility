"""Post-review calibration, conditional on the supplied photo collections. No raw identifiers exported."""
import sys,pathlib,numpy as np,pandas as pd
from scipy.stats import rankdata
ROOT=pathlib.Path(sys.argv[1]).resolve(); REPO=pathlib.Path(sys.argv[2]).resolve(); OUT=pathlib.Path(__file__).parent
# Reuse exact audit loaders/functions, not prior outcome files.
sys.path.insert(0,str(REPO/'face_audit')); sys.argv=[str(REPO/'face_audit/audit.py'),str(ROOT)]
exec((REPO/'face_audit/audit.py').read_text().split('pd.DataFrame(info,')[0]);OUT=pathlib.Path(__file__).resolve().parent
rng=np.random.default_rng(190604)
# External-selection sensitivity: independent reference half, two independent proxy noise vectors per draw.
R=[]
for name in ['London','Lee']:
 x=sets[name]; n,m=x.shape
 for i in range(300):
  ix=rng.permutation(n);mu=x[ix[:n//2]].mean(0); te=x[ix[n//2:]];u=(mu-mu.mean())/mu.std();v=rng.normal(size=m);v-=v.mean();v-=u*np.mean(v*u);v/=v.std();base=icc(te)
  for r in [0,.3,.5,.7,.9,1.]:
   s=r*u+np.sqrt(1-r*r)*v;ids=np.argsort(abs(s-np.median(s)))[:15];a,c=icc(te[:,ids]);R.append([name,i,r,np.var(s[ids])/np.var(s),base[0],a,base[1],c,1-a/base[0],1-c/base[1]])
pd.DataFrame(R,columns='dataset draw proxy_reference_r retained_proxy_variance full_A restricted_A full_C restricted_C drop_A drop_C'.split()).to_csv(OUT/'external_restriction.csv',index=False)
# Marginal-preserving Gaussian copula null. Exact original assignment and each row's rating histogram.
# Calibration statistic: across-face mean of pair products among standardized scores from different raters.
def agreement(x):
 with np.errstate(invalid='ignore',divide='ignore'):
  mu=np.nanmean(x,axis=1);sd=np.nanstd(x,axis=1);z=(x-mu[:,None])/np.where(sd>0,sd,1)[:,None]
 count=np.isfinite(z).sum(0);num=np.nansum(z,0)**2-np.nansum(z*z,0);den=count*(count-1);return np.mean(num[den>0]/den[den>0])
def tail(x,ix):
 n,m=x.shape;a=ix[:n//2];b=ix[n//2:];ca=np.isfinite(x[a]).sum(0);cb=np.isfinite(x[b]).sum(0);j=np.where((ca>=5)&(cb>=5))[0]
 if len(j)<10:return None
 mu=mean(x[a]);order=j[np.argsort(mu[j],kind='stable')];k=int(np.ceil(.1*len(j)));ids=order[:k];r=ranks(x[b],.1);per=mean(r)[ids];return (np.mean(per),np.std(per),np.min(per),np.max(per),len(ids),len(j))
rows=[];cal=[];boot=[];face=[]
for name,x in sets.items():
 if name=='London all women':continue
 n,m=x.shape;mask=np.isfinite(x);sorted_x=np.sort(x,axis=1);obs=agreement(x);mu=mean(x);emp=(mu-mu.mean())/mu.std()
 # exact mask and per-rater ordinal distributions; normal noise ranks mapped onto observed sorted values.
 def sim(r,f,e):
  z=np.sqrt(r)*f[None,:]+np.sqrt(1-r)*e;z[~mask]=np.inf;order=np.argsort(z,axis=1);y=np.empty_like(x);np.put_along_axis(y,order,sorted_x,axis=1);return y
 # Fit latent share with common random numbers; two alternatives, Gaussian random faces vs fixed empirical shape.
 for mode in ['gaussian','empirical_shape']:
  seeds=rng.integers(2**32,size=24);grid=np.linspace(0,.99,12);g=[]
  for r in grid:
   vals=[]
   for seed in seeds:
    rr=np.random.default_rng(seed);f=rr.normal(size=m) if mode=='gaussian' else emp;e=rr.normal(size=(n,m));vals.append(agreement(sim(r,f,e)))
   g.append(np.mean(vals));cal.append([name,mode,r,np.mean(vals),obs])
  rho=float(np.interp(obs,np.maximum.accumulate(g),grid));print(name,mode,obs,rho,flush=True)
  for it in range(180):
   f=rng.normal(size=m) if mode=='gaussian' else emp;e=rng.normal(size=(n,m));y=sim(rho,f,e);ix=rng.permutation(n);v=tail(y,ix)
   if v:rows.append([name,mode,it,rho,agreement(y),*v])
 for it in range(180):
  ix=rng.permutation(n);v=tail(x,ix)
  if v:rows.append([name,'observed',it,np.nan,obs,*v])
  # Per-face estimates from independent halves, plus conditional rater and selected-face resampling.
  a=ix[:n//2];b=ix[n//2:];j=np.where((np.isfinite(x[a]).sum(0)>=5)&(np.isfinite(x[b]).sum(0)>=5))[0];mu=mean(x[a]);ids=j[np.argsort(mu[j],kind='stable')[:int(np.ceil(.1*len(j)))]];r=ranks(x[b],.1)
  for jj in ids:face.append([name,it,int(jj),mean(r[:,jj],None),mu[jj]])
  if mask.all():
   for z in range(10):
    bi=rng.integers(len(b),size=len(b));fi=rng.choice(ids,len(ids),replace=True);boot.append([name,it,z,np.mean(r[np.ix_(bi,fi)])])
 cols='dataset model draw latent_share agreement tail_rate face_sd face_min face_max selected eligible'.split();pd.DataFrame(rows,columns=cols).to_csv(OUT/'tail_model_draws.csv',index=False);pd.DataFrame(cal,columns='dataset model latent_share simulated_agreement observed_agreement'.split()).to_csv(OUT/'tail_calibration.csv',index=False)
pd.DataFrame(boot,columns='dataset split bootstrap tail_rate'.split()).to_csv(OUT/'tail_conditional_bootstrap.csv',index=False)
pd.DataFrame(face,columns='dataset split anonymous_face_index top_credit reference_mean'.split()).to_csv(OUT/'tail_face_heterogeneity.csv',index=False)
print('calibration finished')
