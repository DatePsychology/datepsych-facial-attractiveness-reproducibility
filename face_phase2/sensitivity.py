# Post-protocol exploratory checks; import main code without re-running analysis.
from pathlib import Path
import sys
src=Path(__file__).with_name('analyze.py').read_text().split('rows=[]; names=')[0]
exec(src)
rng=np.random.default_rng(20261129)
# Exact 3--4 band eligibility + reversed range restriction (not direct CFD reconstruction).
rows=[]; tails=[]
for (ds,t,s,p),x in mat.items():
 if (s,p) not in [('female','men'),('male','women')]: continue
 for it in range(200):
  ix=rng.permutation(len(x)); ref=x[ix[:len(x)//2]]; test=x[ix[len(x)//2:]]; mu=ref.mean(0); n=len(mu)
  eligible=np.flatnonzero((mu>3)&(mu<4)); central=np.argsort(abs(mu-np.median(mu)),kind='stable')[:15]; random=rng.choice(n,15,replace=False)
  subsets={'all':np.arange(n),'central15':central,'random15':random,'exact3to4':eligible}
  if len(eligible)>=15: subsets['exact3to4_random15']=rng.choice(eligible,15,replace=False)
  for label,j in subsets.items():
   if len(j)<2: continue
   for orientation in ['correct','reversed']:
    a=test[:,j] if orientation=='correct' else test[:,j].T
    rows.append([ds,t,s,p,it,label,len(j),len(eligible),orientation,*icc(a)[:4]])
  if t=='male' and s=='female':
   order=np.argsort(mu,kind='stable'); j=order[:int(np.ceil(n*.1))]; pos=(test[:,j]>=5).mean(0); high=(test[:,j]>=6).mean(0)
   tails.append([ds,it,len(j),pos.min(),pos.max(),high.min(),high.max(),np.mean(pos>0),np.mean(high>0)])
for dat,col,fn in [(rows,'dataset target rater pref iteration subset nfaces eligible orientation A1 C1 Ak Ck','range_sensitivity'),(tails,'dataset iteration nfaces min_pos max_pos min_high max_high frac_any_pos frac_any_high','tail_heterogeneity')]:
 pd.DataFrame(dat,columns=col.split()).to_csv(O/(fn+'.csv'),index=False)
# verification: direct raw alpha for each matrix and ANOVA consistency average equivalence
for key,x in mat.items():
 for a in (x,x.T):
  k=a.shape[0]; alpha=k/(k-1)*(1-a.var(axis=1,ddof=1).sum()/a.sum(axis=0).var(ddof=1)); assert abs(alpha-icc(a)[3])<1e-10
print('alpha identity verified on every matrix')
