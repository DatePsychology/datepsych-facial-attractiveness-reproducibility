import pathlib,sys,zipfile,io,tempfile
import numpy as np,pandas as pd
from scipy.stats import rankdata,spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,brier_score_loss
ROOT=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else pathlib.Path('/mnt/data'); OUT=pathlib.Path(__file__).parent
from read_rda import Reader
rng=np.random.default_rng(726133)
def raw(name):
 with zipfile.ZipFile(ROOT/'98vrd-osfstorage-archive(1).zip') as outer:
  with zipfile.ZipFile(io.BytesIO(outer.read('GAP_harmonize.zip'))) as inner:
   path=next(n for n in inner.namelist() if n.endswith('/'+name) or n==name)
   with tempfile.NamedTemporaryFile() as f:
    f.write(inner.read(path));f.flush();return next(iter(Reader(f.name).read().values()))
def mean(x,axis=0):
 n=np.isfinite(x).sum(axis=axis);v=np.divide(np.nansum(x,axis=axis),n,out=np.full(np.shape(n),np.nan),where=n>0);return float(v) if axis is None else v
def ranks(x,q,method='fractional'):
 out=np.full_like(x,np.nan,dtype=float)
 for i,row in enumerate(x):
  ok=np.isfinite(row); y=row[ok];n=len(y);lo=rankdata(-y,method='min');hi=rankdata(-y,method='max')
  out[i,ok]=np.clip((q*n-lo+1)/(hi-lo+1),0,1) if method=='fractional' else (rankdata(-y,method='average')<=q*n)
 return out
def icc(x):
 k,n=x.shape;g=x.mean();fm=x.mean(0);rm=x.mean(1);a=k*np.sum((fm-g)**2)/(n-1);b=n*np.sum((rm-g)**2)/(k-1);e=np.sum((x-rm[:,None]-fm+g)**2)/((k-1)*(n-1));return (a-e)/(a+(k-1)*e+k*(b-e)/n),(a-e)/(a+(k-1)*e)
sets={}; info=[]
with zipfile.ZipFile(ROOT/'5047666.zip') as z:
 l=pd.read_csv(z.open('london_faces_ratings.csv'));f=pd.read_csv(z.open('london_faces_info.csv'),dtype={'face_id':str});cols=list('X'+f.loc[f.face_gender=='male','face_id']); a=l[(l.rater_age>=18)&(l.rater_sex=='female')];sets['London']=a.loc[a.rater_sexpref=='men',cols].to_numpy(float);sets['London all women']=a[cols].to_numpy(float)
with zipfile.ZipFile(ROOT/'xuz9r-osfstorage-archive(1).zip') as z:
 with zipfile.ZipFile(io.BytesIO(z.read('data_and_analysis.zip'))) as q:
  a=pd.read_csv(q.open('3dsk_men_att.csv'));sets['Lee']=a.loc[(a.sex=='female')&(a.sexpref=='men'),a.columns[3:]].to_numpy(float)
for name,fn,c in [('Kočnar','_kocnar.rda',None),('Jaeger','_jaeger.rda',None),('Kleisner','_kleisner.rda','Czechia'),('Fiala Cameroon','_fiala-edited.rda','Cameroon'),('Fiala Turkey','_fiala-edited.rda','Turkey')]:
 d=raw(fn);d=d[(d.RaterAge.isna()|d.RaterAge.ge(18))&d.RaterSex.eq('f')&d.FaceSex.eq('M')];d=d if c is None else d[d.Country.eq(c)];
 if name=='Kočnar':d=d[d.Attractiveness.ge(1)]
 x=d.pivot(index='RaterID',columns='StimID',values='Attractiveness').to_numpy(float);sets[name]=x
 info.append([name,len(x),x.shape[1],np.nanmin(x),np.nanmax(x),d.RaterAge.isna().sum(),d.SexOrient.isna().sum()])
pd.DataFrame(info,columns=['dataset','raters','faces','observed_min','observed_max','unknown_age_records','unknown_orientation_records']).to_csv(OUT/'scale_audit.csv',index=False)
# Sensitivity to support, threshold, ties, scale-use-adjusted consensus. Null is uniform random face subset on identical support, not assumed .10 for sparse designs.
rows=[];panel=[];ranges=[]
for name,x in sets.items():
 n,m=x.shape; rk={q:ranks(x,q) for q in [.05,.1,.2]}; mid=ranks(x,.1,'midrank'); xmean=mean(x,1);sd=np.nanstd(x,axis=1);z=(x-xmean[:,None])/np.where(sd>0,sd,1)[:,None]
 for it in range(100):
  i=rng.permutation(n);a=i[:n//2];b=i[n//2:];ca=np.isfinite(x[a]).sum(0);cb=np.isfinite(x[b]).sum(0)
  for support in [5,10,20]:
   j=np.where((ca>=support)&(cb>=support))[0]
   if len(j)<10:continue
   for refmode,mu in [('raw',mean(x[a])),('rater_z',mean(z[a]))]:
    order=j[np.argsort(mu[j],kind='stable')]
    for bottom,top in [(.1,.05),(.1,.1),(.1,.2),(.2,.1),(.3,.1)]:
     k=int(np.ceil(bottom*len(j)));ids=order[:k];test=rk[top][b];v=mean(test);null=mean(v[j],None);val=mean(v[ids],None);rand=mean(v[rng.choice(j,k,replace=False)],None);mi=mean(mean(mid[b],0)[ids],None) if top==.1 else np.nan
     rows.append([name,it,support,refmode,bottom,top,len(j),k,val,null,rand,mi])
  if np.isfinite(x).all():
   mu=x[a].mean(0);test=x[b];central=np.argsort(abs(mu-np.median(mu)))[:15];rand=rng.choice(m,15,replace=False)
   for typ,j in [('all',np.arange(m)),('central15',central),('random15',rand)]:
    A,C=icc(test[:,j]);ranges.append([name,it,typ,A,C]);
    for k in [1,10,20]:
     if len(test)<k:continue
     y=test[rng.choice(len(test),k,replace=False)][:,j].mean(0);panel.append([name,it,typ,k,np.corrcoef(y,mu[j])[0,1],spearmanr(y,mu[j]).statistic,np.mean(abs(y-mu[j]))])
 print('tail completed',name,flush=True)
cols='dataset split support reference bottom top eligible selected favorable null_expected random_subset midrank'.split();d=pd.DataFrame(rows,columns=cols);d.to_csv(OUT/'tail_draws.csv',index=False);d.groupby(cols[:1]+cols[2:6]).median(numeric_only=True).to_csv(OUT/'tail_sensitivity.csv')
for data,cols,nm in [(panel,'dataset split selection panel pearson spearman mae','panel_restriction'),(ranges,'dataset split selection A1 C1','icc_restriction')]:
 d=pd.DataFrame(data,columns=cols.split());d.groupby([c for c in ['dataset','selection','panel'] if c in d]).median(numeric_only=True).to_csv(OUT/(nm+'.csv'))
# Kramer: same scale benchmark, tie treatment, continuous residual reproducibility and alternative ANOVA variance.
with zipfile.ZipFile(ROOT/'98vrd-osfstorage-archive(1).zip') as z:
 with zipfile.ZipFile(io.BytesIO(z.read('GAP_harmonize.zip'))) as q:
  nm=next(n for n in q.namelist() if n.endswith('_kramer24a_demographics.rda'))
  with tempfile.NamedTemporaryFile() as f:f.write(q.read(nm));f.flush();demo=Reader(f.name).read()['demos']
demo['age']=pd.to_numeric(demo.RaterAge,errors='coerce');sheets=pd.read_excel(ROOT/'raw data.xlsx',sheet_name=None)
def center(x):return x-x.mean(0)-x.mean(1)[:,None]+x.mean()
def dec(a,b):
 n,m=a.shape;c=center(a);d=center(b);p=(c*d).sum()/((n-1)*(m-1));f=np.cov(a.mean(0),b.mean(0),ddof=1)[0,1]-p/n;r=np.cov(a.mean(1),b.mean(1),ddof=1)[0,1]-p/m;return p/(f+p),p,f,r
K=[];K2=[]
for scale,w in sheets.items():
 d=w.merge(demo,left_on='PID',right_on='RaterID');d=d[(d.RaterSex=='f')&(d.age>=18)];fs=sorted(c[:-2] for c in w if c.startswith('M') and c.endswith('_1'));a=d[[f+'_1' for f in fs]].to_numpy(float);b=d[[f+'_2' for f in fs]].to_numpy(float);n,m=a.shape
 if n<12:continue
 # Rank normalization removes individual scale offsets and monotone transformations, but ties remain.
 ra=rankdata(a,axis=1);rb=rankdata(b,axis=1);K2.append([scale,n,dec(a,b)[0],dec(ra,rb)[0],np.corrcoef(center(a).ravel(),center(b).ravel())[0,1]])
 for q in [.1,.2]:
  x=ranks(a,q);y=ranks(b,q)
  for i in range(300):
   ix=rng.permutation(n);ref=ix[:n//2];te=ix[n//2:];order=np.argsort(((a[ref]+b[ref])/2).mean(0));
   for bottom in [.1,.2,.3,1]:
    j=order[:int(np.ceil(m*bottom))];u=x[np.ix_(te,j)];v=y[np.ix_(te,j)];jnt=(u*v).mean();other=((u.sum(0)*v.sum(0)-(u*v).sum(0))/(len(te)*(len(te)-1))).mean();K.append([scale,q,i,bottom,u.size,u.mean(),jnt,other])
k=pd.DataFrame(K,columns='scale top split bottom weight first joint other'.split());k.to_csv(OUT/'kramer_tail_draws.csv',index=False)
for c in ['first','joint','other']:k[c]*=k.weight
k=k.groupby(['top','split','bottom'])[['first','joint','other','weight']].sum();k['same_repeat']=k.joint/k['first'];k['other_repeat']=k.other/k['first'];k['first_rate']=k['first']/k.weight;k.groupby(['top','bottom'])[['same_repeat','other_repeat','first_rate']].agg(['median',lambda x:x.quantile(.05),lambda x:x.quantile(.95)]).to_csv(OUT/'kramer_matched_benchmark.csv');pd.DataFrame(K2,columns=['scale','n','raw_private_share','rank_private_share','dyad_residual_r']).to_csv(OUT/'kramer_decomp_sensitivity.csv',index=False)
# Roth: verify key linkage and inspect alternate independent-reference construction using held-out OTHER observers within event.
with zipfile.ZipFile(ROOT/'5 - Processed data.zip') as z:
 d=pd.read_csv(z.open('5 - Processed data/DatingResp.csv'),sep='\t');p=pd.read_csv(z.open('5 - Processed data/totalvisual2.csv'),sep=';')
p['slot']=p.Stimulus.str.split('.').str[0].astype(int);d['slot']=(d.partner-1)%10+1;p['own_mean']=p.groupby('Subj').attract_rating.transform('mean');p['centered']=p.attract_rating-p.own_mean
key=['Group','FilePath','Stimulus'];g=p.groupby(key).attract_rating;p['consensus']=(g.transform('sum')-p.attract_rating)/(g.transform('size')-1);p['con']=p.consensus-p.groupby('Subj').consensus.transform('mean');p['private']=p.centered-p.con
m=p.merge(d,left_on=['Group','Subj','slot'],right_on=['Group','pp','slot'],validate='one_to_one');assert len(m)==482
# Alternative consensus: centered ratings of others. Plus independent half-panel as reference; prediction evaluated on disjoint observers only.
g=p.groupby(key).centered;p['centered_ref']=(g.transform('sum')-p.centered)/(g.transform('size')-1);p['centered_private']=p.centered-p.centered_ref
m=m.merge(p[['Subj','Group','slot','centered_ref','centered_private']],on=['Subj','Group','slot'],validate='one_to_one')
def cv(m,features,C):
 out=[]
 for ev in sorted(m.Group.unique()):
  tr=m[m.Group!=ev];te=m[m.Group==ev];y=te.date_again
  if len(tr)<10 or y.nunique()<2 or tr.date_again.nunique()<2:continue
  mod=LogisticRegression(C=C,max_iter=1000).fit(tr[features],tr.date_again);pr=mod.predict_proba(te[features])[:,1];out.append([ev,len(y),roc_auc_score(y,pr),brier_score_loss(y,pr)])
 return out
R=[]
for sex in ['F','M']:
 z=m[m.sex==sex]
 for C in [.1,1,10,1000]:
  for label,fs in [('original_base',['con','own_mean']),('original_private',['con','own_mean','private']),('centered_base',['centered_ref','own_mean']),('centered_private',['centered_ref','own_mean','centered_private']),('personal',['attract_rating'])]:
   for ev,n,A,B in cv(z,fs,C):R.append([sex,C,label,ev,n,A,B])
pd.DataFrame(R,columns='sex C model event n AUC Brier'.split()).to_csv(OUT/'roth_regularization.csv',index=False)
R=[]
for i in range(100):
 pp=[]
 for (ev,sex),g in p.groupby(['Group','Gender']):
  ids=rng.permutation(g.Subj.unique());ref=g[g.Subj.isin(ids[:len(ids)//2])];test=g[g.Subj.isin(ids[len(ids)//2:])].copy();refs=ref.groupby(key).centered.mean().rename('ref');test=test.join(refs,on=key);test['dev']=test.centered-test.ref;pp.append(test)
 z=pd.concat(pp).dropna(subset=['ref','dev']).merge(d,left_on=['Group','Subj','slot'],right_on=['Group','pp','slot'],validate='one_to_one')
 for sex in ['F','M']:
  zz=z[z.sex==sex];base=cv(zz,['ref','own_mean'],1);ext=cv(zz,['ref','own_mean','dev'],1)
  for (ev,n,A,B),(ev2,n2,A2,B2) in zip(base,ext):
   assert ev==ev2 and n==n2;R.append([i,sex,ev,n,A,A2,B,B2])
pd.DataFrame(R,columns='split sex event n base_auc private_auc base_brier private_brier'.split()).to_csv(OUT/'roth_disjoint_reference.csv',index=False)
print('done',flush=True)
