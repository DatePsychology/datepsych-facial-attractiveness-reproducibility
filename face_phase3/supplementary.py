import pathlib, numpy as np,pandas as pd,zipfile,io
from read_rda import Reader
from scipy.stats import rankdata
P=pathlib.Path(__file__).parent; rng=np.random.default_rng(90877)
def load(name):return next(iter(Reader(P/'GAP_harmonize'/name).read().values()))
def cor(x,y):return np.corrcoef(x,y)[0,1] if len(x)>2 and np.std(x)>0 and np.std(y)>0 else np.nan
def mean(x,axis=0):
 n=np.isfinite(x).sum(axis=axis);return np.divide(np.nansum(x,axis=axis),n,out=np.full(np.shape(n),np.nan),where=n>0)
# Validate overlapping stimulus IDs and recorded age discrepancy against published means (Table 2 Fiala).
f=load('_fiala-edited.rda');k=load('_kleisner.rda');a=f.query('Country=="Czechia"')[['Stimulus','FaceSex','SSHD','StimAge']].drop_duplicates().copy(); b=k[k.Stimulus.str.endswith('2016')][['Stimulus','FaceSex','SSHD','StimAge']].drop_duplicates().copy();a['id']=a.Stimulus.astype(str);b['id']=b.Stimulus.str.split('_').str[0];z=a.merge(b,on='id',suffixes=('_fiala','_kleisner')); assert len(z)==100 and z.FaceSex_fiala.eq(z.FaceSex_kleisner).all() and z.StimAge_fiala.eq(z.StimAge_kleisner).all();pd.DataFrame([dict(shared_ids=len(z),same_sex=z.FaceSex_fiala.eq(z.FaceSex_kleisner).sum(),same_age=z.StimAge_fiala.eq(z.StimAge_kleisner).sum(),sshd_corr=z.SSHD_fiala.corr(z.SSHD_kleisner))]).to_csv(P/'overlap_audit.csv',index=False)
a=f.query('Country=="Czechia"')[['RaterID','RaterAge','RaterSex']].drop_duplicates();a.groupby('RaterSex').RaterAge.agg(['size','mean','std','min','max']).assign(published_mean=[27.56,28.18]).to_csv(P/'fiala_age_audit.csv')
# fixed-support rater and face bootstrap for same-target sex differences; shared face selection requires >=10 ratings/group in full sample.
S=[];V=[]; maxes=[]; D=[]
for name,d,scale in [('Jaeger',load('_jaeger.rda'),10),('Kleisner Czechia',k.query('Country=="Czechia"'),100),('Fiala Turkey',f.query('Country=="Turkey"'),6)]:
 d=d.query('RaterAge>=18 and FaceSex=="M" and RaterSex in ["f","m"]');
 if name=='Fiala Turkey':
  # sensitivity subset with morphometrics available, as in original paper
  d2=d[d.SSHD.notna()]; D.append(('Fiala Turkey morphology only',d2,scale))
 D.append((name,d,scale))
for name,d,scale in D:
 a=d.query('RaterSex=="f"').pivot(index='RaterID',columns='StimID',values='Attractiveness');b=d.query('RaterSex=="m"').pivot(index='RaterID',columns='StimID',values='Attractiveness'); ids=a.columns.intersection(b.columns);a=a[ids].to_numpy();b=b[ids].to_numpy();sel=(np.isfinite(a).sum(0)>=10)&(np.isfinite(b).sum(0)>=10); a=a[:,sel];b=b[:,sel]; n=a.shape[1];na=len(a);nb=len(b); dif=mean(b)-mean(a); j=dif.argmax(); se=np.sqrt(np.nanvar(a[:,j],ddof=1)/np.isfinite(a[:,j]).sum()+np.nanvar(b[:,j],ddof=1)/np.isfinite(b[:,j]).sum());maxes.append([name,n,dif[j]/scale,np.isfinite(a[:,j]).sum(),np.isfinite(b[:,j]).sum(),se/scale]); vals=[]
 for it in range(500):
  aa=a[rng.integers(na,size=na)];bb=b[rng.integers(nb,size=nb)];ix=rng.integers(n,size=n); dd=mean(bb)-mean(aa); vals.append(np.nanmean(dd[ix])/scale)
 S.append([name,n,na,nb,dif.mean()/scale,*np.quantile(vals,[.025,.975]),cor(mean(a),mean(b))]);
 for it in range(200):
  ix=rng.permutation(na);iy=rng.permutation(nb); a1=a[ix[:na//2]];a2=a[ix[na//2:]];b1=b[iy[:nb//2]];b2=b[iy[nb//2:]];eligible=np.where(np.min([np.isfinite(x).sum(0) for x in [a1,a2,b1,b2]],axis=0)>=3)[0];
  if len(eligible)<10:continue
  a1,a2,b1,b2=[mean(x[:,eligible]) for x in [a1,a2,b1,b2]];dd=b1-a1;ee=b2-a2;j=dd.argmax();V.append([name,it,len(eligible),dd[j]/scale,ee[j]/scale,cor(dd,ee),cor(a1,a2),cor(b1,b2),cor(a1,b2),cor(b1,a2)])
pd.DataFrame(S,columns='group faces women men gap_fraction lo hi cross_sex_r'.split()).to_csv(P/'sex_bootstrap.csv',index=False);pd.DataFrame(V,columns='group split faces max_reference_gap_fraction heldout_gap_fraction gap_r within_f_r within_m_r cross1 cross2'.split()).to_csv(P/'sex_heldout.csv',index=False);pd.DataFrame(maxes,columns='group faces max_gap_fraction n_f n_m naive_se_fraction'.split()).to_csv(P/'max_gap_support.csv',index=False)
# common panel results only in complete matrices; compare to sparse per-face evaluator in main script.
sets={};
with zipfile.ZipFile(P.parent/'5047666.zip') as z:
 l=pd.read_csv(z.open('london_faces_ratings.csv')); info=pd.read_csv(z.open('london_faces_info.csv'),dtype={'face_id':str});sets['London']=l.loc[(l.rater_age>=18)&(l.rater_sex=='female')&(l.rater_sexpref=='men'),list('X'+info.loc[info.face_gender=='male','face_id'])].to_numpy(float)
with zipfile.ZipFile(P.parent/'xuz9r-osfstorage-archive(1).zip') as z:
 with zipfile.ZipFile(io.BytesIO(z.read('data_and_analysis.zip'))) as q:
  a=pd.read_csv(q.open('3dsk_men_att.csv'));sets['Lee']=a.loc[(a.sex=='female')&(a.sexpref=='men'),a.columns[3:]].to_numpy(float)
ko=load('_kocnar.rda').query('RaterSex=="f" and FaceSex=="M" and Attractiveness>=1');
for label,g in [('Kocnar pooled',ko),*[(f'Kocnar {c}',g) for c,g in ko.groupby('Country')]]:
 sets[label]=g.pivot(index='RaterID',columns='StimID',values='Attractiveness').dropna().to_numpy()
for label,g in [('Kleisner Czechia',k.query('Country=="Czechia" and RaterAge>=18')),('Fiala Cameroon',f.query('Country=="Cameroon" and RaterAge>=18'))]:
 g=g.query('FaceSex=="M" and RaterSex=="f"'); groups=g.groupby('RaterID').StimID.agg(lambda v:tuple(sorted(v)));
 for i,(block,n) in enumerate(groups.value_counts().head(2).items(),1):
  ids=groups[groups.map(lambda z:z==block)].index;sets[label+f' block{i}']=g[g.RaterID.isin(ids)].pivot(index='RaterID',columns='StimID',values='Attractiveness').to_numpy()
R=[]
for label,x in sets.items():
 assert np.isfinite(x).all(); scale=100 if label.startswith('Kleisner') else 6
 for it in range(200):
  ix=rng.permutation(len(x));ref=x[ix[:len(x)//2]].mean(0);test=x[ix[len(x)//2:]]
  for n in [1,5,10,20,40]:
   if n>len(test):continue
   y=test[rng.choice(len(test),n,replace=False)].mean(0);R.append([label,it,n,len(ref),cor(y,ref),np.abs(y-ref).mean()/scale])
pd.DataFrame(R,columns='group split panel faces r mae_fraction'.split()).to_csv(P/'common_panels.csv',index=False)
# country transport sensitivity: equal weighting of countries, standardized within-rater mean removed to avoid scale-level effects. Country held out.
T=[]
for country,g in ko.groupby('Country'):
 other=ko[ko.Country!=country]; ref=other.groupby(['Country','StimID']).Attractiveness.mean().unstack(); ref0=ref.mean(0); refz=ref.sub(ref.mean(1),axis=0).div(ref.std(1,ddof=1),axis=0).mean(0); x=g.pivot(index='RaterID',columns='StimID',values='Attractiveness');
 for label,v in [('equal_country_raw',ref0),('equal_country_z',refz)]:
  v=v.reindex(x.columns);ids=v.sort_values().index[:6]; arr=x.to_numpy();credit=np.zeros_like(arr);credit[:]=np.nan
  for i,row in enumerate(arr):
   ok=np.isfinite(row); y=row[ok];lo=rankdata(-y,method='min');hi=rankdata(-y,method='max');credit[i,ok]=np.clip((.1*len(y)-lo+1)/(hi-lo+1),0,1)
  j=x.columns.get_indexer(ids);T.append([country,label,len(x),cor(v,x.mean()),np.nanmean(credit[:,j]),np.nanmean(np.where(np.isfinite(arr[:,j]),arr[:,j]>=5,np.nan))])
pd.DataFrame(T,columns='country model raters consensus_r top high'.split()).to_csv(P/'transport_sensitivity.csv',index=False)
# output split uncertainty, not confidence intervals
for name,keys in [('tail',['group','fraction']),('panel',['group','panel']),('range',['group','restriction']),('prediction',['group']),('common_panels',['group','panel']),('sex_heldout',['group'])]:
 d=pd.read_csv(P/(name+'.csv')); val=[c for c in d.select_dtypes('number').columns if c not in keys+['split']];d.groupby(keys)[val].agg(['median',lambda v:v.quantile(.05),lambda v:v.quantile(.95)]).to_csv(P/(name+'_split_summary.csv'))
print('done')
