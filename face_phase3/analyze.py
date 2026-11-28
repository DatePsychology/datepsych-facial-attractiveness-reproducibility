import numpy as np,pandas as pd, pathlib, sys
from scipy.stats import rankdata
import statsmodels.api as sm
from read_rda import Reader
P=pathlib.Path(__file__).parent; rng=np.random.default_rng(391802)
files={'Kocnar':'_kocnar','Jaeger':'_jaeger','Fiala':'_fiala-edited','Kleisner':'_kleisner','Wassiliwizky':'_wassiliwizky'}
raw={k:next(iter(Reader(P/'GAP_harmonize'/(f+'.rda')).read().values())) for k,f in files.items()}
clean={}; audit=[]
for k,d in raw.items():
 n=len(d); under=(d.RaterAge<18); invalid=(d.Attractiveness<1) if k=='Kocnar' else pd.Series(False,index=d.index); other=~d.RaterSex.isin(['f','m']); dup=d.duplicated(['RaterID','StimID']).sum(); a=d.loc[~(under|invalid|other)].copy(); assert a.groupby('StimID').FaceSex.nunique().max()==1 and a.groupby('RaterID').RaterSex.nunique().max()==1
 if k=='Wassiliwizky':
  assert a.groupby(['RaterID','StimID']).size().eq(2).all(); a['Attractiveness']=a.groupby(['RaterID','StimID']).Attractiveness.transform('mean'); a=a.drop_duplicates(['RaterID','StimID'])
 assert not a.duplicated(['RaterID','StimID']).any()
 audit.append([k,n,d.RaterID.nunique(),d.StimID.nunique(),under.sum(),invalid.sum(),other.sum(),dup,len(a),a.RaterID.nunique(),a.StimID.nunique(),a.RaterAge.isna().sum(),a.SexOrient.isna().sum()]); clean[k]=a
pd.DataFrame(audit,columns='study raw_rows raw_raters raw_faces under18_rows invalid_rows other_rows duplicate_pairs clean_rows clean_raters clean_faces unknown_age_rows unknown_orientation_rows'.split()).to_csv(P/'audit.csv',index=False)
# split-group matrices, rank with tie-fraction at top decile of observed male faces
sets={ 'Kocnar pooled':clean['Kocnar'], 'Jaeger':clean['Jaeger'], 'Kleisner Czechia':clean['Kleisner'].query('Country=="Czechia"'), 'Kleisner pooled':clean['Kleisner'], 'Wassiliwizky contextual':clean['Wassiliwizky']}
for c,g in clean['Fiala'].groupby('Country'):
 if c!='Czechia': sets['Fiala '+c]=g
# Separate actual complete rating blocks; match male-face ID sets and use only full-block raters.
for label,g in [('Kleisner Czechia',sets['Kleisner Czechia']),('Fiala Cameroon',sets['Fiala Cameroon'])]:
 a=g.query('FaceSex=="M" and RaterSex=="f"'); groups=a.groupby('RaterID').StimID.agg(lambda v:tuple(sorted(v))); blocks=groups.value_counts().head(2);
 for i,(block,count) in enumerate(blocks.items(),1):
  fids=set(block); raters=groups[groups.map(lambda z:z==block)].index; subset=g[g.StimID.isin(fids)&(g.RaterID.isin(raters)|g.RaterSex.eq('m'))].copy(); sets[f'{label} block{i}']=subset
for c,g in clean['Kocnar'].groupby('Country'): sets['Kocnar '+c]=g
# Reanalyse Phase 2 datasets under common fractional-tie definition.
import zipfile,io
with zipfile.ZipFile(P.parent/'5047666.zip') as z:
 l=pd.read_csv(z.open('london_faces_ratings.csv')); f=pd.read_csv(z.open('london_faces_info.csv'),dtype={'face_id':str})
cols=list('X'+f.loc[f.face_gender=='male','face_id']); l=l[(l.rater_age>=18)&(l.rater_sex=='female')&(l.rater_sexpref=='men')].copy(); l['RaterID']=np.arange(len(l)).astype(str); tmp=l.melt(id_vars=['RaterID'],value_vars=cols,var_name='StimID',value_name='Attractiveness'); tmp=tmp.assign(FaceSex='M',RaterSex='f',SSHD=np.nan,AVRG=np.nan,StimAge=np.nan); sets['London harmonized']=tmp
with zipfile.ZipFile(P.parent/'xuz9r-osfstorage-archive(1).zip') as z:
 with zipfile.ZipFile(io.BytesIO(z.read('data_and_analysis.zip'))) as q:
  a=pd.read_csv(q.open('3dsk_men_att.csv')); cols=list(a.columns[3:]); a=a[(a.sex=='female')&(a.sexpref=='men')].copy(); a['RaterID']=np.arange(len(a)).astype(str); tmp=a.melt(id_vars=['RaterID'],value_vars=cols,var_name='StimID',value_name='Attractiveness').assign(FaceSex='M',RaterSex='f',SSHD=np.nan,AVRG=np.nan,StimAge=np.nan); sets['Lee harmonized']=tmp
high={'London':5,'Lee':5,'Kocnar':5,'Jaeger':7,'Fiala':5,'Kleisner':67,'Wassiliwizky':67}; ranges={'London':6,'Lee':6,'Kocnar':6,'Jaeger':10,'Fiala':6,'Kleisner':100,'Wassiliwizky':100}
def icc(x):
 k,n=x.shape; g=x.mean(); fm=x.mean(0); rm=x.mean(1); a=k*np.sum((fm-g)**2)/(n-1); b=n*np.sum((rm-g)**2)/(k-1); e=np.sum((x-rm[:,None]-fm+g)**2)/((k-1)*(n-1)); return (a-e)/(a+(k-1)*e+k*(b-e)/n),(a-e)/(a+(k-1)*e)
def ranks(x):
 out=np.full(x.shape,np.nan); mid=out.copy()
 for i,row in enumerate(x):
  valid=np.isfinite(row); y=row[valid]; n=len(y); lo=rankdata(-y,method='min'); hi=rankdata(-y,method='max'); out[i,valid]=np.clip((.1*n-lo+1)/(hi-lo+1),0,1); mid[i,valid]=(rankdata(y,method='average')>=.9*n+.5)
 return out,mid
def nanmean(x,axis=None):
 n=np.sum(np.isfinite(x),axis=axis); v=np.divide(np.nansum(x,axis=axis),n,out=np.full(np.shape(n),np.nan),where=n>0); return float(v) if axis is None else v
def cor(a,b): return np.corrcoef(a,b)[0,1] if len(a)>2 and np.std(a)>0 and np.std(b)>0 else np.nan
for label,g in list(sets.items()):
 if label.startswith('Kocnar'):
  a=g.query('FaceSex=="M" and RaterSex=="f"'); count=a.groupby('RaterID').StimID.nunique(); keep=count[count==60].index
  if len(keep)<len(count): sets[label+' complete']=a[a.RaterID.isin(keep)]
T=[]; PP=[]; II=[]; RR=[]; S=[]; M=[]; X=[]; G=[]; F=[]
for name,d in sets.items():
 key=name.split()[0]; scale=ranges[key]; h=high[key]
 fem=d.query('FaceSex=="M" and RaterSex=="f"'); male=d.query('FaceSex=="M" and RaterSex=="m"');
 for s in ['f','m']:
  for target in ['M','F']:
   a=d.query('RaterSex==@s and FaceSex==@target');
   if a.empty: continue
   x=a.pivot(index='RaterID',columns='StimID',values='Attractiveness').to_numpy(); complete=np.isfinite(x).all()
   ii=icc(x) if complete else (np.nan,np.nan); rev=icc(x.T) if complete else (np.nan,np.nan); II.append([name,s,target,*x.shape,np.isfinite(x).mean(),*ii,*rev])
 if len(fem)==0:continue
 m=fem.pivot(index='RaterID',columns='StimID',values='Attractiveness'); x=m.to_numpy(); n,k=x.shape; r,mid=ranks(x); print(name,n,k,flush=True)
 for it in range(150):
  idx=rng.permutation(n); a=idx[:n//2]; b=idx[n//2:]; ref=x[a]; tst=x[b]; ca=np.isfinite(ref).sum(0); cb=np.isfinite(tst).sum(0); eligible=np.where((ca>=5)&(cb>=5))[0];
  if len(eligible)<10:continue
  mu=nanmean(ref,0); j=eligible[np.argsort(mu[eligible],kind='stable')];
  for q in [.1,.2,.3,1.]:
   ids=j[:int(np.ceil(q*len(j)))]; v=tst[:,ids]; pos=np.where(np.isfinite(v),v>=h,np.nan); rat=r[np.ix_(b,ids)]; mi=mid[np.ix_(b,ids)]; T.append([name,it,q,len(j),len(ids),np.isfinite(v).sum(),nanmean(nanmean(pos,0)),nanmean(pos),nanmean(nanmean(rat,0)),nanmean(rat),nanmean(nanmean(mi,0)),nanmean(nanmean(v,0)),nanmean(np.nanstd(v,axis=0))]);
  # panel sampling per face, sparse compatible. condition on eligible faces at each panel size
  for p in [1,5,10,20]:
   js=j[cb[j]>=p];
   if len(js)<10:continue
   est=np.array([rng.choice(tst[np.isfinite(tst[:,jj]),jj],p,replace=False).mean() for jj in js]); PP.append([name,it,p,len(js),cor(est,mu[js]),np.mean(np.abs(est-mu[js]))/scale, np.sqrt(np.mean((est-mu[js])**2))/scale])
  v=tst[:,j]; mse1=nanmean((v-mu[j])**2); mse0=nanmean((v-nanmean(ref[:,j]))**2); X.append([name,it,len(j),mse0,mse1,1-mse1/mse0]);
  if np.isfinite(x).all() and len(j)>=15:
   central=j[np.argsort(abs(mu[j]-np.median(mu[j])))[:15]]; rand=rng.choice(j,15,replace=False)
   for typ,js in [('all',j),('central15',central),('random15',rand)]: RR.append([name,it,typ,*icc(tst[:,js])])
 # face-level sex gap on common faces, min 10 per sex
 a=fem.groupby('StimID').Attractiveness.agg(['mean','size']); b=male.groupby('StimID').Attractiveness.agg(['mean','size']); z=a.join(b,lsuffix='_f',rsuffix='_m',how='inner'); z=z[(z.size_f>=10)&(z.size_m>=10)];
 if len(z)>=5:
  gap=z.mean_m-z.mean_f; sd=d.query('FaceSex=="M"').Attractiveness.std(); S.append([name,len(z),gap.mean(),gap.mean()/sd,gap.min(),gap.max(),gap.max()/scale,cor(z.mean_f,z.mean_m)])
  for stim,g in gap.items(): G.append([name,stim,g])
 # morphology on face means, no rater inference; eligible >=10 ratings; use AVRG as documented but check direction
 for sx,df in [('f',fem),('m',male)]:
  if df.empty:continue
  agg=df.groupby('StimID').agg(y=('Attractiveness','mean'),n=('Attractiveness','size'),SSHD=('SSHD','first'),AVRG=('AVRG','first'),age=('StimAge','first')).dropna(); agg=agg[agg.n>=10];
  if len(agg)<20:continue
  p=agg[['SSHD','AVRG','age']]; p=(p-p.mean())/p.std(ddof=1); p['SSHD2']=p.SSHD**2; y=agg.y/scale
  for mod,cols in [('linear',['SSHD','AVRG','age']),('quadratic',['SSHD','SSHD2','AVRG','age'])]:
   fit=sm.OLS(y,sm.add_constant(p[cols])).fit(cov_type='HC3',use_t=True); ci=fit.conf_int(); loo=np.sqrt(np.mean((fit.resid/(1-fit.get_influence().hat_matrix_diag))**2));
   for term in cols:M.append([name,sx,len(agg),mod,term,fit.params[term]*100,*list(ci.loc[term]*100),fit.pvalues[term],loo*100])
# cross country rank transport: leave one country out, evaluation ranks calculated within held-out country, no overlapping raters
for country,d in clean['Kocnar'].query('RaterSex=="f" and FaceSex=="M"').groupby('Country'):
 other=clean['Kocnar'].query('RaterSex=="f" and FaceSex=="M" and Country!=@country'); ref=other.groupby('StimID').Attractiveness.mean(); test=d.pivot(index='RaterID',columns='StimID',values='Attractiveness'); j=ref.reindex(test.columns).sort_values().index[:6]; rr,_=ranks(test.to_numpy()); ix=test.columns.get_indexer(j); v=test[j].to_numpy(); F.append([country,len(test),cor(ref.reindex(test.columns),test.mean()),nanmean(np.where(np.isfinite(v),v>=5,np.nan)),nanmean(rr[:,ix])])
for data,cols,fn in [(T,'group split fraction eligible faces ratings high_face high_rating top_face top_rating top_mid mean sd','tail'),(PP,'group split panel faces r mae_fraction rmse_fraction','panel'),(II,'group rater target raters faces coverage A1 C1 reversed_A1 reversed_C1','icc'),(RR,'group split restriction A1 C1','range'),(S,'group faces gap gap_sd min max max_fraction consensus_r','sex'),(M,'group rater faces model term beta lo hi p loo','morph'),(X,'group split faces mse_constant mse_consensus improvement','prediction'),(G,'group stim gap','facegaps'),(F,'country raters consensus_r high top','transport')]:
 df=pd.DataFrame(data,columns=cols.split()); df.to_csv(P/(fn+'.csv'),index=False)
 if 'split' in df:
  keys=[c for c in ['group','fraction','panel','restriction'] if c in df]; df.groupby(keys).median(numeric_only=True).drop(columns='split').to_csv(P/(fn+'_median.csv'))
