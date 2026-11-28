import pathlib,sys,zipfile
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,brier_score_loss
root=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else pathlib.Path('/mnt/data');out=pathlib.Path(__file__).parent
with zipfile.ZipFile(root/'5 - Processed data.zip') as z:
 d=pd.read_csv(z.open('5 - Processed data/DatingResp.csv'),sep='\t');p=pd.read_csv(z.open('5 - Processed data/totalvisual2.csv'),sep=';')
p['slot']=p.Stimulus.str.split('.').str[0].astype(int);d['slot']=(d.partner-1)%10+1;g=p.groupby(['Group','FilePath','Stimulus']).attract_rating;p['consensus']=(g.transform('sum')-p.attract_rating)/(g.transform('size')-1);p['own_mean']=p.groupby('Subj').attract_rating.transform('mean');p['con']=p.consensus-p.groupby('Subj').consensus.transform('mean');p['private']=p.attract_rating-p.own_mean-p.con
m=p.merge(d,left_on=['Group','Subj','slot'],right_on=['Group','pp','slot'],validate='one_to_one');cols=['Group','pp','partner','attract_rating','con','own_mean','private','date_again'];f=m[m.sex=='F'][cols];a=m[m.sex=='M'][cols].rename(columns={'pp':'partner','partner':'pp'});b=f.merge(a,on=['Group','pp','partner'],suffixes=('_f','_m'),validate='one_to_one');b['mutual']=b.date_again_f*b.date_again_m;b['min_rating']=b[['attract_rating_f','attract_rating_m']].min(axis=1);b['product']=b.attract_rating_f*b.attract_rating_m
R=[]
for C in [.1,1,10,1000]:
 for label,fs in [('baseline',[]),('consensus',['con_f','con_m','own_mean_f','own_mean_m']),('add_private',['con_f','con_m','own_mean_f','own_mean_m','private_f','private_m']),('ratings',['attract_rating_f','attract_rating_m']),('min',['min_rating']),('product',['product'])]:
  yy=[];pr=[]
  for ev in sorted(b.Group.unique()):
   tr=b[b.Group!=ev];te=b[b.Group==ev];y=te.mutual;pred=LogisticRegression(C=C,max_iter=1000).fit(tr[fs],tr.mutual).predict_proba(te[fs])[:,1] if fs else np.repeat(tr.mutual.mean(),len(te));yy.extend(y);pr.extend(pred);R.append([C,label,ev,len(y),roc_auc_score(y,pred),brier_score_loss(y,pred)])
  R.append([C,label,'pooled',len(yy),roc_auc_score(yy,pr),brier_score_loss(yy,pr)])
r=pd.DataFrame(R,columns='C model event n auc brier'.split());r.to_csv(out/'bilateral_sensitivity.csv',index=False);print(r[r.event!='pooled'].groupby(['C','model'])[['auc','brier']].mean().round(4));print(r.query('event=="pooled"').round(4).to_string(index=False))
