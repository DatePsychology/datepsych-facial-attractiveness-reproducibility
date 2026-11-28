"""Verify original Roth linkage and run exploratory bilateral prediction.
Usage: python verify_roth.py /path/to/doi-10.34894-awszsb.zip /output/dir
Outputs aggregate summaries only; no participant IDs exported.
"""
import sys, pathlib, zipfile, io, hashlib
import pandas as pd, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from scipy.stats import pearsonr
archive=pathlib.Path(sys.argv[1]); out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(archive) as z:
    raw=z.read('5 - Processed data.zip')
    code=zipfile.ZipFile(io.BytesIO(z.read('4 - Analysis scripts.zip'))).read('4 - Analysis scripts/4.3 - Correlations.R').decode()
    assert 'partner_recoded' in code and 'left_join' in code
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    d=pd.read_csv(z.open('5 - Processed data/DatingResp.csv'),sep='\t'); p=pd.read_csv(z.open('5 - Processed data/totalvisual2.csv'),sep=';')
# Authors' recode: partner IDs 1..80, 10 maps to 10 rather than zero.
d['slot']=(d.partner-1)%10+1;p['slot']=p.Stimulus.str.split('.').str[0].astype(int)
p['phase4_partner']=(p.Group-1)*20+np.where(p.Gender=='female',10,0)+p.slot
assert d.partner.between(1,80).all()
# Leave-one-out consensus and centered private preference from Phase 4
key=['Group','FilePath','Stimulus'];g=p.groupby(key).attract_rating
p['ref_n']=g.transform('size')-1;p['consensus']=(g.transform('sum')-p.attract_rating)/p.ref_n
p['own_mean']=p.groupby('Subj').attract_rating.transform('mean');p['ref_mean']=p.groupby('Subj').consensus.transform('mean');p['con']=p.consensus-p.ref_mean;p['private']=p.attract_rating-p.own_mean-p.con
m=p.merge(d,left_on=['Group','Subj','slot'],right_on=['Group','pp','slot'],validate='one_to_one');old=p.merge(d,left_on=['Group','Subj','phase4_partner'],right_on=['Group','pp','partner'],validate='one_to_one');assert len(m)==len(old)==482 and (m.partner==m.phase4_partner).all();assert set(zip(m.pp,m.partner))==set(zip(old.pp,old.partner));assert (m.Gender.str[0].str.upper()==m.sex).all()
rec=d[['Group','pp','partner','date_again']].rename(columns={'pp':'partner','partner':'pp','date_again':'reciprocal'});m=m.merge(rec,on=['Group','pp','partner'],validate='one_to_one');assert (m.partner_date_again==m.reciprocal).all();m['mutual']=m.date_again*m.reciprocal
m.groupby(['Group','sex']).agg(n=('pp','size'),raters=('pp','nunique'),targets=('partner','nunique'),yes=('date_again','sum'),mutual=('mutual','sum')).reset_index().to_csv(out/'linkage_summary.csv',index=False)
# Unique dyads, both sides must have pre-date ratings; new exploratory analysis.
cols=['Group','pp','partner','attract_rating','con','own_mean','private','mutual','date_again']
f=m.loc[m.sex=='F',cols]; male=m.loc[m.sex=='M',cols].rename(columns={'pp':'partner','partner':'pp'}); pair=f.merge(male,on=['Group','pp','partner'],suffixes=('_f','_m'),validate='one_to_one');assert (pair.mutual_f==pair.mutual_m).all()
pair.groupby('Group').agg(n=('pp','size'),women=('pp','nunique'),men=('partner','nunique'),mutual=('mutual_f','sum')).reset_index().to_csv(out/'bilateral_sample.csv',index=False)
models={'intercept':[], 'consensus_and_tendency':['con_f','con_m','own_mean_f','own_mean_m'], 'add_private':['con_f','con_m','own_mean_f','own_mean_m','private_f','private_m'], 'both_personal_ratings':['attract_rating_f','attract_rating_m']}
rows=[]
for label,cc in models.items():
    yy=[];pred=[]
    for ev in sorted(pair.Group.unique()):
        tr=pair[pair.Group!=ev];te=pair[pair.Group==ev];y=te.mutual_f
        pr=LogisticRegression(C=1e3,max_iter=2000).fit(tr[cc],tr.mutual_f).predict_proba(te[cc])[:,1] if cc else np.repeat(tr.mutual_f.mean(),len(te))
        yy.extend(y);pred.extend(pr);rows.append([label,ev,len(y),int(y.sum()),roc_auc_score(y,pr) if y.nunique()==2 else np.nan,brier_score_loss(y,pr),log_loss(y,pr,labels=[0,1])])
    rows.append([label,'pooled',len(yy),sum(yy),roc_auc_score(yy,pred),brier_score_loss(yy,pred),log_loss(yy,pred,labels=[0,1])])
pd.DataFrame(rows,columns=['model','event','n','mutual','AUC','Brier','logloss']).to_csv(out/'bilateral_cv.csv',index=False)
print('Matched',len(m),'identical',int((m.partner==m.phase4_partner).sum()),'complete dyads',len(pair),'mutual',pair.mutual_f.sum());print(pd.DataFrame(rows,columns=['model','event','n','mutual','AUC','Brier','logloss']).round(4).to_string(index=False))
