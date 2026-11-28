import numpy as np,pandas as pd,zipfile,io,sys,tempfile, pathlib
from scipy.stats import pearsonr,spearmanr
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups
from sklearn.metrics import roc_auc_score,brier_score_loss,log_loss
from sklearn.linear_model import LogisticRegression
from read_rda import Reader
ROOT=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else pathlib.Path('/mnt/data'); OUT=pathlib.Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'face_phase4';OUT.mkdir(exist_ok=True)
rng=np.random.default_rng(471923)
# read demographic mapping from nested archive
with zipfile.ZipFile(ROOT/'98vrd-osfstorage-archive(1).zip') as outer:
 with zipfile.ZipFile(io.BytesIO(outer.read('GAP_harmonize.zip'))) as inner:
  name=next(n for n in inner.namelist() if n.endswith('_kramer24a_demographics.rda'))
  with tempfile.NamedTemporaryFile() as f:
   f.write(inner.read(name)); f.flush(); demo=Reader(f.name).read()['demos']
demo['age']=pd.to_numeric(demo.RaterAge,errors='coerce'); assert demo.RaterID.is_unique
sheets=pd.read_excel(ROOT/'raw data.xlsx',sheet_name=None)
# model: cross-block covariance of crossed mean effects, correcting for stable dyad contribution to means
# average per-block total corrected variance; remainder includes transient rater, face, interaction effects
# negative estimates retained (method of moments)
def decomp(a,b):
 n,m=a.shape
 def center(x):return x-x.mean(0)-x.mean(1)[:,None]+x.mean()
 c=center(a);d=center(b)
 priv=(c*d).sum()/((n-1)*(m-1))
 face=np.cov(a.mean(0),b.mean(0),ddof=1)[0,1]-priv/n
 rater=np.cov(a.mean(1),b.mean(1),ddof=1)[0,1]-priv/m
 def total(x):
  e=center(x); v=(e*e).sum()/((n-1)*(m-1)); return np.var(x.mean(0),ddof=1)+np.var(x.mean(1),ddof=1)+v*(1-1/n-1/m)
 tot=(total(a)+total(b))/2
 return np.array([face,rater,priv,tot-face-rater-priv])/tot

def top(x,q):
 # exact fractional allocation at boundary, independently interpreted tied ranks
 k=q*x.shape[1]; t=np.sort(x,axis=1)[:,::-1][:,int(np.ceil(k))-1]; above=x>t[:,None]; tied=x==t[:,None]; return above+tied*((k-above.sum(1))/tied.sum(1))[:,None]
var=[];tail=[]; audit=[]; repeat=[]
for scale,w in sheets.items():
 assert w.PID.is_unique and w.iloc[:,1:].notna().all().all()
 d=w.merge(demo,left_on='PID',right_on='RaterID',how='left');audit.append([scale,len(w),d.RaterSex.notna().sum(),((d.RaterSex=='f')&(d.age>=18)).sum()]);
 for sex in ['M','F']:
  faces=sorted(c[:-2] for c in w if c.startswith(sex) and c.endswith('_1'))
  for group,dd in [('all',d),('adult_women',d[(d.RaterSex=='f')&(d.age>=18)]),('adult_men',d[(d.RaterSex=='m')&(d.age>=18)])]:
   if len(dd)<12:continue
   a=dd[[f+'_1' for f in faces]].to_numpy(float); b=dd[[f+'_2' for f in faces]].to_numpy(float); n,m=a.shape
   z=decomp(a,b); var.append([scale,sex,group,n,m,*z,z[2]/(z[0]+z[2])]);
   if group not in ['all','adult_women'] or sex!='M':continue
   for q in [.1,.2]:
    for i in range(300):
     ix=rng.permutation(n); ref=ix[:n//2]; test=ix[n//2:]; low=np.argsort(((a[ref]+b[ref])/2).mean(0))[:int(q*m)]; x=top(a[test],.1)[:,low]; y=top(b[test],.1)[:,low];
     first=x.mean(); second=y.mean(); joint=(x*y).mean(); cross=((x.sum(0)*y.sum(0)-(x*y).sum(0))/(len(test)*(len(test)-1))).mean()
     tail.append([scale,group,q,i,len(test),len(low),first,second,joint,cross])
   # overall reproducibility of favorite rankings
   x=top(a,.1);y=top(b,.1); joint=(x*y).mean(); cross=((x.sum(0)*y.sum(0)-(x*y).sum(0))/(n*(n-1))).mean();repeat.append([scale,group,n,joint/.1,cross/.1])
cols=['scale','target','group','n','faces','shared_face','rater','private_dyad','transient','private_fraction_face_specific'];v=pd.DataFrame(var,columns=cols);v.to_csv(OUT/'variance.csv',index=False)
pd.DataFrame(audit,columns=['scale','n','demographics','adult_women']).to_csv(OUT/'kramer_audit.csv',index=False)
t=pd.DataFrame(tail,columns=['scale','group','bottom','split','test_n','faces','first','second','joint','different_rater_joint']);t.to_csv(OUT/'tail_draws.csv',index=False)
# Aggregate split-level counts across independent scale groups (weighted by evaluation count); not treating repeated splits as independent
for weighted in [False,True]:
 tmp=t.copy(); tmp['weight']=tmp.test_n*tmp.faces if weighted else 1
 for c in ['first','second','joint','different_rater_joint']:tmp[c]*=tmp.weight
 g=tmp.groupby(['group','bottom','split'])[['first','second','joint','different_rater_joint','weight']].sum();g.iloc[:,:4]=g.iloc[:,:4].div(g.weight,axis=0);g['repeat_cond']=g.joint/g['first'];g['other_cond']=g.different_rater_joint/g['first'];g.reset_index().to_csv(OUT/('tail_pooled_weighted.csv' if weighted else 'tail_pooled_equal.csv'),index=False)
pd.DataFrame(repeat,columns=['scale','group','n','same_rater_repeat','different_rater_repeat']).to_csv(OUT/'overall_rank_repeat.csv',index=False)
# Roth photo mapping, provisional: group sequence and opposite-sex numerical slot
with zipfile.ZipFile(ROOT/'5 - Processed data.zip') as z:
 d=pd.read_csv(z.open('5 - Processed data/DatingResp.csv'),sep='\t'); p=pd.read_csv(z.open('5 - Processed data/totalvisual2.csv'),sep=';')
assert not d.duplicated(['pp','partner']).any();assert not p.duplicated(['Subj','FilePath','Stimulus']).any()
p['partner']=(p.Group-1)*20+np.where(p.Gender=='female',10,0)+p.Stimulus.str[:2].astype(int)
# reference from other raters only, same photo slot; focal rater excluded
s=p.groupby(['Group','FilePath','Stimulus']).attract_rating.transform('sum');n=p.groupby(['Group','FilePath','Stimulus']).attract_rating.transform('size');p['consensus']=(s-p.attract_rating)/(n-1);p['reference_n']=n-1
p['own_mean']=p.groupby('Subj').attract_rating.transform('mean');p['ref_mean']=p.groupby('Subj').consensus.transform('mean');p['private']=(p.attract_rating-p.own_mean)-(p.consensus-p.ref_mean)
m=d.merge(p,left_on=['pp','partner','Group'],right_on=['Subj','partner','Group'],validate='one_to_one'); assert (m.sex==m.Gender.str[0].str.upper()).all()
# confirm reciprocal outcome and use group1 as higher-confidence mapping sensitivity (not independent verification)
rec=d[['pp','partner','date_again']].rename(columns={'pp':'partner','partner':'pp','date_again':'reciprocal'});m=m.merge(rec,on=['pp','partner'],validate='one_to_one');m['mutual']=m.date_again*m.reciprocal
m['female']=(m.sex=='F').astype(int);m['con']=m.consensus-m.ref_mean
# per-sex logistic slopes adjusted for event and general actor rating tendency; robust two-way clustering
res=[]; cv=[]; desc=[]; taildate=[]
for label,x in [('all',m),('women',m[m.sex=='F']),('men',m[m.sex=='M']),('group1',m[m.Group==1])]:
 desc.append([label,len(x),x.pp.nunique(),x.partner.nunique(),x.date_again.mean(),x.mutual.mean(),pearsonr(x.attract_rating,x.date_again).statistic,pearsonr(x.attract_other,x.date_again).statistic,spearmanr(x.attract_rating,x.attract_other).statistic])
 for outcome in ['date_again','mutual']:
  for cols in [['con','own_mean'],['con','own_mean','private']]:
   X=x[cols].copy();
   if x.sex.nunique()>1:X['female']=x.female
   X=pd.concat([X,pd.get_dummies(x.Group,prefix='group',drop_first=True,dtype=float)],axis=1);X=sm.add_constant(X).astype(float)
   try:
    fit=sm.GLM(x[outcome],X,family=sm.families.Binomial()).fit();cov=cov_cluster_2groups(fit,x.pp.to_numpy(),x.partner.to_numpy())[0];se=np.sqrt(np.maximum(np.diag(cov),0));
    for c in cols:
     j=X.columns.get_loc(c); b=fit.params[c]; ss=se[j];res.append([label,outcome,'+'.join(cols),c,b,ss,np.exp(b),np.exp(b-1.96*ss),np.exp(b+1.96*ss)])
   except Exception as e:print(label,outcome,e)
  if x.Group.nunique()>1:
   for cols in [['con','own_mean'],['con','own_mean','private'],['attract_rating']]:
    cc=cols+(['female'] if x.sex.nunique()>1 else []); yy=[];pred=[]
    for g in sorted(x.Group.unique()):
     tr=x[x.Group!=g];te=x[x.Group==g];model=LogisticRegression(C=1e3,max_iter=1000).fit(tr[cc],tr[outcome]);pr=model.predict_proba(te[cc])[:,1];yy.extend(te[outcome]);pred.extend(pr);cv.append([label,outcome,'+'.join(cols),g,len(te),roc_auc_score(te[outcome],pr) if te[outcome].nunique()>1 else np.nan,brier_score_loss(te[outcome],pr),log_loss(te[outcome],pr,labels=[0,1])])
    cv.append([label,outcome,'+'.join(cols),'pooled',len(yy),roc_auc_score(yy,pred),brier_score_loss(yy,pred),log_loss(yy,pred)])
 # descriptive strata based on leave-one-out consensus within participant; rank based on dated partners, 20% low
 x=x.copy();x['low']=x.groupby('pp').consensus.rank(method='min',pct=True)<=.25
 for lo in [False,True]:
  for positive in [False,True]:
   a=x[(x.low==lo)&((x.private>0)==positive)];taildate.append([label,lo,positive,len(a),a.date_again.mean(),a.mutual.mean()])
pd.DataFrame(desc,columns=['group','n','actors','targets','yes','mutual','r_pre_yes','r_post_yes','rho_pre_post']).to_csv(OUT/'roth_audit.csv',index=False)
pd.DataFrame(res,columns=['group','outcome','model','term','beta','se_2way','OR','lo','hi']).to_csv(OUT/'roth_models.csv',index=False)
pd.DataFrame(cv,columns=['group','outcome','model','event','n','AUC','Brier','logloss']).to_csv(OUT/'roth_cv.csv',index=False)
pd.DataFrame(taildate,columns=['group','low_consensus','positive_private','n','yes','mutual']).to_csv(OUT/'roth_tail.csv',index=False)
print('Kramer:',v.groupby(['target','group'])[['shared_face','rater','private_dyad','transient','private_fraction_face_specific']].mean().round(3));print('Roth:',pd.DataFrame(desc));print('done')
# Additional checks: replicate published within-person correlations using all 40 faces;
# leave-one-face-out stability of variance fractions, retaining same exclusion across scales.
from scipy.stats import rankdata
repl=[];loo=[];seven=[]
for scale,w in sheets.items():
 fs=sorted(c[:-2] for c in w if c.endswith('_1'));a=w[[f+'_1' for f in fs]].to_numpy(float);b=w[[f+'_2' for f in fs]].to_numpy(float)
 if scale!='Binary':
  cors=np.array([np.corrcoef(x,y)[0,1] for x,y in zip(a,b)]);r=np.tanh(np.mean(np.arctanh(np.clip(cors[np.isfinite(cors)],-.999999,.999999))))
  repl.append([scale,len(w),r,(a==b).mean()])
 else:repl.append([scale,len(w),np.nan,(a==b).mean()])
 dd=w.merge(demo,left_on='PID',right_on='RaterID');dd=dd[(dd.RaterSex=='f')&(dd.age>=18)];fs=[f for f in fs if f.startswith('M')]
 if len(dd)<12:continue
 a=dd[[f+'_1' for f in fs]].to_numpy(float);b=dd[[f+'_2' for f in fs]].to_numpy(float)
 for j in range(len(fs)):
  z=decomp(np.delete(a,j,axis=1),np.delete(b,j,axis=1));loo.append([scale,j,*z,z[2]/(z[0]+z[2])])
 if scale=='1-7':
  for i in range(300):
   ix=rng.permutation(len(dd));ref=ix[:len(dd)//2];test=ix[len(dd)//2:];low=np.argsort(((a[ref]+b[ref])/2).mean(0));
   for name,jj in [('all',np.arange(20)),('bottom10',low[:2]),('bottom20',low[:4])]:
    for k in [5,6]:
     x=a[test][:,jj]>=k;y=b[test][:,jj]>=k;seven.append([i,name,k,x.size,x.sum(),y.sum(),(x&y).sum()])
pd.DataFrame(repl,columns=['scale','n','fisher_mean_repeat_r','exact_match']).to_csv(OUT/'kramer_replication.csv',index=False)
pd.DataFrame(loo,columns=['scale','omitted_face_index','shared_face','rater','private_dyad','transient','private_fraction_face_specific']).to_csv(OUT/'kramer_leave_face_out.csv',index=False)
pd.DataFrame(seven,columns=['split','tail','threshold','n','first','second','joint']).to_csv(OUT/'kramer_seven_point.csv',index=False)
# actor and partner fixed effects linear probability: controls stable actor/target differences directly
fe=[]
for label,x in [('all',m),('women',m[m.sex=='F']),('men',m[m.sex=='M']),('group1',m[m.Group==1])]:
 for outcome in ['date_again','mutual']:
  # residualize against both sets of fixed effects (rank-deficient design handled by pseudoinverse)
  D=np.column_stack([pd.get_dummies(x.pp,dtype=float),pd.get_dummies(x.partner,dtype=float)]); y=x[outcome].to_numpy();a=x.attract_rating.to_numpy();
  # fit full model, correct two-way clustered covariance; FE group structure collinear, pseudoinverse used
  X=np.column_stack([a,D]);fit=sm.OLS(y,X).fit();c=cov_cluster_2groups(fit,x.pp.to_numpy(),x.partner.to_numpy(),use_correction=False)[0];se=np.sqrt(max(0,c[0,0]));b=fit.params[0];fe.append([label,outcome,len(x),b,se,b-1.96*se,b+1.96*se])
pd.DataFrame(fe,columns=['group','outcome','n','beta','se_2way_uncorrected','lo','hi']).to_csv(OUT/'roth_fixed_effects.csv',index=False)
# simple raw consensus model as sensitivity, controlling rating tendency and event; compare actual panel mean with individual deviation
raw=[]
for label,x in [('women',m[m.sex=='F']),('men',m[m.sex=='M'])]:
 X=x[['consensus','own_mean','private']].copy();X=pd.concat([X,pd.get_dummies(x.Group,prefix='group',drop_first=True,dtype=float)],axis=1);X=sm.add_constant(X).astype(float);fit=sm.GLM(x.date_again,X,family=sm.families.Binomial()).fit();cov=cov_cluster_2groups(fit,x.pp.to_numpy(),x.partner.to_numpy())[0];
 for c in ['consensus','private']:
  j=X.columns.get_loc(c);b=fit.params[c];se=np.sqrt(max(0,cov[j,j]));raw.append([label,c,np.exp(b),np.exp(b-1.96*se),np.exp(b+1.96*se)])
pd.DataFrame(raw,columns=['group','term','OR','lo','hi']).to_csv(OUT/'roth_raw_consensus.csv',index=False)
