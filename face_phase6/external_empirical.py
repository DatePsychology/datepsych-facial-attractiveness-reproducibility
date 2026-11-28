"""Actual disjoint rater populations (same instructions, not actual CFD external norms)."""
import sys,pathlib,zipfile,io,tempfile,numpy as np,pandas as pd
ROOT=pathlib.Path(sys.argv[1]);REPO=pathlib.Path(sys.argv[2]);OUT=pathlib.Path(__file__).parent;sys.path.insert(0,str(REPO/'face_audit'));from read_rda import Reader
rng=np.random.default_rng(160602)
def icc(x):
 k,n=x.shape;g=x.mean();fm=x.mean(0);rm=x.mean(1);a=k*np.sum((fm-g)**2)/(n-1);b=n*np.sum((rm-g)**2)/(k-1);e=np.sum((x-rm[:,None]-fm+g)**2)/((k-1)*(n-1));return (a-e)/(a+(k-1)*e+k*(b-e)/n),(a-e)/(a+(k-1)*e)
def rec(label,proxy,y):
 b,c=icc(y);j=np.argsort(abs(proxy-np.median(proxy)))[:15];a,d=icc(y[:,j]);return [label,len(y),y.shape[1],np.corrcoef(proxy,y.mean(0))[0,1],b,a,1-a/b,c,d,1-d/c]
R=[]
with zipfile.ZipFile(ROOT/'5047666.zip') as z:
 l=pd.read_csv(z.open('london_faces_ratings.csv'));f=pd.read_csv(z.open('london_faces_info.csv'),dtype={'face_id':str});cols=list('X'+f.loc[f.face_gender=='male','face_id']);l=l[l.rater_age>=18];y=l[(l.rater_sex=='female')&(l.rater_sexpref=='men')][cols].to_numpy(float)
 for name,sub in [('London men preferring women',l[(l.rater_sex=='male')&(l.rater_sexpref=='women')]),('London men preferring men',l[(l.rater_sex=='male')&(l.rater_sexpref=='men')])]:R.append(rec(name,sub[cols].mean().to_numpy(),y))
with zipfile.ZipFile(ROOT/'xuz9r-osfstorage-archive(1).zip') as z:
 with zipfile.ZipFile(io.BytesIO(z.read('data_and_analysis.zip'))) as q:
  a=pd.read_csv(q.open('3dsk_men_att.csv'));cols=a.columns[3:];y=a[(a.sex=='female')&(a.sexpref=='men')][cols].to_numpy(float);proxy=a[(a.sex=='male')&(a.sexpref=='women')][cols].mean().to_numpy();R.append(rec('Lee men preferring women',proxy,y))
with zipfile.ZipFile(ROOT/'98vrd-osfstorage-archive(1).zip') as z:
 with zipfile.ZipFile(io.BytesIO(z.read('GAP_harmonize.zip'))) as q:
  nm=next(n for n in q.namelist() if n.endswith('_kocnar.rda'))
  with tempfile.NamedTemporaryFile() as f:f.write(q.read(nm));f.flush();d=next(iter(Reader(f.name).read().values()))
d=d[d.RaterSex.eq('f')&d.FaceSex.eq('M')&d.Attractiveness.ge(1)&(d.RaterAge.isna()|d.RaterAge.ge(18))];X={}
for c,g in d.groupby('Country'):
 x=g.pivot(index='RaterID',columns='StimID',values='Attractiveness').dropna();X[c]=x
for c,x in X.items():
 if len(x)<10:continue
 ref=[]
 for c2,y in X.items():
  if c==c2:continue
  p=y.mean().reindex(x.columns);ref.append((p-p.mean())/p.std())
 proxy=pd.concat(ref,axis=1).mean(axis=1).to_numpy();R.append(rec('Kočnar held-out '+c,proxy,x.to_numpy()))
pd.DataFrame(R,columns='comparison raters faces reference_evaluation_r full_A restricted_A drop_A full_C restricted_C drop_C'.split()).to_csv(OUT/'external_empirical.csv',index=False)
