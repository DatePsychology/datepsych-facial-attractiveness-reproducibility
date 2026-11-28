# Restricted reader for the plain XDR R data frames bundled in this archive.
import gzip,struct,numpy as np,pandas as pd
class Reader:
 def __init__(self,path):
  self.b=gzip.open(path,'rb').read(); assert self.b[:7]==b'RDX3\nX\n'; self.i=7; self.refs=[]; assert self.int()==3; self.int(); self.int(); self.take(self.int())
 def take(self,n):
  b=self.b[self.i:self.i+n]; self.i+=n; assert len(b)==n; return b
 def int(self): return struct.unpack('>i',self.take(4))[0]
 def obj(self):
  f=self.int(); t=f&255; attr=f&512; tag=f&1024
  if t==255: return self.refs[(f>>8 or self.int())-1]
  if t in (0,254): return None
  if t==1:
   v=self.obj(); self.refs.append(v); return v
  if t==2:
   a=self.obj() if attr else None; k=self.obj() if tag else None; v=self.obj(); rest=self.obj(); return [(k,v)]+(rest or [])
  if t==9:
   n=self.int(); return None if n==-1 else self.take(n).decode('utf8',errors='strict')
  if t in (10,13,14):
   n=self.int(); v=np.frombuffer(self.take(n*(8 if t==14 else 4)),dtype='>f8' if t==14 else '>i4').astype(float); v[v==-2147483648]=np.nan
  elif t in (16,19,20): v=[self.obj() for _ in range(self.int())]
  else: raise ValueError((t,f,self.i,self.b[self.i-12:self.i+20]))
  a=dict(self.obj() or []) if attr else {}
  if 'levels' in a:
   v=[a['levels'][int(x)-1] if np.isfinite(x) else None for x in v]
  if t==19 and 'data.frame' in a.get('class',[]): v=pd.DataFrame(dict(zip(a['names'],v)))
  return v
 def read(self):
  result=dict(self.obj()); assert self.i==len(self.b),(self.i,len(self.b)); return result
if __name__=='__main__':
 import glob
 for p in glob.glob('GAP_harmonize/*.rda'):
  d=Reader(p).read(); print(p,[(k,v.shape,list(v.columns)) for k,v in d.items()])
