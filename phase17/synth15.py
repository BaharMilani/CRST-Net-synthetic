import numpy as np,pandas as pd
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
from core import betti
from sacf import *
def contour(kind,cx,cy,rx,ry,theta,rng):
 if kind=='ellipse':ang=np.linspace(0,2*np.pi,180,endpoint=False);v=np.c_[np.cos(ang),np.sin(ang)]
 else:
  count={'rectangle':4,'triangle':3,'irregular':7}[kind];ang=np.arange(count)*2*np.pi/count+np.pi/4
  radius=rng.uniform(.75,1.12,count) if kind=='irregular' else np.ones(count)
  v=np.c_[np.cos(ang)*radius,np.sin(ang)*radius]
 v=v*np.array([rx,ry]);rot=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
 v=v@rot.T+[cx,cy];v=np.vstack([v,v[0]])
 lengths=np.linalg.norm(np.diff(v,axis=0),axis=1);s=np.r_[0,np.cumsum(lengths)]
 t=np.linspace(0,s[-1],int(np.ceil(s[-1]))+1)
 return np.c_[np.interp(t,s,v[:,0]),np.interp(t,s,v[:,1])][:-1]
def synth(truth,rng):
 kinds=['ellipse','rectangle','triangle','irregular']
 for tries in range(300):
  inks=[];meta=[]
  for j,cx in enumerate([205,560]):
   kind=str(rng.choice(kinds));cy=int(rng.integers(260,510));rx=int(rng.integers(65,125));ry=int(rng.integers(65,125));width=int(rng.choice([2,3,4,6,8,10,12]));gap=int(rng.integers(4,37))
   v=contour(kind,cx,cy,rx,ry,float(rng.uniform(0,2*np.pi)),rng)
   k=int(rng.integers(len(v)));v=np.roll(v,-k,axis=0)
   if j<truth:v=np.vstack([v,v[0]])
   else:v=v[gap:]
   im=Image.new('L',(768,768),0);ImageDraw.Draw(im).line([tuple(x) for x in v],fill=1,width=width,joint='curve')
   inks.append(np.asarray(im).astype(bool));meta.append((kind,width,gap,float(rng.uniform(.22,.88))))
  if betti(inks[0]|inks[1])[1]==truth:break
 else:raise RuntimeError('clean topology draw failed')
 a=np.ones((768,768),float);blur=float(rng.uniform(.1,1.5));noise=float(rng.uniform(0,.025))
 for ink,mm in zip(inks,meta):a-=mm[-1]*gaussian_filter(ink.astype(float),blur)
 a+=rng.uniform(-noise,noise,a.shape)
 # sparse isolated dark flecks, independent of intended geometry
 n=int(rng.integers(0,80));ys=rng.integers(0,768,n);xs=rng.integers(0,768,n);a[ys,xs]-=rng.uniform(.1,.5,n)
 return np.clip(a,0,1),meta,blur,noise,n
def main():
 rng=np.random.default_rng(261501);rows=[]
 for truth in range(3):
  for i in range(60):
   a,meta,b,no,ns=synth(truth,rng)
   for n in NS:
    for m,f in features_all(a,n).items():
     rows.append(dict(image=f'{truth}-{i}',truth=truth,split='development' if i<30 else 'test',geometry1=meta[0][0],geometry2=meta[1][0],width1=meta[0][1],width2=meta[1][1],gap1=meta[0][2],gap2=meta[1][2],contrast1=meta[0][3],contrast2=meta[1][3],blur=b,noise=no,specks=ns,n=n,method=m,pred=f[0],long8=f[1],long12=f[2],excess=f[3],exact=f[0]==truth,abs_error=abs(f[0]-truth),false_positive=truth==0 and f[0]>0))
  print('truth',truth,flush=True)
 d=pd.DataFrame(rows);assert len(d)==180*3*7;d.to_csv('synthetic15.csv',index=False);print('PASS',len(d),'rendering cases')
if __name__=='__main__':main()
