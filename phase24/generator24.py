import numpy as np,pandas as pd
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
from learned17 import basis_q,mix,safe,coarse_mask
from core import diagram,betti
rng=np.random.default_rng(262401);N=192;W=np.array([1,2,1,0,0])
exact=np.zeros((N,N),bool);exact[3:31,4:76]=True
partial=exact.copy();partial[:,36:]=False
oversized=exact.copy();oversized[3:122,4:95]=True
masks={'exact':exact,'partial':partial,'oversized':oversized}
def raster(v,w):
 im=Image.new('L',(N,N),0);ImageDraw.Draw(im).line([tuple(z) for z in v],fill=1,width=w,joint='curve');return np.asarray(im)>0
def gen(y):
 for retry in range(500):
  inks=[];strength=[]
  for j,cx in enumerate((51,141)):
   t=np.linspace(0,2*np.pi,480,endpoint=False);a=rng.uniform(.04,.19);kind=str(rng.choice(['rounded','harmonic']))
   if kind=='rounded':
    k=float(rng.uniform(1.15,3.8));r=(np.abs(np.cos(t))**k+np.abs(np.sin(t))**k)**(-1/k)
   else:r=1+a*np.cos(int(rng.integers(3,6))*t+rng.uniform(0,6))
   theta=rng.uniform(-.6,.6)
   z=np.c_[rng.uniform(18,31)*r*np.cos(t),rng.uniform(24,37)*r*np.sin(t)]@np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])+[cx,rng.uniform(91,139)]
   z=np.roll(z,int(rng.integers(480)),axis=0);w=int(rng.integers(1,6));gap=int(rng.integers(24,105));z=np.vstack([z,z[0]]) if j<y else z[gap:]
   inks.append(raster(z,w));strength.append(float(rng.uniform(.32,.85)))
  ink=inks[0]|inks[1]
  if betti(ink)[1]==y and not np.any(ink&exact):
   a=np.ones((N,N))
   for k in range(2):a-=strength[k]*gaussian_filter(inks[k].astype(float),float(rng.uniform(.05,.9)))
   a+=rng.uniform(-.012,.012,a.shape);return np.rint(np.clip(a,0,1)*31).astype(np.int32),ink
 raise RuntimeError('generation failed')
marks=Image.new('L',(N,N),0);md=ImageDraw.Draw(marks)
md.ellipse((10,8,26,24),outline=1,width=3);md.rectangle((47,9,64,25),outline=1,width=3)
mark=np.asarray(marks)>0;assert not np.any(mark&~exact)
def get(q):f=basis_q(q,96);return {'span75':f[2],'learned':mix(f,W)}
def life(q,S=None):
 if S is None:S=np.ones(q.shape,bool)
 d=diagram(np.pad(np.where(S,np.minimum(q,26),26),1,constant_values=26),1);return d[:,1]-d[:,0]
def emit(rows,y,i,pert,method,mode,reg,l,S,overlap):
 for t in (2,4,8):
  rows.append(dict(image=f'{y}-{i}',truth=y,perturbation=pert,pooling=method,mode=mode,mask=reg,threshold=t,count=int((l>t).sum()),lower=int((l>t+4).sum()),upper=int((l>t-4).sum()) if t>=4 else None,support=S,mask_overlap=overlap))
