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
rows=[];checks=[]
import os
export=os.environ.get("CRST_EXPORT_INPUTS")
inputs=[]
for y in range(3):
 for i in range(30):
  q,ink=gen(y);q0=q.copy();q0[mark]=4
  noise=rng.integers(-2,3,q.shape,dtype=np.int32)
  cases={'reference':q0,'integer_noise':np.clip(q0+noise,0,31),'contrast':np.rint(31-(31-q0)*.55).astype(np.int32),'blur':np.rint(gaussian_filter(q0.astype(float),1.4)).astype(np.int32)}
  if export: inputs.append((f"{y}-{i}",y,q.copy(),ink.copy(),*[v.copy() for v in cases.values()]))
  for pert,v in cases.items():
   pooled=get(v)
   for method,c in pooled.items():emit(rows,y,i,pert,method,'raw','none',life(c),c.size,False)
   for reg,M in masks.items():
    cm=coarse_mask(M,96);overlap=bool(np.any(M&ink));fw=get(np.where(M,31,v).astype(np.int32))
    for method,c in pooled.items():
     S=safe(c,cm,2)
     emit(rows,y,i,pert,method,'safe',reg,life(c,S),int(S.sum()),overlap)
     emit(rows,y,i,pert,method,'coarse_whiten',reg,life(np.where(cm,31,c)),c.size,overlap)
     emit(rows,y,i,pert,method,'fine_whiten',reg,life(fw[method]),c.size,overlap)
     if pert=='reference':
      # Same base q0, mask-only arbitrary change and bounded exterior perturbation, fixed support.
      alt=v.copy();alt[M]=rng.integers(0,32,M.sum())
      both=np.clip(v+noise,0,31).astype(np.int32);both[M]=rng.integers(0,32,M.sum())
      ca=get(alt)[method];cb=get(both)[method];Sa=safe(ca,cm,2)
      assert np.array_equal(S,Sa) and np.array_equal(c[S],ca[S]) and np.max(np.abs(c[S]-cb[S]),initial=0)<=2
      l=life(c,S);p=life(cb,S)
      # threshold>2 lower bound t+4; upper N(l>0) because no positive lower threshold.
      # For t<4, unmatched perturbed features of lifetime <=4 can exceed t, so upper bound NOT valid there.
      for t in (4,8):
       lo=int((l>t+4).sum());hi=int((l>t-4).sum());n=int((p>t).sum());assert lo<=n<=hi
       recomputed=int((life(cb,safe(cb,cm,2))>t).sum())
       checks.append(dict(image=f'{y}-{i}',truth=y,mask=reg,pooling=method,threshold=t,lo=lo,hi=hi,pert_count=n,recomputed_count=recomputed,fixed_valid=True,recomputed_in_interval=lo<=recomputed<=hi,mask_only_invariant=True))
 print('generated',y,flush=True)
d=pd.DataFrame(rows);d.to_csv('sensitivity24.csv',index=False);pd.DataFrame(checks).to_csv('certificate24.csv',index=False);print('PASS',len(d),'descriptor rows',len(checks),'fixed-support interval checks')

if export:
 np.savez_compressed(export, image=np.array([r[0] for r in inputs]), truth=np.array([r[1] for r in inputs],dtype=np.uint8), **{k:np.stack([r[j+2] for r in inputs]).astype(np.uint8) for j,k in enumerate(("clean","semantic_ink","reference","integer_noise","contrast","blur"))}, exact=exact, partial=partial, oversized=oversized, nuisance=mark)
