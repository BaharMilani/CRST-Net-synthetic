import numpy as np,pandas as pd
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
from learned17 import *
from core import diagram,betti
rng=np.random.default_rng(261801)
W=np.array([1,2,1,0,0])
N=384
def generate(y):
 for retry in range(400):
  im=Image.new('L',(N,N),0);draw=ImageDraw.Draw(im);comps=[]
  for j,cx in enumerate([105,279]):
   t=np.linspace(0,2*np.pi,720,endpoint=False)
   a,b=rng.uniform(.04,.16,2);freq=int(rng.integers(2,6));r=1+a*np.cos(freq*t)+b*np.sin(3*t)
   x=cx+r*rng.uniform(37,64)*np.cos(t);yy=rng.uniform(164,218)+r*rng.uniform(40,69)*np.sin(t)
   v=np.c_[x,yy];v=np.roll(v,int(rng.integers(720)),axis=0)
   width=int(rng.integers(2,7));gap=int(rng.integers(18,72))
   v=np.vstack([v,v[0]]) if j<y else v[gap:]
   draw.line([tuple(z) for z in v],fill=255,width=width,joint='curve');comps.append(v)
  ink=np.asarray(im)>0
  if betti(ink)[1]==y:
   contrast=float(rng.uniform(.35,.88));base=1-contrast*gaussian_filter(ink.astype(float),float(rng.uniform(.1,.9)))
   base+=rng.uniform(-.012,.012,base.shape)
   return np.clip(base,0,1),ink
 raise RuntimeError('generation failure')
def views(a,ink):
 empty=np.zeros_like(ink)
 yield 'reference',a,empty
 yield 'rot90',np.rot90(a).copy(),empty
 yield 'low_contrast',1-(1-a)*.52,empty
 yield 'blur',gaussian_filter(a,1.5),empty
 m=np.zeros_like(ink);m[8:44,8:96]=True
 marks=Image.new('L',(N,N),0);d=ImageDraw.Draw(marks)
 # artificial nonlinguistic glyph-like loops/line clutter, not actual handwriting
 d.ellipse((13,13,30,35),outline=255,width=3);d.rectangle((40,12,62,35),outline=255,width=3);d.line((70,12,88,35,70,35),fill=255,width=3)
 v=np.minimum(a,1-.85*np.asarray(marks)/255)
 assert not np.any(m&ink)
 yield 'margin_marks',v,m
 yy,xx=np.argwhere(ink)[len(np.argwhere(ink))//2]
 m=np.zeros_like(ink);m[max(0,yy-12):yy+13,max(0,xx-12):xx+13]=True
 v=a.copy();v[m]=.1
 yield 'overlap_marks',v,m
def life(q,M):
 S=safe(q,M,2);assert not np.any(S&M)
 f=np.pad(np.where(S,np.minimum(q,26),26),1,constant_values=26)
 d=diagram(f,1);return d[:,1]-d[:,0]
rows=[]
for y in range(3):
 for i in range(30):
  a,ink=generate(y)
  for view,v,M in views(a,ink):
   # Only the synthetic oracle confirms overlap; real review must be independent.
   refuse=view=='overlap_marks'
   for n in (96,192):
    if refuse:
     for method in ('span75_raw','span75_safe','learned_raw','learned_safe'):
      rows.append(dict(image=f'{y}-{i}',truth=y,view=view,n=n,method=method,refused=True,count=None,lower=None,upper=None))
     continue
    f=basis(v,n);cm=coarse_mask(M,n)
    for method,q in [('span75',f[2]),('learned',mix(f,W))]:
     for variant in ('raw','safe'):
      if variant=='safe':l=life(q,cm)
      else:
       d=diagram(np.pad(np.minimum(q,26),1,constant_values=26),1);l=d[:,1]-d[:,0]
      rows.append(dict(image=f'{y}-{i}',truth=y,view=view,n=n,method=method+'_'+variant,refused=False,count=int((l>4).sum()),lower=int((l>8).sum()),upper=int((l>0).sum())))
 print('completed truth',y,flush=True)
d=pd.DataFrame(rows);assert len(d)==90*6*2*4;d.to_csv('paired_views18.csv',index=False)
print('PASS',len(d),'method-view rows including',d.refused.sum(),'refusals')
