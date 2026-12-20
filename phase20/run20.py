import numpy as np,pandas as pd,json
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt
from cf20 import *
rng=np.random.default_rng(262001)
N=48;anchor=(23,19);remote=(23,42)
Y,X=np.indices((N,N));witness=(X-anchor[1])**2+(Y-anchor[0])**2<=16
roi=(X>=3)&(X<=34)&(Y>=5)&(Y<=41)
def draw(v,w):
 im=Image.new('L',(N,N),0);ImageDraw.Draw(im).line([tuple(z) for z in v],fill=255,width=w,joint='curve');return np.asarray(im)>0
def generate(goal,kind,i):
 for retry in range(400):
  t=np.linspace(0,2*np.pi,360,endpoint=False);rx=rng.uniform(9,12);ry=rng.uniform(11,15);angle=rng.uniform(-.35,.35)
  if kind=='diamond':
   rad=1/(np.abs(np.cos(t))+np.abs(np.sin(t)))
  elif kind=='harmonic':rad=1+rng.uniform(.10,.20)*np.cos(5*t+rng.uniform(0,6))
  else:rad=np.ones_like(t)
  xy=np.c_[rx*rad*np.cos(t),ry*rad*np.sin(t)]@np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])+[anchor[1],anchor[0]]
  xy=np.roll(xy,int(rng.integers(360)),axis=0);width=int(rng.integers(1,4))
  full=draw(np.vstack([xy,xy[0]]),width)
  gap=int(rng.integers(15,75));ink=full.copy() if goal=='release' else draw(xy[gap:],width)
  if (not np.any(full&witness)) and np.all(~full|roi) and not connected(~full,anchor) and connected(~ink,anchor)==(goal=='enclose'):break
 else:raise RuntimeError('geometry generation failed')
 q=rng.integers(24,32,(N,N));q[border(q.shape)]=31
 q[ink]=rng.integers(2,10,ink.sum())
 # randomly faint existing ink, creating additional robust uncertainty
 faint=ink&(rng.random(q.shape)<.18);q[faint]=rng.integers(10,15,faint.sum())
 q[17:30,38]=5;q[17:30,45]=5;q[17,38:46]=5;q[29,38:46]=5
 q[witness]=31;q[remote]=31
 m=np.zeros_like(ink)
 if i%5==0:m[7:11,38:42]=True
 if i%5==1:
  # mask a small non-witness neighborhood of the target stroke; unknown, not editable
  yy,xx=np.argwhere(full)[int(rng.integers(full.sum()))];m[max(1,yy-1):yy+2,max(1,xx-1):xx+2]=True
 m[witness]=False;m[border(q.shape)]=False
 assert connected(q>14,anchor)==(goal=='enclose')
 return q,m,full,ink,width,gap
def h1(q):
 l,k=label(q>14,CROSS);return k-len(set(l[border(q.shape)])-{0})
rows=[];examples=[]
for goal in ('release','enclose'):
 for kind in ('ellipse','diamond','harmonic'):
  for i in range(20):
   q,m,full,ink,width,gap=generate(goal,kind,i)
   observed=(q<=14)&roi&~m
   d=distance_transform_edt(~observed)
   one=np.ones(q.shape,int);soft=1+np.floor(d).astype(int)
   methods={'base':(np.ones(q.shape,bool),one),'witness':(~witness,one),'corridor':(roi&~witness&(d<=3),one),'soft':(roi&~witness,soft),'oracle':(full&~witness,one)}
   for method,(allowed,cost) in methods.items():
    z=solve(q,m,anchor,goal,allowed=allowed,cost=cost);ok=z is not None;out=apply(q,z,goal) if ok else q
    good=valid(q,m,anchor,goal,z,11,17,2)
    if ok:
     assert good and all(allowed.flat[j] and not protected(q,m,anchor).flat[j] for j in z)
     assert len(z)>0 # nominal state differs from target
     if method!='base':
      assert np.all(out[witness]>19) and not np.any(m&witness)
     if i==3 and kind=='ellipse':examples.append(dict(goal=goal,method=method,q=q.tolist(),out=out.tolist(),mask=m.astype(int).tolist(),full=full.astype(int).tolist(),allowed=allowed.astype(int).tolist(),edits=[int(j) for j in z]))
    rows.append(dict(case=f'{goal}-{kind}-{i}',goal=goal,shape=kind,method=method,feasible=ok,robust_valid=good,n_edits=len(z) if ok else None,objective=sum(int(cost.flat[j]) for j in z) if ok else None,all_edits_on_contour=all(full.flat[j] for j in z) if ok else None,fraction_on_contour=np.mean([full.flat[j] for j in z]) if ok else None,near_anchor_all=all(witness.flat[j] for j in z) if ok else None,witness_intact=bool(np.all(out[witness]>19)) if ok else None,min_anchor_dist=min(np.hypot(j//N-anchor[0],j%N-anchor[1]) for j in z) if ok else None,nominal_h1_delta=h1(out)-h1(q) if ok else None,remote_preserved=connected(out>14,remote)==connected(q>14,remote) if ok else None,mask_pixels=int(m.sum()),gap_points=gap,width=width))
  print(goal,kind,flush=True)
df=pd.DataFrame(rows);df.to_csv('results20.csv',index=False);json.dump(examples,open('examples20.json','w'))
print('PASS',len(df),'case-method runs')
