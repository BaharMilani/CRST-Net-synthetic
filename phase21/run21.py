import numpy as np,pandas as pd
from PIL import Image,ImageDraw
from scipy.ndimage import label
from integration21 import *
rng=np.random.default_rng(262101);N=192;anchor=(92,76);remote=(94,160);Y,X=np.indices((N,N));K=(X-anchor[1])**2+(Y-anchor[0])**2<=100;roi=(X>=12)&(X<=136)&(Y>=16)&(Y<=170)
def draw(v,w):
 im=Image.new('L',(N,N),0);ImageDraw.Draw(im).line([tuple(z) for z in v],fill=255,width=w,joint='curve');return np.asarray(im)>0
def gen(goal,i):
 for attempt in range(250):
  t=np.linspace(0,2*np.pi,720,endpoint=False)
  r=1+rng.uniform(.02,.15)*np.cos(int(rng.integers(2,7))*t+rng.uniform(0,2*np.pi))+rng.uniform(.02,.09)*np.sin(3*t)
  x=anchor[1]+rng.uniform(29,45)*r*np.cos(t);y=anchor[0]+rng.uniform(35,52)*r*np.sin(t)
  p=np.roll(np.c_[x,y],int(rng.integers(720)),axis=0)
  w=int(rng.integers(5,11))
  full=draw(np.vstack([p,p[0]]),w);ink=full.copy() if goal=='release' else draw(p[int(rng.integers(35,125)):],w)
  if connected(~full,anchor)==False and connected(~ink,anchor)==(goal=='enclose') and not np.any(full&K) and np.all(~full|roi):break
 else:raise RuntimeError('generation failure')
 q=rng.integers(24,32,(N,N),dtype=np.int32);q[ink]=rng.integers(2,10,ink.sum());faint=ink&(rng.random(q.shape)<.15);q[faint]=rng.integers(10,15,faint.sum());q[K]=31
 remote_stroke=draw(np.array([[149,70],[175,70],[175,119],[149,119],[149,70]]),5);q[remote_stroke]=5;q[remote]=31
 q[:4,:]=q[-4:,:]=q[:,:4]=q[:,-4:]=31
 mask=np.zeros(q.shape,bool)
 if i%4==0:mask[12:20,148:162]=True
 if i%4==1:
  yy,xx=np.argwhere(full)[int(rng.integers(full.sum()))];mask[yy-2:yy+3,xx-2:xx+3]=True
 mask[K]=False
 return q,mask,full
rows=[]
for goal in ('release','enclose'):
 for i in range(30):
  q,M,full=gen(goal,i)
  # use fixed perturbations for all modes on each master
  noise=[rng.integers(-2,3,q.shape,dtype=np.int32) for _ in range(3)];masked=[rng.integers(0,32,M.sum(),dtype=np.int32) for _ in range(3)]
  for n in (48,96):
   for pooling in ('span75','learned'):
    c,m,a,k,A=prepare(q,M,full,K,roi,anchor,n,pooling);pre=descriptor(c,m)
    for mode in A:
     status,z,out,after=solve_lift(q,M,c,m,a,k,A,goal,n,pooling,mode)
     row=dict(image=f'{goal}-{i}',goal=goal,n=n,pooling=pooling,mode=mode,status=status,pre_count=pre['count'],pre_lower=pre['lower'],pre_upper=pre['upper'])
     if z is not None:
      ch=out!=q;post=descriptor(after,m);success=0;desc_ok=0
      S=safe(after,m,2)
      for j in range(3):
       p=np.clip(out+noise[j],0,31).astype(np.int32);p[M]=masked[j];cp=pool(p,n,pooling)
       assert np.max(np.abs(cp[~m]-after[~m]),initial=0)<=2
       t=(11,14,17)[j]
       assert connected(cp>t,a)==(goal=='release');success+=1
       ld=diagram(np.pad(np.where(S,np.minimum(cp,26),26),1,constant_values=26),1);cnt=int(((ld[:,1]-ld[:,0])>4).sum())
       assert post['lower']<=cnt<=post['upper'];desc_ok+=1
      row.update(block_edits=len(z),fine_edits=int(ch.sum()),contour_fraction=float((ch&full).sum()/ch.sum()),all_on_contour=bool(np.all(~ch|full)),post_count=post['count'],post_lower=post['lower'],post_upper=post['upper'],descriptor_delta=post['count']-pre['count'],random_ok=success,fixed_support_ph_ok=desc_ok,witness_intact=bool(np.all(after[k]>19)),lift_ok=True)
     rows.append(row)
 print(goal,'30 generated',flush=True)
df=pd.DataFrame(rows);df.to_csv('results21.csv',index=False);print('PASS',len(df),'method-view rows')
