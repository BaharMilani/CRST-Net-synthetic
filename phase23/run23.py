import numpy as np,pandas as pd
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter,label,sobel
from core import betti,diagram
from learned17 import basis_q,mix,safe,coarse_mask
from pooling14 import pool
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score,f1_score
import json
rng=np.random.default_rng(262301);N=192;W=np.array([1,2,1,0,0])
mask=np.zeros((N,N),bool);mask[3:28,5:65]=True
incomplete=mask.copy();incomplete[:,35:]=False
def draw(v,w):
 im=Image.new('L',(N,N),0);ImageDraw.Draw(im).line([tuple(z) for z in v],fill=1,width=w,joint='curve');return np.asarray(im)>0
def geometry(y,family):
 for attempt in range(300):
  inks=[];contr=[]
  for j,cx in enumerate((51,142)):
   t=np.linspace(0,2*np.pi,360,endpoint=False)
   if family=='external':r=1+rng.uniform(.09,.23)*np.sin(int(rng.integers(3,7))*t+rng.uniform(0,6))
   else:
    kind=int(rng.integers(3));r=np.ones_like(t) if kind==0 else 1/(np.abs(np.cos(t))**(1 if kind==1 else 2.7)+np.abs(np.sin(t))**(1 if kind==1 else 2.7))**(1/(1 if kind==1 else 2.7))
   rx,ry=rng.uniform(19,32,2);cy=rng.uniform(92,145);theta=rng.uniform(-.7,.7)
   v=np.c_[rx*r*np.cos(t),ry*r*np.sin(t)]@np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])+[cx,cy]
   v=np.roll(v,int(rng.integers(360)),axis=0);gap=int(rng.integers(18,75));w=int(rng.integers(1,6))
   v=np.vstack([v,v[0]]) if j<y else v[gap:]
   inks.append(draw(v,w));contr.append(float(rng.uniform(.3,.88)))
  ink=inks[0]|inks[1]
  if betti(ink)[1]==y and not np.any(ink&mask):
   a=np.ones((N,N))
   for k in range(2):a-=contr[k]*gaussian_filter(inks[k].astype(float),float(rng.uniform(.05,1.1)))
   a+=rng.uniform(-.018,.018,a.shape)
   return np.clip(a,0,1)
 raise RuntimeError('generator failed')
def render(a,style,view):
 if view=='reversed_degraded':a=1-(1-gaussian_filter(a,1.1))*.65
 im=Image.new('L',(N,N),0);d=ImageDraw.Draw(im)
 for j in range(style):d.ellipse((10+25*j,7,25+25*j,23),outline=255,width=3)
 # same modest straight stroke for all styles; no text rendering
 d.line((7,26,60,26),fill=90,width=1)
 v=np.minimum(a,1-.9*np.asarray(im)/255)
 return v,incomplete if view=='reversed_incomplete_mask' else mask
def lifetime(q,M=None):
 if M is None:f=np.minimum(q,26)
 else:
  s=safe(q,M);f=np.where(s,np.minimum(q,26),26)
 z=diagram(np.pad(f,1,constant_values=26),1);return z[:,1]-z[:,0]
def phf(l):
 return np.array([(l>k).sum() for k in (2,4,8,12,16)]+[l.sum(),l.max(initial=0)],float)
def hog(a):
 a=np.asarray(Image.fromarray(a.astype(np.float32)).resize((48,48),Image.Resampling.BILINEAR))
 dx=sobel(a,axis=1);dy=sobel(a,axis=0);ang=(np.arctan2(dy,dx)%np.pi)*9/np.pi;mag=np.hypot(dx,dy)
 z=[]
 for y in range(0,48,8):
  for x in range(0,48,8):
   h=np.bincount(np.floor(ang[y:y+8,x:x+8]).astype(int).ravel(),weights=mag[y:y+8,x:x+8].ravel(),minlength=9)[:9];z.extend(h/np.sqrt((h*h).sum()+1e-6))
 return np.array(z)
def features(a,M):
 q=np.rint(a*31).astype(np.int32);f=basis_q(q,96);cm=coarse_mask(M,96);out={};cnt={}
 for variant in ('raw','mask'):
  c=a if variant=='raw' else np.where(M,1,a)
  out['pixel_'+variant]=np.asarray(Image.fromarray(c.astype(np.float32)).resize((24,24),Image.Resampling.BILINEAR)).ravel()
  out['hog_'+variant]=hog(c)
  geom=[]
  for t in (.25,.50,.75,.9):
   ink=c<t;b0,b1=betti(ink);geom.extend([ink.mean(),b0,b1])
  out['geometry_'+variant]=np.asarray(geom)
  for m,g in [('span75',f[2]),('learned',mix(f,W)),('lanczos',pool(c,96,'lanczos'))]:
   # Lanczos mask comparator whitens before interpolation and then uses propagated safe support.
   l=lifetime(g,cm if variant=='mask' else None)
   out[m+'_ph_'+variant]=phf(l)
   if m=='span75':cnt[variant]=int((l>4).sum())
 return out,cnt
datasets={x:[] for x in ['train','val','test']};meta=[];pred=[]
for y in range(3):
 for i in range(120):
  split='train' if i<60 else 'val' if i<80 else 'test';family='external' if i>=100 else 'familiar';a=geometry(y,family);iid=f'{y}-{i}'
  if split=='test':views=[('aligned',y),('neutral',1),('reversed',2-y),('reversed_degraded',2-y),('reversed_incomplete_mask',2-y)]
  else:views=[('aligned',y if rng.random()<.85 else int(rng.integers(3)))]
  for view,style in views:
   v,m=render(a,style,view);fs,cnt=features(v,m);datasets[split].append((iid,y,family,view,style,fs,cnt))
  meta.append(dict(image=iid,truth=y,split=split,family=family))
 print('generated',y,flush=True)
names=list(datasets['train'][0][5]);models={};select=[]
def xy(ds,m):return np.stack([r[5][m] for r in ds]),np.array([r[1] for r in ds])
for m in names:
 x,y=xy(datasets['train'],m);v,t=xy(datasets['val'],m);best=None
 for C in (.1,1,10):
  mod=make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=1000,random_state=262301));mod.fit(x,y);acc=float((mod.predict(v)==t).mean());select.append(dict(method=m,C=C,val_accuracy=acc))
  if best is None or acc>best[0]+1e-12:best=(acc,C,mod)
 models[m]=best
pd.DataFrame(select).to_csv('validation23.csv',index=False)
lock={m:dict(val_accuracy=b[0],C=b[1]) for m,b in models.items()}
json.dump(lock,open('locked23.json','w'),indent=2)
for m,b in models.items():
 x,t=xy(datasets['test'],m);p=b[2].predict(x)
 for r,pp in zip(datasets['test'],p):pred.append(dict(image=r[0],truth=r[1],family=r[2],view=r[3],style=r[4],method=m,pred=int(pp)))
for r in datasets['test']:
 for variant in ('raw','mask'):
  for clip in (True,False):
   p=r[6][variant]
   pred.append(dict(image=r[0],truth=r[1],family=r[2],view=r[3],style=r[4],method='span75_count_'+variant+('' if clip else '_unclipped'),pred=int(np.clip(p,0,2) if clip else p)))
pd.DataFrame(meta).to_csv('split23.csv',index=False);pd.DataFrame(pred).to_csv('predictions23.csv',index=False)
print('PASS',len(meta),'independent drawings',len(pred),'predictions')
