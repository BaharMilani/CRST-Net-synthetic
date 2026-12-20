import numpy as np,pandas as pd,json
from cf19 import *
rng=np.random.default_rng(261901)
def generate(goal,i):
 n=32;anchor=(14,13);q=rng.integers(24,32,(n,n));b=border(q.shape);q[b]=31
 # variable thickness, low but some uncertain dark stroke values; remove a top-side span for open cases
 y0,y1=int(rng.integers(5,8)),int(rng.integers(21,24));x0,x1=int(rng.integers(4,7)),int(rng.integers(19,22));th=int(rng.integers(1,4))
 ring=np.zeros(q.shape,bool);ring[y0:y1+1,x0:x1+1]=True;ring[y0+th:y1-th+1,x0+th:x1-th+1]=False
 q[ring]=rng.integers(2,15,ring.sum())
 if goal=='enclose':
  x=int(rng.integers(x0+th+1,x1-th-1));k=int(rng.integers(1,6));q[y0:y0+th,x:x+k]=rng.integers(15,24,(th,k))
 # another small closed rectangle, remote anchor; no semantic claims
 q[8:16,25]=5;q[8:16,29]=5;q[8,25:30]=5;q[15,25:30]=5
 remote=(12,27);q[anchor]=q[remote]=31
 mask=np.zeros(q.shape,bool)
 # known protected unknowns on a margin or at the target boundary, or a fully protected wall
 if i%5==0:mask[3:6,25:29]=True
 if i%5==1:mask[y0:y0+th,x0+2:x0+5]=True
 if i%5==2 and goal=='release':mask[ring]=True
 if i%5==2 and goal=='enclose':
  # protected route to exterior so no robust enclosure is possible
  mask[1:anchor[0],anchor[1]]=True
 mask[b]=False;mask[anchor]=False;mask[remote]=False
 assert connected(q>14,anchor)==(goal=='enclose')
 return q,mask,anchor,remote
def h1(q,t=14):
 bg=q>t;l,k=label(bg,CROSS);ex=set(l[border(q.shape)])-{0};return k-len(ex)
rows=[];examples=[]
for goal in ('release','enclose'):
 for i in range(60):
  q,m,a,r=generate(goal,i)
  for name,pars in [('nominal',(14,14,0)),('robust',(11,17,2))]:
   z=solve(q,m,a,goal,*pars);ok=z is not None;out=apply(q,z,goal) if ok else q
   v=valid(q,m,a,goal,z,11,17,2)
   nominal_ok=valid(q,m,a,goal,z,14,14,0)
   if name=='robust' and ok:assert v
   nvalid=0
   if ok:
    assert nominal_ok and all(not protected(q,m,a).flat[j] for j in z)
    for j in range(25):
     noisy=np.clip(out+rng.integers(-2,3,q.shape),0,31);noisy[m]=rng.integers(0,32,m.sum());t=int(rng.integers(11,18))
     nvalid+=int(connected(noisy>t,a)==(goal=='release'))
    if name=='robust':assert nvalid==25
    if i==3:examples.append(dict(goal=goal,method=name,q=q.tolist(),out=out.tolist(),mask=m.astype(int).tolist(),anchor=a,edits=[int(j) for j in z]))
   rows.append(dict(case=f'{goal}-{i}',goal=goal,method=name,feasible=ok,cost=len(z) if ok else None,nominal_valid=nominal_ok,robust_valid=v,random_success=nvalid if ok else None,global_h1_change=h1(out)-h1(q) if ok else None,remote_preserved=connected(out>14,r)==connected(q>14,r) if ok else None,mask_cells=m.sum(),all_edits_anchor_neighbors=bool(z and all(abs(j//q.shape[1]-a[0])+abs(j%q.shape[1]-a[1])==1 for j in z)) if ok else None))
d=pd.DataFrame(rows);d.to_csv('results19.csv',index=False);json.dump(examples,open('examples19.json','w'))
print('PASS',len(d),'case-method runs')
for (g,m),a in d.groupby(['goal','method']):
 b=a[a.feasible];print(g,m,'feasible',len(b),'robust valid',a.robust_valid.sum(),'median cost',b.cost.median(),'mean cost',b.cost.mean(),'random successes',b.random_success.sum(),'/',25*len(b),'expected global h1',sum(b.global_h1_change==(-1 if g=='release' else 1)),'remote',b.remote_preserved.sum())
print('all robust feasible/nominal pairing')
p=d.pivot(index='case',columns='method',values='cost').dropna();print(p.describe(), 'cost increase', (p.robust-p.nominal).mean());assert (p.robust>=p.nominal).all()
