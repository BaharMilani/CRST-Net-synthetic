import numpy as np,pandas as pd
import generator24 as g
g.rng=np.random.default_rng(262403)
from generator24 import gen,mark,partial,exact,get,life
from learned17 import safe,coarse_mask
rows=[]
for y in range(3):
 for i in range(20):
  q,ink=gen(y)
  for conn in ('connected','disconnected'):
   v=q.copy();v[mark]=4
   if conn=='connected':v[15:18,25:48]=4
   fs=get(v);fw=get(np.where(partial,31,v).astype(np.int32));cm=coarse_mask(partial,96);em=coarse_mask(exact,96);clean=get(q)
   for method,c in fs.items():
    for mode,l in [('raw',life(c)),('partial_white',life(fw[method])),('partial_safe',life(c,safe(c,cm))),('exact_safe',life(c,safe(c,em))),('clean',life(clean[method]))]:
     rows.append(dict(image=f'{y}-{i}',truth=y,connection=conn,pooling=method,mode=mode,count=int((l>4).sum())))
d=pd.DataFrame(rows);d.to_csv('spill24.csv',index=False);d['exact']=d['count']==d.truth
z=d.groupby(['connection','pooling','mode']).exact.mean().unstack();z.to_csv('spill_summary24.csv');print(z.round(4).to_string())
