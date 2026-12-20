import numpy as np,pandas as pd,json
from pathlib import Path
from synth15 import synth
from learned17 import *
from core import diagram
# Keep 384 held out of learning. Store pooled bases in scratch; no raw images saved.
def main():
 rng=np.random.default_rng(261701)
 sets={'train':[],'validation':[],'test':[]}
 for truth in range(3):
  for i in range(50):
   a,meta,blur,noise,specks=synth(truth,rng)
   split='train' if i<20 else 'validation' if i<30 else 'test'
   ns=(96,192,384) if split=='test' else (96,192)
   fs={n:basis(a,n) for n in ns};base={n:h1(pool(a,n,'lanczos')) for n in ns}
   sets[split].append((f'{truth}-{i}',truth,fs,base))
  print('generated truth',truth,flush=True)
 def evaluate(samples,weights):
  rows=[]
  for wid,w in weights:
   ys=[];pred=[]
   for iid,y,f,base in samples:
    p=[h1(mix(f[n],w)) for n in (96,192)];ys.append(y);pred.append(p)
   ys=np.array(ys);pred=np.array(pred);truth=np.repeat(ys[:,None],2,axis=1)
   mae=np.abs(pred-truth).mean();fpr=(pred[ys==0]>0).mean();delta=np.abs(pred[:,0]-pred[:,1]).mean();acc=(pred==truth).mean()
   rows.append(dict(candidate=wid,weights='|'.join(map(str,w)),mae=mae,open_fpr=fpr,disagreement=delta,accuracy=acc,objective=mae+.25*delta+fpr))
  return pd.DataFrame(rows).sort_values(['objective','accuracy','weights'],ascending=[True,False,True])
 tr=evaluate(sets['train'],list(enumerate(GRID)));tr.to_csv('train_candidates17.csv',index=False)
 shortlist=tr.head(10).candidate.to_list();val=evaluate(sets['validation'],[(i,GRID[i]) for i in shortlist]);val.to_csv('validation_candidates17.csv',index=False)
 ok=val[val.open_fpr<=.1];selected=int(ok.iloc[0].candidate) if len(ok) else int(val.sort_values(['open_fpr','objective','accuracy','weights'],ascending=[True,True,False,True]).iloc[0].candidate)
 w=GRID[selected];Path('locked_weights17.json').write_text(json.dumps(dict(candidate=selected,basis=BASIS,quarters=w.tolist(),validation_constraint_met=bool(len(ok))),indent=2))
 print('locked',selected,w.tolist(),flush=True)
 # The reserved test is scored only after weights have been written.
 rows=[]
 for iid,y,f,base in sets['test']:
  for n in (96,192,384):
   vals={m:h1(f[n][j]) for j,m in enumerate(BASIS)};vals['lanczos']=base[n];vals['learned']=h1(mix(f[n],w))
   for m,p in vals.items():rows.append(dict(image=iid,truth=y,n=n,method=m,pred=p,exact=p==y,abs_error=abs(p-y),false_positive=y==0 and p>0))
 d=pd.DataFrame(rows);assert len(d)==60*3*7;d.to_csv('test17.csv',index=False)
 print('PASS 150 synthetic drawings,',len(GRID),'trained candidates, 10 validated,',len(d),'reserved rendering cases')
if __name__=='__main__':main()
