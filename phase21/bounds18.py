"""Interval arithmetic for descriptive standardized contrasts (not causal identification)."""
from itertools import product
import numpy as np
def contrast_bounds(t,group1,group0):
 """Each cell: (n,2) array of independently admissible intervals in [0,1]; empty means unknown conditional mean [0,1]."""
 t=np.asarray(t,float);assert len(t)==len(group1)==len(group0) and np.isclose(t.sum(),1) and np.all(t>=0)
 def cell(x):
  x=np.asarray(x,float).reshape(-1,2)
  assert np.all((0<=x)&(x<=1)) and np.all(x[:,0]<=x[:,1])
  return x.mean(axis=0) if len(x) else np.array([0.,1.])
 a=np.stack([cell(x) for x in group1]);b=np.stack([cell(x) for x in group0])
 return float(t@(a[:,0]-b[:,1])),float(t@(a[:,1]-b[:,0]))
if __name__=='__main__':
 rng=np.random.default_rng(261802)
 for i in range(200):
  t=rng.dirichlet([1,1]);a=[];b=[]
  for g in (a,b):
   for s in range(2):g.append(np.sort(rng.uniform(0,1,(int(rng.integers(0,3)),2)),axis=1))
  low,high=contrast_bounds(t,a,b)
  vals=[]
  # Independent endpoints are jointly achievable in the interval model; empty cell means free mean.
  opts=[]
  for g in (a,b):
   for x in g:
    if not len(x):opts.append([0.,1.])
    else:opts.append([np.mean(z) for z in product(*x)])
  for z in product(*opts):vals.append(t@(np.array(z[:2])-np.array(z[2:])))
  assert np.allclose([low,high],[min(vals),max(vals)])
 print('PASS 200 exhaustive endpoint checks (post-hoc mathematical extension)')
