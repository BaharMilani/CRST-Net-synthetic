import numpy as np
from itertools import combinations
from cf19 import *
rng=np.random.default_rng(261902)
cnt=0;impossible=0
for i in range(200):
 q=rng.integers(0,32,(4,5));b=border(q.shape);q[b]=31;anchor=(1,1);q[anchor]=31
 m=(rng.random(q.shape)<.25)&~b;m[anchor]=False
 candidates=np.flatnonzero(~protected(q,m,anchor)).tolist()
 for goal in ('release','enclose'):
  opt=solve(q,m,anchor,goal)
  brute=None
  for k in range(len(candidates)+1):
   found=False
   for z in combinations(candidates,k):
    if valid(q,m,anchor,goal,z,11,17,2):brute=k;found=True;break
   if found:break
  assert (None if opt is None else len(opt))==brute,(q,m,goal,opt,brute)
  if opt is None:impossible+=1
  else:assert valid(q,m,anchor,goal,opt,11,17,2)
  cnt+=1
print('PASS',cnt,'exact minimum-cost comparisons on 200 random tiny grids;',impossible,'infeasible')
