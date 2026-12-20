import numpy as np
from itertools import combinations
from cf20 import *
rng=np.random.default_rng(262002);n=0;infeas=0;pos=0
for i in range(240):
 q=rng.integers(0,32,(5,5));b=border(q.shape);q[b]=31;a=(2,2);q[a]=31
 m=(rng.random(q.shape)<.2)&~b;m[a]=False
 allowed=rng.random(q.shape)<.8
 c=rng.integers(1,6,q.shape)
 candidates=np.flatnonzero(allowed&~protected(q,m,a)).tolist()
 for goal in ('release','enclose'):
  opt=solve(q,m,a,goal,allowed=allowed,cost=c)
  brute=None
  for k in range(len(candidates)+1):
   for z in combinations(candidates,k):
    if valid(q,m,a,goal,z,11,17,2):
     cost=sum(int(c.flat[j]) for j in z)
     if brute is None or cost<brute:brute=cost
  result=None if opt is None else sum(int(c.flat[j]) for j in opt)
  assert result==brute
  if opt is None:infeas+=1
  else:
   assert all(allowed.flat[j] for j in opt) and valid(q,m,a,goal,opt,11,17,2)
   pos+=int(result>0)
  n+=1
print('PASS',n,'weighted exhaustive comparisons,',infeas,'infeasible,',pos,'positive-cost optima')
