"""Post-hoc theorem check for nested admissible edit supports."""
import numpy as np
from cf20 import *
rng=np.random.default_rng(262003);n=0;nontrivial=0
for i in range(240):
 q=rng.integers(0,32,(5,5));b=border(q.shape);q[b]=31;a=(2,2);q[a]=31
 m=(rng.random(q.shape)<.10)&~b;m[a]=False
 u=rng.random(q.shape);sets=[u<.35,u<.65,u<.90];c=rng.integers(1,5,q.shape)
 for goal in ('release','enclose'):
  vals=[]
  for allowed in sets:
   z=solve(q,m,a,goal,allowed=allowed,cost=c)
   vals.append(np.inf if z is None else sum(c.flat[j] for j in z))
  assert vals[0]>=vals[1]>=vals[2]
  nontrivial+=int(vals[0]>vals[2]);n+=1
print('PASS',n,'nested-support monotonicity checks;',nontrivial,'strict cost or feasibility differences')
