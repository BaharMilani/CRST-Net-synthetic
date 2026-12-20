from itertools import combinations
from integration21 import *
rng=np.random.default_rng(262102);n=5;N=10;a=(2,2);b=border((n,n));cnt=0;infeas=0;positive=0
for i in range(40):
 q=rng.integers(0,32,(N,N),dtype=np.int32);q[np.repeat(np.repeat(b,2,0),2,1)]=31;q[4:6,4:6]=31
 M=rng.random((N,N))<.025;M[np.repeat(np.repeat(b,2,0),2,1)]=False;M[4:6,4:6]=False
 m=coarse_mask(M,n);A=rng.random((n,n))<.8
 for method in ('span75','learned'):
  c=pool(q,n,method)
  for goal in ('release','enclose'):
   end=31 if goal=='release' else 0;cost=block_counts(q!=end,n);z=solve(c,m,a,goal,allowed=A,cost=np.maximum(cost,1))
   result=None if z is None else int((lift(q,n,z,goal)!=q).sum());brute=None
   cand=np.flatnonzero(A&~protected(c,m,a)).tolist()
   for k in range(len(cand)+1):
    for v in combinations(cand,k):
     out=lift(q,n,v,goal);p=pool(out,n,method)
     # Recompute the pooled fine image rather than applying coarse edits.
     if valid(p,m,a,goal,[],11,17,2):
      x=int((q!=out).sum())
      if brute is None or x<brute:brute=x
   assert result==brute
   if z is None:infeas+=1
   else:
    positive+=int(result>0)
    assert np.array_equal(pool(lift(q,n,z,goal),n,method),apply(c,z,goal))
   cnt+=1
print('PASS',cnt,'exhaustive lifted fine-block optimum comparisons;',infeas,'infeasible,',positive,'positive optima')
