import numpy as np
from learned17 import *
from core import diagram
rng=np.random.default_rng(261702);cnt=0;masked=0;positive=0
for i in range(120):
 d=int(rng.choice([2,4,8]));n=12;g=rng.integers(0,32,(n*d,n*d),dtype=np.int32)
 M=rng.random(g.shape)<.008
 # test all 70 parameter vectors on each grid; masks and perturbations share fixed grid
 z=np.clip(g+rng.integers(-2,3,g.shape),0,31).astype(np.int32);z[M]=rng.integers(0,32,M.sum())
 alt=g.copy();alt[M]=rng.integers(0,32,M.sum())
 f,b,c=basis_q(g,n),basis_q(z,n),basis_q(alt,n);Mc=coarse_mask(M,n)
 for w in GRID:
  q=mix(f,w);v=mix(b,w);a=mix(c,w)
  assert np.array_equal(q[~Mc],a[~Mc]) and np.all(np.abs(q[~Mc]-v[~Mc])<=2)
  S=safe(q,Mc);assert np.array_equal(S,safe(a,Mc)) and not (S&Mc).any()
  assert np.array_equal(q[S],a[S])
  def life(x):
   D=diagram(np.pad(np.where(S,np.minimum(x,26),26),1,constant_values=26),1)
   return D[:,1]-D[:,0]
  l,m=life(q),life(v)
  assert (l>8).sum()<=(m>4).sum()<=(l>0).sum()
  positive+=int((l>4).sum()>0);cnt+=1;masked+=1
print('PASS',cnt,'fixed-grid/pooling and H1 certificate checks;',masked,'arbitrary masked-value invariance checks;',positive,'positive reference H1')
