import numpy as np
from learned17 import basis_q,mix,coarse_mask,safe
from core import diagram
from cf20 import solve,valid,apply,protected,connected,border
from scipy.ndimage import distance_transform_edt
W=np.array([1,2,1,0,0])
def pool(q,n,method):
 f=basis_q(q,n)
 return f[2].copy() if method=='span75' else mix(f,W)
def block_counts(mask,n):
 d=mask.shape[0]//n
 return mask.reshape(n,d,n,d).sum(axis=(1,3))
def lift(q,n,edits,goal):
 d=q.shape[0]//n;out=q.copy()
 for j in edits:
  y,x=divmod(int(j),n);out[y*d:(y+1)*d,x*d:(x+1)*d]=31 if goal=='release' else 0
 return out
def descriptor(q,m):
 S=safe(q,m,2);d=diagram(np.pad(np.where(S,np.minimum(q,26),26),1,constant_values=26),1);life=d[:,1]-d[:,0]
 return dict(count=int((life>4).sum()),lower=int((life>8).sum()),upper=int((life>0).sum()),support=int(S.sum()))
def prepare(q,mask,full,witness,roi,anchor,n,pooling):
 c=pool(q,n,pooling);m=coarse_mask(mask,n);d=q.shape[0]//n;a=(anchor[0]//d,anchor[1]//d)
 K=coarse_mask(witness,n);r=block_counts(roi,n)==d*d;f=coarse_mask(full,n)
 obs=(c<=14)&r&~m;dist=distance_transform_edt(~obs)
 A={'unrestricted':np.ones(c.shape,bool),'annotated_block':f&r&~K,'inferred_corridor':r&~K&(dist<=3)}
 return c,m,a,K,A
def solve_lift(q,mask,c,m,a,K,A,goal,n,pooling,mode):
 if m[a] or np.any(m&border(c.shape)) or c[a]<=19 or np.any(c[border(c.shape)]<=19):
  return 'invalid_anchor_border',None,None,None
 if connected(c>14,a)==(goal=='release'):
  return 'already_target',None,None,None
 if mode!='unrestricted' and (np.any(m&K) or np.any(c[K]<=19)):
  return 'invalid_witness',None,None,None
 endpoint=31 if goal=='release' else 0
 costs=block_counts(q!=endpoint,n)
 # Endpoint-constant blocks cannot be relevant positive-cost graph edits.
 z=solve(c,m,a,goal,allowed=A[mode],cost=np.maximum(costs,1))
 if z is None:return 'infeasible',None,None,None
 assert valid(c,m,a,goal,z,11,17,2) and all(A[mode].flat[j] for j in z)
 out=lift(q,n,z,goal)
 after=pool(out,n,pooling);assert np.array_equal(after,apply(c,z,goal))
 assert not np.any((out!=q)&mask)
 assert int(np.count_nonzero(out!=q))==sum(int(costs.flat[j]) for j in z)
 assert not any(protected(c,m,a).flat[j] for j in z)
 if mode!='unrestricted':assert not np.any(np.isin(z,np.flatnonzero(K)))
 return 'feasible',z,out,after
