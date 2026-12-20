import numpy as np
from pooling14 import pool,feature
from sacf import rawspans
from itertools import product
BASIS=['min','q25','span75','span100','mean']
GRID=np.asarray([w for w in product(range(5),repeat=5) if sum(w)==4],dtype=int)
def basis(a,n):
 q=np.ascontiguousarray(np.rint(np.clip(a,0,1)*31),dtype=np.int32)
 return basis_q(q,n)
def basis_q(q,n):
 q=np.ascontiguousarray(q,dtype=np.int32);d=q.shape[0]//n;assert q.shape==(n*d,n*d)
 b=q.reshape(n,d,n,d).transpose(0,2,1,3).reshape(n,n,d*d);k=(d*d+3)//4-1
 f={'min':b.min(-1),'q25':np.partition(b,k,axis=-1)[:,:,k],'mean':(b.sum(-1)+d*d//2)//(d*d)}
 z=rawspans(q,n)
 f['span75']=np.minimum(f['q25'],z[1]);f['span100']=np.minimum(f['q25'],z[2])
 return np.stack([f[m] for m in BASIS]).astype(np.int32)
def mix(f,w):
 assert np.asarray(w).shape==(5,) and (w>=0).all() and sum(w)==4
 # deterministic nearest-integer half-up, translation equivariant for integer shifts
 return np.ascontiguousarray((np.tensordot(w,f,axes=1)+2)//4,dtype=np.int32)
def h1(q):return int(feature(q)[0])
def safe(q,M,e=2):
 from scipy.ndimage import label
 P=(q<26+e)|M;L,n=label(P,np.ones((3,3),int))
 bad=np.unique(L[M]);bad=bad[bad!=0]
 return P&~np.isin(L,bad)
def coarse_mask(M,n):
 d=M.shape[0]//n;assert M.shape==(d*n,d*n)
 return M.reshape(n,d,n,d).any(axis=(1,3))
