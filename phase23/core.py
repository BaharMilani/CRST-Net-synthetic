import ctypes as ct
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, label
from scipy.stats import rankdata
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
LIB=ct.CDLL(str(Path(__file__).resolve().parent/'ph.so'))
ARR=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
LIB.ph.argtypes=[ARR,ct.c_int,ct.c_int,ct.c_int,ARR];LIB.ph.restype=ct.c_int
Q=31
def filtration(a,method):
    a=np.asarray(a,dtype=float)
    if method=='rank':
        a=rankdata(a.ravel(),method='max').reshape(a.shape)/a.size
    elif method.startswith('anchor'):
        # fixed development grid: quantile anchor then optional smoothing and blend
        _,s,blend=method.split('_');s=float(s);blend=float(blend)
        lo,hi=np.quantile(a,[.01,.98])
        # floor to prevent exploding nearly blank images
        z=np.clip((a-lo)/max(.20,hi-lo),0,1)
        z=gaussian_filter(z,s) if s else z
        a=(1-blend)*a+blend*z
    elif method!='raw':raise ValueError(method)
    return np.ascontiguousarray(np.round(np.clip(a,0,1)*Q),dtype=np.int32)
def diagram(a,k):
    a=np.ascontiguousarray(a,dtype=np.int32)
    o=np.zeros(2*(a.size+1),dtype=np.int32);n=LIB.ph(a,*a.shape,k,o)
    return o[:2*n].reshape(-1,2)
def dist(a,b):
    # integer quantization, distances in half-steps (0..62)
    n,m=len(a),len(b)
    if not n:return int(np.max(b[:,1]-b[:,0],initial=0))/(2*Q)
    if not m:return int(np.max(a[:,1]-a[:,0],initial=0))/(2*Q)
    C=np.full((n+m,n+m),2*Q+1,dtype=np.int16)
    C[:n,:m]=2*np.max(np.abs(a[:,None,:]-b[None,:,:]),axis=2)
    C[np.arange(n),m+np.arange(n)]=a[:,1]-a[:,0]
    C[n+np.arange(m),np.arange(m)]=b[:,1]-b[:,0];C[n:,m:]=0
    lo,hi=0,Q
    while lo<hi:
        mid=(lo+hi)//2
        if np.all(maximum_bipartite_matching(csr_matrix(C<=mid),perm_type='column')>=0):hi=mid
        else:lo=mid+1
    return lo/(2*Q)
def betti(mask):
    _,a=label(mask,np.ones((3,3)))
    lab,b=label(~mask)
    ext=set(np.r_[lab[0],lab[-1],lab[:,0],lab[:,-1]])-{0}
    return a,b-len(ext)
