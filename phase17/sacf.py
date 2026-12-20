import ctypes as ct
from pathlib import Path
import numpy as np
from pooling14 import pool,feature,dis,NS
LIB=ct.CDLL(str(Path(__file__).resolve().parent/'span.so'))
ARR=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
LIB.spanpool.argtypes=[ARR,ct.c_int,ct.c_int,ARR];LIB.spanpool.restype=None
BASE=['lanczos','mean','q25','min'];CAND=['span50','span75','span100'];METHODS=BASE+CAND
def rawspans(q,n):
 q=np.ascontiguousarray(q,dtype=np.int32);d=q.shape[0]//n;assert q.shape==(n*d,n*d)
 out=np.empty((3,n,n),np.int32);LIB.spanpool(q,q.shape[0],d,out);return out
def features_all(a,n):
 q=np.ascontiguousarray(np.rint(np.clip(a,0,1)*31),dtype=np.int32)
 base={m:pool(a,n,m) for m in BASE}
 spans=rawspans(q,n)
 for i,m in enumerate(CAND):base[m]=np.minimum(base['q25'],spans[i])
 return {m:feature(f) for m,f in base.items()}
