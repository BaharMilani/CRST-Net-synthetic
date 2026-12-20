import numpy as np
from PIL import Image
from core import diagram
METHODS=['lanczos','mean','q25','min']
NS=(96,192,384)
def pool(a,n,method):
 h,w=a.shape;assert h==w and h%n==0
 if method=='lanczos':
  r=np.asarray(Image.fromarray(a.astype(np.float32)).resize((n,n),Image.Resampling.LANCZOS))
 else:
  d=h//n;b=a.reshape(n,d,n,d).transpose(0,2,1,3).reshape(n,n,d*d)
  if method=='min':r=b.min(-1)
  elif method=='mean':r=b.mean(-1)
  else:
   k=int(np.ceil(.25*d*d))-1;r=np.partition(b,k,axis=-1)[:,:,k]
 return np.ascontiguousarray(np.rint(np.clip(r,0,1)*31),dtype=np.int32)
def feature(q):
 f=np.pad(np.minimum(q,26),1,constant_values=26);d=diagram(f,1);l=d[:,1]-d[:,0]
 return np.array([(l>4).sum(),(l>8).sum(),(l>12).sum(),np.maximum(l-4,0).sum()],int)
def dis(a,b):
 den=(a+b).sum();return np.abs(a-b).sum()/den if den else np.nan
