import heapq,numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow,breadth_first_order
from scipy.ndimage import label
CROSS=np.array([[0,1,0],[1,1,1],[0,1,0]])
def border(shape):
 b=np.zeros(shape,bool);b[[0,-1],:]=True;b[:,[0,-1]]=True;return b
def adj(i,h,w):
 y,x=divmod(i,w)
 if y:yield i-w
 if y+1<h:yield i+w
 if x:yield i-1
 if x+1<w:yield i+1
def connected(bg,anchor):
 l,_=label(bg,CROSS);k=l[anchor];return bool(k and np.any(l[border(bg.shape)]==k))
def extreme(q,mask,goal,lo,hi,e):
 return ((q>hi+e)&~mask) if goal=='release' else ((q>lo-e)|mask)
def protected(q,mask,anchor):
 p=mask|border(q.shape);p[anchor]=True;return p
def apply(q,edits,goal):
 r=q.copy()
 for i in edits:r.flat[i]=31 if goal=='release' else 0
 return r
def solve(q,mask,anchor,goal,lo=11,hi=17,e=2,allowed=None,cost=None):
 assert q.shape==mask.shape and not mask[anchor] and not np.any(mask&border(q.shape))
 assert 0<=e<=lo<=hi<31-e and q[anchor]>hi+e and np.all(q[border(q.shape)]>hi+e)
 h,w=q.shape;n=h*w;start=anchor[0]*w+anchor[1];b=border(q.shape).ravel();p=protected(q,mask,anchor).ravel()
 if allowed is not None:
  assert allowed.shape==q.shape
  p=p|~allowed.ravel()
 costs=np.ones(n,dtype=np.int64) if cost is None else np.asarray(cost,dtype=np.int64).ravel()
 assert len(costs)==n and (costs>=1).all()
 g=extreme(q,mask,goal,lo,hi,e).ravel();inf=int(costs.sum()+1)
 if goal=='release':
  # No traversing protected foreground or unknown cells.
  dist=np.full(n,inf,dtype=int);prev=np.full(n,-1,int);dist[start]=0;heap=[(0,start)]
  end=None
  while heap:
   d,i=heapq.heappop(heap)
   if d!=dist[i]:continue
   if b[i]:end=i;break
   for j in adj(i,h,w):
    if p[j] and not g[j]:continue
    z=d+(int(costs[j]) if not g[j] else 0)
    if z<dist[j]:dist[j]=z;prev[j]=i;heapq.heappush(heap,(z,j))
  if end is None:return None
  path=[];i=end
  while i!=start:path.append(i);i=prev[i]
  return sorted(i for i in path if not g[i])
 # vertex split on maximal possible background. Capacity infinite at anchors/border/masks.
 source=2*n;sink=source+1
 u=[];v=[];c=[]
 def edge(a,b,k):u.append(a);v.append(b);c.append(k)
 for i in np.flatnonzero(g):
  edge(2*i,2*i+1,inf if p[i] else int(costs[i]))
  if b[i]:edge(2*i+1,sink,inf)
  for j in adj(i,h,w):
   if g[j]:edge(2*i+1,2*j,inf)
 edge(source,2*start,inf)
 cap=coo_matrix((np.array(c,np.int64),(u,v)),shape=(2*n+2,2*n+2)).tocsr()
 f=maximum_flow(cap,source,sink)
 if f.flow_value>=inf:return None
 residual=cap-f.flow;residual.data=(residual.data>0).astype(np.int8);residual.eliminate_zeros()
 reach=np.zeros(2*n+2,bool);reach[breadth_first_order(residual,source,directed=True,return_predecessors=False)]=True
 cut=[int(i) for i in np.flatnonzero(g) if reach[2*i] and not reach[2*i+1]]
 assert sum(int(costs[i]) for i in cut)==f.flow_value and not any(p[i] for i in cut)
 return cut
def valid(q,mask,anchor,goal,edits,lo,hi,e):
 if edits is None:return False
 if any(protected(q,mask,anchor).flat[i] for i in edits):return False
 f=extreme(apply(q,edits,goal),mask,goal,lo,hi,e)
 return connected(f,anchor)==(goal=='release')
