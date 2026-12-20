import pandas as pd,numpy as np
from bounds18 import contrast_bounds
d=pd.read_csv('results21.csv').drop_duplicates(['image','n','pooling'])
# Method comparison only, not child group inference. Same synthetic drawings are paired.
def cells(p):
 return [np.c_[(a.pre_lower>=1).astype(int),(a.pre_upper>=1).astype(int)] for n in [48,96] for a in [d[(d.pooling==p)&(d.n==n)]]]
a,b=cells('learned'),cells('span75')
lo,hi=contrast_bounds([.5,.5],a,b)
point=d.groupby(['n','pooling']).pre_count.apply(lambda x:(x>=1).mean()).unstack()
crude=(point.learned-point.span75).mean()
assert lo<=crude<=hi
pd.DataFrame([dict(comparison='learned minus span75 binary count>=1, equal resolution mass',point=crude,lower=lo,upper=hi)]).to_csv('method_interval21.csv',index=False)
print('Synthetic equal-resolution descriptive contrast, point',crude,'outer interval',lo,hi)
