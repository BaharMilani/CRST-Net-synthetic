import pandas as pd,numpy as np
d=pd.read_csv('paired_views18.csv');a=d[~d.refused].copy();a['exact']=a['count']==a.truth;a['error']=(a['count']-a.truth).abs();a['fp']=(a['count']>0)&(a.truth==0)
def s(g):
 return pd.Series(dict(views=len(g),exact=g.exact.mean(),mae=g.error.mean(),open_fpr=g.loc[g.truth==0,'fp'].mean()))
v=a.groupby(['method','view']).apply(s,include_groups=False);v.to_csv('view_metrics18.csv')
p=a.groupby('method').apply(s,include_groups=False);p.to_csv('primary_metrics18.csv')
r=a.groupby(['method','image','truth']).agg(lo=('count','min'),hi=('count','max'),cert_lo=('lower','min'),cert_hi=('upper','max')).reset_index()
rows=[]
for m,g in r.groupby('method'):
 for name,lo,hi in [('point_hull','lo','hi'),('certificate_hull','cert_lo','cert_hi')]:
  k=g[lo]==g[hi];rows.append(dict(method=m,envelope=name,drawings=len(g),truth_coverage=((g[lo]<=g.truth)&(g.truth<=g[hi])).mean(),mean_width=(g[hi]-g[lo]).mean(),singleton_coverage=k.mean(),singleton_accuracy=(g.loc[k,lo]==g.loc[k,'truth']).mean(),singleton_count=k.sum()))
h=pd.DataFrame(rows);h.to_csv('envelope18.csv',index=False);r.to_csv('drawing_envelopes18.csv',index=False)
z=a.pivot(index=['image','truth','method','n'],columns='view',values='count').reset_index()
r2=pd.DataFrame([dict(method=m,view=v,paired_equal=(g[v]==g.reference).mean(),paired_mae=(g[v]-g.reference).abs().mean()) for m,g in z.groupby('method') for v in ('rot90','low_contrast','blur','margin_marks')]);r2.to_csv('paired_nuisance18.csv',index=False)
print(p.round(4));print(v.round(4));print(h.round(4).to_string(index=False));print(r2.round(4).to_string(index=False))
