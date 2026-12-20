import numpy as np,pandas as pd
d=pd.read_csv('sensitivity24.csv');d['exact']=d['count']==d.truth;d['error']=(d['count']-d.truth).abs();d['fp']=(d['count']>0)&(d.truth==0)
d['singleton']=d.lower==d.upper;d['truth_in_interval']=(d.lower<=d.truth)&(d.truth<=d.upper);d['width']=d.upper-d.lower
def s(g):return pd.Series(dict(n=len(g),accuracy=g.exact.mean(),mae=g.error.mean(),open_fpr=g.loc[g.truth==0,'fp'].mean(),singleton_coverage=g.singleton.mean() if g.threshold.iloc[0]>=4 else np.nan,singleton_accuracy=(g.loc[g.singleton,'lower']==g.loc[g.singleton,'truth']).mean(),truth_interval_coverage=g.truth_in_interval.mean() if g.threshold.iloc[0]>=4 else np.nan,mean_width=g.width.mean(),mask_overlap=g.mask_overlap.mean()))
r=d.groupby(['pooling','mode','mask','perturbation','threshold']).apply(s,include_groups=False) if False else pd.DataFrame([dict(zip(['pooling','mode','mask','perturbation','threshold'],k),**s(g).to_dict()) for k,g in d.groupby(['pooling','mode','mask','perturbation','threshold'])]);r.to_csv('metrics24.csv',index=False)
p=r[(r.threshold==4)&(r.pooling=='span75')].pivot(index=['mask','mode'],columns='perturbation',values='accuracy');print('Primary fixed Span75',p.round(4).to_string());print('Safe threshold sensitivity')
print(r[(r['mode']=='safe')&(r['mask']=='exact')].pivot(index=['pooling','threshold'],columns='perturbation',values='accuracy').round(4).to_string())
print('Safe intervals, reference, t4')
print(r[(r['mode']=='safe')&(r.perturbation=='reference')&(r.threshold==4)][['pooling','mask','accuracy','singleton_coverage','singleton_accuracy','truth_interval_coverage','mean_width','mask_overlap']].round(4).to_string(index=False))
c=pd.read_csv('certificate24.csv')
print('Certificate fixed pass',c.fixed_valid.sum(),'of',len(c),'recomputed in bound',c.recomputed_in_interval.sum())
print(c.groupby(['mask','pooling','threshold']).recomputed_in_interval.mean().to_string())
# paired stratified bootstrap, only stated five contrasts; no model fitting
rng=np.random.default_rng(262402);out=[]
for mask,pert in [('exact','reference'),('partial','reference'),('oversized','reference'),('exact','contrast'),('exact','blur')]:
 a=d[(d.pooling=='span75')&(d.threshold==4)&(d['mask']==mask)&(d.perturbation==pert)].pivot(index=['image','truth'],columns='mode',values='exact')
 delta=a.safe.astype(int)-a.fine_whiten.astype(int);groups=[np.array(v) for v in delta.reset_index().groupby('truth').indices.values()]
 bs=[delta.iloc[np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])].mean() for i in range(2000)];lo,hi=np.quantile(bs,[.025,.975])
 out.append(dict(mask=mask,perturbation=pert,difference=delta.mean(),lower=lo,upper=hi))
pd.DataFrame(out).to_csv('bootstrap24.csv',index=False);print(pd.DataFrame(out).round(4).to_string(index=False))
