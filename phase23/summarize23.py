import numpy as np,pandas as pd,json
from sklearn.metrics import f1_score,balanced_accuracy_score
d=pd.read_csv('predictions23.csv');d['exact']=d.pred==d.truth
rows=[]
for (m,v),g in d.groupby(['method','view']):
 rows.append(dict(method=m,view=v,n=len(g),accuracy=g.exact.mean(),balanced_accuracy=np.mean([g.loc[g.truth==y,'exact'].mean() for y in range(3)]),macro_f1=f1_score(g.truth,g.pred,labels=[0,1,2],average='macro',zero_division=0),family_familiar=g.loc[g.family=='familiar','exact'].mean(),family_external=g.loc[g.family=='external','exact'].mean()))
r=pd.DataFrame(rows);r.to_csv('metrics23.csv',index=False)
z=d.pivot(index=['image','truth','family','method'],columns='view',values='pred').reset_index()
pair=[]
for m,g in z.groupby('method'):
 for v in ['neutral','reversed','reversed_degraded','reversed_incomplete_mask']:
  pair.append(dict(method=m,view=v,agreement=(g[v]==g.aligned).mean()))
pd.DataFrame(pair).to_csv('paired_agreement23.csv',index=False)
p=r.pivot(index='method',columns='view',values='accuracy');p['worst_view']=p.min(axis=1);p['worst_complete_mask_view']=p[['aligned','neutral','reversed','reversed_degraded']].min(axis=1);p.to_csv('accuracy_matrix23.csv')
print(p.round(4).to_string())
lock=json.load(open('locked23.json'));best=sorted(lock,key=lambda m:(-lock[m]['val_accuracy'],m))[0]
# stratified bootstrap draws, within each truth/family cell; all views kept together, exploratory percentile
a=d[d.method=='span75_count_mask'].pivot(index=['image','truth','family'],columns='view',values='exact');b=d[d.method==best].pivot(index=['image','truth','family'],columns='view',values='exact');assert a.index.equals(b.index)
diff=a.astype(int)-b.astype(int);rng=np.random.default_rng(262302);groups=[np.array(v) for v in diff.reset_index().groupby(['truth','family']).indices.values()]
res=[]
for j in range(2000):
 ix=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups]);res.append(diff.iloc[ix].mean().to_numpy())
q=np.quantile(res,[.025,.975],axis=0)
out=pd.DataFrame(dict(view=diff.columns,point=diff.mean().to_numpy(),lower=q[0],upper=q[1],comparator=best));out.to_csv('paired_bootstrap23.csv',index=False)
print('validation winner',best,lock[best]);print(out.round(4).to_string(index=False))
print('family external aligned/reversed')
print(r[r.view.isin(['aligned','reversed'])].pivot(index='method',columns='view',values='family_external').round(4).to_string())
