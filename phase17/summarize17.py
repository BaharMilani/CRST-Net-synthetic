import pandas as pd,numpy as np,json
d=pd.read_csv('test17.csv')
def s(g):return pd.Series(dict(cases=len(g),accuracy=g.exact.mean(),mae=g.abs_error.mean(),open_fpr=g.loc[g.truth==0,'false_positive'].mean()))
r=d.groupby(['n','method']).apply(s,include_groups=False);r.to_csv('test_resolution_summary17.csv')
p=d[d.n.isin([96,192])].groupby('method').apply(s,include_groups=False);p.to_csv('test_primary_summary17.csv');print(p.round(4).to_string());print(r.round(4).to_string())
z=d.pivot(index=['image','truth','method'],columns='n',values='pred').reset_index();z['diff96_192']=(z[96]-z[192]).abs();z['diff192_384']=(z[192]-z[384]).abs();q=z.groupby('method')[['diff96_192','diff192_384']].mean();q.to_csv('paired_disagreement17.csv');print(q.round(4).to_string())
print('weights',json.load(open('locked_weights17.json')))
