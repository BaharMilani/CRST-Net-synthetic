import pandas as pd
d=pd.read_csv('results20.csv');rows=[]
for (g,m),a in d.groupby(['goal','method']):
 b=a[a.feasible];rows.append(dict(goal=g,method=m,n=len(a),feasible=len(b),robust_valid=int(a.robust_valid.sum()),mean_edit=b.n_edits.mean(),mean_objective=b.objective.mean(),all_on_contour=int(b.all_edits_on_contour.sum()),fraction_on_contour=b.fraction_on_contour.mean(),near_anchor_all=int(b.near_anchor_all.sum()),witness_intact=int(b.witness_intact.sum()),expected_h1=int((b.nominal_h1_delta==(-1 if g=='release' else 1)).sum()),remote_preserved=int(b.remote_preserved.sum()),all_on_rate=b.all_edits_on_contour.mean()))
r=pd.DataFrame(rows);r.to_csv('summary20.csv',index=False);print(r.round(4).to_string(index=False));z=d.pivot(index=['goal','case'],columns='method',values='n_edits')
for g in ['release','enclose']:
 a=z.loc[g].dropna(subset=['base','corridor']);print(g,len(a),'paired corridor vs base mean edit increase',(a.corridor-a.base).mean())
