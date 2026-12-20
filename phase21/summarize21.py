import pandas as pd
d=pd.read_csv('results21.csv')
rows=[]
for (g,p,m),a in d.groupby(['goal','pooling','mode']):
 b=a[a.status=='feasible']
 rows.append(dict(goal=g,pooling=p,mode=m,total=len(a),feasible=len(b),already_target=(a.status=='already_target').sum(),infeasible=(a.status=='infeasible').sum(),invalid=a.status.str.startswith('invalid').sum(),mean_block_edit=b.block_edits.mean(),mean_fine_edit=b.fine_edits.mean(),all_on_contour=b.all_on_contour.sum(),mean_contour_fraction=b.contour_fraction.mean(),witness_intact=b.witness_intact.sum(),global_descriptor_delta_expected=(b.descriptor_delta==(-1 if g=='release' else 1)).sum(),fine_checks=b.random_ok.sum(),ph_checks=b.fixed_support_ph_ok.sum()))
r=pd.DataFrame(rows);r.to_csv('summary21.csv',index=False);print(r.round(4).to_string(index=False));print('Totals',d.status.value_counts().to_dict(),'checks',d.random_ok.sum(),d.fixed_support_ph_ok.sum());print(d.groupby(['n','pooling','mode']).status.value_counts().to_string())
