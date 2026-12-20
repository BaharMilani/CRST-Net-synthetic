import numpy as np,pandas as pd
# analytic illustrative populations, not observations about children
m0=np.array([.2,.8]);m1=m0.copy();p0=np.array([.8,.2]);p1=np.array([.1,.9]);t=np.array([.5,.5])
crude=p1@m1-p0@m0;standard=t@(m1-m0);assert np.isclose(crude,.42) and np.isclose(standard,0)
l=t@ (np.array([0,.8])-m0);u=t@(np.array([1,.8])-m0);assert np.isclose(l,-.1) and np.isclose(u,.4)
pd.DataFrame([dict(example='confounding_only',crude=crude,standardized=standard,lower=standard,upper=standard),dict(example='empty_group1_low_stratum',crude=np.nan,standardized=np.nan,lower=l,upper=u)]).to_csv('analytic_examples18.csv',index=False)
