"""Reproduce algebraic diagnostics quoted in the revised article, from published summary statistics."""
from scipy.stats import f, t
from pathlib import Path
import pandas as pd
import math
rows=[]
for sex,r,avg,n in [('Men',.32,.88,1439),('Women',.27,.85,335)]:
 for orientation,targets,k in [('Faces',15,n),('Respondents',n,15)]:
  F=(1+(k-1)*r)/(1-r); a,b=targets-1,(targets-1)*(k-1)
  L=F/f.ppf(.975,a,b); U=F/f.ppf(.025,a,b)
  rows.append({'group':sex,'orientation':orientation,'ICC_C1':r,'targets':targets,'measurements':k,'lower':(L-1)/(L+k-1),'upper':(U-1)/(U+k-1),'aggregate_predicted':k*r/(1+(k-1)*r),'aggregate_published':avg})
p=Path(__file__).parent
pd.DataFrame(rows).to_csv(p/'icc_orientation_diagnostic.csv',index=False)
rho=.19;r=.7;v=.12;q=1-r*r*(1-v);r2=q*rho/(1-rho+q*rho)
a,b=.394,.315;se=math.sqrt(a*(1-a)/335+b*(1-b)/1439)
pd.DataFrame([{'external_restriction_drop':1-r2/rho,'t27_p_two_sided':2*t.sf(1.92,27),'acceptance_difference':a-b,'approx_conservative_lower':a-b-1.96*se,'approx_conservative_upper':a-b+1.96*se,'own_consensus_ratio_women':math.log(1.697)/(math.log(2.565)-math.log(1.697)),'own_consensus_ratio_men':math.log(1.849)/(math.log(3.580)-math.log(1.849))}]).to_csv(p/'summary_diagnostics.csv',index=False)
