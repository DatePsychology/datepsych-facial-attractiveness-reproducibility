import pathlib, pandas as pd,numpy as np
P=pathlib.Path(__file__).parent
def summary(fn,keys,cols,output,qs=(.05,.95)):
 x=pd.read_csv(P/fn);rows=[]
 for k,g in x.groupby(keys):
  k=k if isinstance(k,tuple) else (k,)
  for c in cols:rows.append([*k,c,len(g),g[c].median(),g[c].quantile(qs[0]),g[c].quantile(qs[1])])
 pd.DataFrame(rows,columns=[*keys,'metric','draws','median','lower','upper']).to_csv(P/output,index=False)
summary('external_restriction.csv',['dataset','proxy_reference_r'],['drop_A','drop_C','restricted_A','restricted_C'],'external_summary.csv')
summary('tail_model_draws.csv',['dataset','model'],['tail_rate','agreement','face_sd','face_max'],'tail_model_summary.csv')
summary('tail_conditional_bootstrap.csv',['dataset'],['tail_rate'],'tail_bootstrap_summary.csv',(.025,.975))
summary('kramer_bootstrap.csv',['mode'],['shared','rater','interaction','residual','private_share','rank_private_share'],'kramer_bootstrap_summary.csv',(.025,.975))
summary('roth_null_draws.csv',['sex','model'],['delta_auc','delta_brier','precision_contrast','beta_own','beta_consensus'],'roth_null_summary.csv')
summary('roth_disjoint_null.csv',['sex','actor_sd'],['observed_auc','null_auc','observed_brier','null_brier'],'roth_disjoint_summary.csv')
x=pd.read_csv(P/'roth_null_draws.csv');rows=[]
for s,g in x.groupby('sex'):
 o=g[g.model=='observed'].iloc[0]
 for model,a in g[g.model!='observed'].groupby('model'):
  for k in ['delta_auc','delta_brier','precision_contrast']:rows.append([s,model,k,o[k],len(a),int((a[k]>=o[k]).sum()),(1+(a[k]>=o[k]).sum())/(len(a)+1)])
pd.DataFrame(rows,columns='sex model metric observed draws at_least_observed smoothed_fraction'.split()).to_csv(P/'roth_null_exceedance.csv',index=False)
x=pd.read_csv(P/'roth_disjoint_null.csv');rows=[]
for (s,a),g in x.groupby(['sex','actor_sd']):rows.append([s,a,len(g),(g.null_auc>=g.observed_auc).mean(),(g.null_brier>=g.observed_brier).mean(),(g.events==(3 if s=='F' else 4)).mean()])
pd.DataFrame(rows,columns='sex actor_sd draws fraction_null_ge_observed_auc fraction_null_ge_observed_brier fraction_all_events'.split()).to_csv(P/'roth_disjoint_exceedance.csv',index=False)
x=pd.read_csv(P/'roth_margin_draws.csv');g=x.groupby(['sex','chain','draw'])[['statistic','observed']].sum().reset_index();rows=[]
for s,a in g.groupby('sex'):
 o=a.observed.iloc[0];rows.append([s,o,a.statistic.mean(),a.statistic.quantile(.025),a.statistic.quantile(.975),len(a),int((a.statistic>=o).sum()),(1+(a.statistic>=o).sum())/(len(a)+1)])
pd.DataFrame(rows,columns='sex observed null_mean lower upper draws at_least_observed smoothed_fraction'.split()).to_csv(P/'roth_margin_summary.csv',index=False)
