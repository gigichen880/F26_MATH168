"""Summaries, exact failure decomposition and paired user-cluster uncertainty."""
from core import *

def bootstraps(user):
    original=['M1','M2','M3','M4','M5','M6','M7','M8','M9','CF','CS','FS']
    methods=[x for x in user.model.unique() if x not in original]
    refs=['M3','PPR_TUNED','M5','M8','M9'];differences=[];meta=[]
    for k in KS:
        for metric in ['precision','recall','hit_rate','ndcg']:
            pivot=user[user.k==k].groupby(['user_index','model'])[metric].mean().unstack('model')
            for model in methods:
                for reference in refs:
                    if model==reference:continue
                    x=(pivot[model]-pivot[reference]).to_numpy()
                    differences.append(x)
                    delta=user[(user.k==k)&user.model.isin([model,reference])].pivot(index=['seed','user_index'],columns='model',values=metric)
                    splitmean=(delta[model]-delta[reference]).groupby('seed').mean()
                    base=float(pivot[reference].mean())
                    meta.append({'catalog':'common','model':model,'reference':reference,'metric':metric,'k':k,'difference':float(x.mean()),
                      'relative_improvement':float(x.mean()/base) if base else np.nan,'positive_splits':int((splitmean>0).sum()),'users':len(x),'replicates':5000})
    X=np.array(differences).T;N=len(X)
    rng=np.random.default_rng(CONFIG['bootstrap_seed']);counts=np.zeros((5000,N),np.int16)
    for b in range(5000):counts[b]=np.bincount(rng.integers(0,N,size=N),minlength=N)
    # One common set of cluster draws; matrix multiplication preserves all paired contrasts.
    draw=counts.astype(float)@X/N;lo,hi=np.quantile(draw,[.025,.975],axis=0)
    for i,row in enumerate(meta):row['ci_low']=float(lo[i]);row['ci_high']=float(hi[i])
    return pd.DataFrame(meta)

def aggregate():
    assert (O/'all_tests_complete.json').exists()
    metrics=O/'metrics';metrics.mkdir(exist_ok=True)
    per=pd.concat([pd.read_csv(O/f'seed_{s}/test_per_user.csv.gz') for s in CONFIG['seeds']],ignore_index=True)
    seed=pd.concat([pd.read_csv(O/f'seed_{s}/test_per_seed.csv') for s in CONFIG['seeds']],ignore_index=True)
    expanded=pd.concat([pd.read_csv(O/f'seed_{s}/expanded_per_seed.csv') for s in CONFIG['seeds']],ignore_index=True)
    xuser=pd.concat([pd.read_csv(O/f'seed_{s}/expanded_per_user.csv.gz') for s in CONFIG['seeds']],ignore_index=True)
    per.to_csv(metrics/'test_per_user_all.csv.gz',index=False,float_format='%.17g')
    pd.concat([seed,expanded],ignore_index=True).to_csv(metrics/'per_seed_all.csv',index=False,float_format='%.17g')
    columns=['precision','recall','hit_rate','ndcg','catalog_coverage','avg_popularity','long_tail_proportion','inter_user_jaccard_distance','completion','slot_fill','runtime_seconds']
    summary=pd.concat([seed,expanded],ignore_index=True).groupby(['catalog','model','k'])[columns].agg(['mean','std'])
    summary.columns=['_'.join(x) for x in summary.columns]
    summary.reset_index().to_csv(metrics/'summary.csv',index=False,float_format='%.17g')
    main=['M1','M2','M3','M4','M8','FINAL_HYBRID']
    summary.reset_index().query("catalog=='common' and k==10").loc[lambda d:d.model.isin(main)].to_csv(metrics/'presentation_main_k10.csv',index=False,float_format='%.17g')
    ranks=pd.concat([pd.read_csv(O/f'seed_{s}/test_target_ranks.csv.gz') for s in CONFIG['seeds']],ignore_index=True)
    xranks=pd.concat([pd.read_csv(O/f'seed_{s}/expanded_target_ranks.csv.gz') for s in CONFIG['seeds']],ignore_index=True)
    allrank=pd.concat([ranks,xranks],ignore_index=True);recovery=[];failures=[]
    for k in KS:
        allrank['recovered']=allrank['rank'].le(k)
        recovery.append(allrank.groupby(['seed','catalog','model','popularity_group'],as_index=False).agg(targets=('artistID','size'),recovered=('recovered','sum'),target_recovery=('recovered','mean'),eligibility=('candidate_eligible','mean'),support=('positive_support','mean')).assign(k=k))
        z=allrank.assign(candidate_failure=~allrank.candidate_eligible,
             support_failure=allrank.candidate_eligible&~allrank.positive_support,
             ranking_failure=allrank.positive_support&allrank['rank'].gt(k),recovered=allrank['rank'].le(k))
        # Average per-user fractions first, so recovered share matches macro Recall@K.
        g=z.groupby(['seed','catalog','model','user_index'])[['candidate_failure','support_failure','ranking_failure','recovered']].mean()
        failures.append(g.groupby(['seed','catalog','model']).mean().reset_index().assign(k=k))
    pd.concat(recovery,ignore_index=True).to_csv(metrics/'target_popularity_recovery.csv',index=False,float_format='%.17g')
    pd.concat(failures,ignore_index=True).to_csv(metrics/'failure_decomposition.csv',index=False,float_format='%.17g')
    quant=allrank[allrank.positive_support].groupby(['seed','catalog','model'])['rank'].quantile([.1,.25,.5,.75,.9,.95,.99]).unstack().reset_index()
    quant.to_csv(metrics/'positive_target_rank_quantiles.csv',index=False,float_format='%.17g')
    bins=pd.cut(allrank['rank'],[0,5,10,20,50,100,np.inf],labels=['1–5','6–10','11–20','21–50','51–100','101+'])
    allrank['rank_bin']=bins.astype('object')
    allrank.loc[~allrank.candidate_eligible,'rank_bin']='ineligible'
    allrank.loc[allrank.candidate_eligible&~allrank.positive_support,'rank_bin']='no positive score'
    allrank.groupby(['seed','catalog','model','rank_bin']).size().rename('targets').reset_index().to_csv(metrics/'target_rank_bins.csv',index=False)
    ceilings=pd.concat([pd.read_csv(O/f'seed_{s}/{prefix}oracle_ceilings.csv.gz') for s in CONFIG['seeds'] for prefix in ['test_','expanded_']],ignore_index=True)
    ceilings.groupby(['seed','catalog','model','k'],as_index=False).agg(candidate_recall_oracle=('candidate_recall_oracle','mean'),
      candidate_ndcg_oracle=('candidate_ndcg_oracle','mean'),support_recall_oracle=('support_recall_oracle','mean'),support_ndcg_oracle=('support_ndcg_oracle','mean'),
      targets=('targets','sum'),eligible_targets=('eligible_targets','sum'),supported_targets=('supported_targets','sum')).to_csv(metrics/'oracle_ceilings_per_seed.csv',index=False,float_format='%.17g')
    for col in ['friend_group','preference_concentration']:
        per.groupby(['seed','model','k',col],as_index=False).agg(ndcg=('ndcg','mean'),recall=('recall','mean'),users=('user_index','nunique'),
          avg_popularity=('avg_popularity','mean')).to_csv(metrics/f'{col}_performance.csv',index=False,float_format='%.17g')
    bootstraps(per).to_csv(metrics/'paired_user_cluster_bootstrap.csv',index=False,float_format='%.17g')
    landscapes=pd.concat([pd.read_csv(O/f'seed_{s}/validation_landscape.csv') for s in CONFIG['seeds']],ignore_index=True)
    landscapes.to_csv(metrics/'complete_validation_landscape.csv',index=False,float_format='%.17g')
    pd.concat([pd.read_csv(O/f'seed_{s}/conditional_validation_user_folds.csv') for s in CONFIG['seeds']],ignore_index=True).to_csv(metrics/'conditional_validation_user_folds.csv',index=False,float_format='%.17g')
    random=pd.concat([pd.read_csv(O/f'seed_{s}/random_{stage}_analytical.csv') for s in CONFIG['seeds'] for stage in ['validation','test']],ignore_index=True)
    random.to_csv(metrics/'random_analytical_and_monte_carlo.csv',index=False,float_format='%.17g')
    pd.concat([pd.read_csv(O/f'seed_{s}/random_test_repetitions.csv') for s in CONFIG['seeds']],ignore_index=True).to_csv(metrics/'random_test_repetitions.csv',index=False,float_format='%.17g')
    improvements=[]
    means=seed.groupby(['model','k'])[['precision','recall','hit_rate','ndcg']].mean()
    for (model,k),row in means.iterrows():
        for metric in ['precision','recall','hit_rate','ndcg']:
            chance=random[(random.stage=='test')&(random.k==k)&(random.metric==metric)].analytical_expectation.mean()
            improvements.append({'model':model,'k':k,'metric':metric,'test_mean':row[metric],'analytical_uniform_random_mean':chance,
               'absolute_improvement':row[metric]-chance,'relative_improvement':row[metric]/chance-1,'ratio_to_random':row[metric]/chance})
    pd.DataFrame(improvements).to_csv(metrics/'all_models_vs_exact_random.csv',index=False,float_format='%.17g')
    pd.concat([pd.read_csv(O/f'seed_{s}/component_union_oracles.csv.gz') for s in CONFIG['seeds']],ignore_index=True).groupby(['seed','component_list_length','final_budget_k'],as_index=False).agg(union_oracle_recall=('union_oracle_recall','mean'),union_oracle_ndcg=('union_oracle_ndcg','mean')).to_csv(metrics/'component_union_oracles.csv',index=False,float_format='%.17g')
    dump(O/'aggregation_complete.json',{'completed_at_utc':timestamp(),'common_per_user_rows':len(per),'model_configurations':seed.model.nunique(),'all_results_exploratory':True})
    print('Aggregation complete:',seed.model.nunique(),'common configurations',flush=True)

if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):aggregate()
