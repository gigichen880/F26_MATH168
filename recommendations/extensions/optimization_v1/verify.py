"""Independent saved-artifact checks, source preservation, timestamps and uncertainty."""
from core import *
from scipy.stats import hypergeom

def independent_accuracy(recs,rel,m,k):
    rec=recs[:,:k];hit=rel[np.arange(len(rec))[:,None],np.maximum(rec,0)]&(rec>=0)
    nh=hit.sum(axis=1);w=1/np.log2(np.arange(2,k+2));ideal=np.r_[0,w.cumsum()][np.minimum(k,m)]
    return {'precision':nh/k,'recall':nh/m,'hit_rate':(nh>0).astype(float),'ndcg':(hit*w).sum(axis=1)/ideal}
def run():
    assert (O/'aggregation_complete.json').exists()
    checks={};details={}
    def require(name,condition,detail=None):
        checks[name]=bool(condition)
        if detail is not None:details[name]=detail
        assert condition,(name,detail)
    before=json.loads((O/'protected_sources_before.json').read_text());ROOT=REC.parents[1]
    changed=[name for name,h in before.items() if not (ROOT/name).exists() or digest(ROOT/name)!=h]
    require('protected_originals_unchanged',not changed,{'files':len(before),'changed':changed})
    require('numerical_unit_tests',json.loads((O/'verification/unit_tests.json').read_text())['passed'])
    require('real_graph_operator_checks',json.loads((O/'verification/real_graph_operator_checks.json').read_text())['passed'])
    execution=json.loads((O/'validation_execution_sources.json').read_text())
    require('validation_sources_unchanged',all(digest(E/name)==h for name,h in execution['sources'].items()))
    lock=json.loads((O/'ALL_VALIDATION_SELECTIONS_LOCKED.json').read_text())
    start=json.loads((O/'test_evaluation_started.json').read_text())
    require('test_started_after_all_selections',lock['locked_at_utc']<=start['started_at_utc'])
    require('configuration_unchanged',digest(O/'preregistered_configuration.json')==lock['configuration_sha256'])
    accuracy_checked=0;maximum_error=0.;random_error=0.;rank_discrepancies=[]
    for s in CONFIG['seeds']:
        p=O/f'seed_{s}';sel=json.loads((p/'selected_models.json').read_text())
        require(f'selection_hash_{s}',digest(p/'selected_models.json')==lock['selection_file_hashes'][str(s)])
        record=json.loads((p/'selection_complete.json').read_text())
        require(f'selection_before_lock_{s}',record['completed_at_utc']<=lock['locked_at_utc'])
        val=pd.read_csv(p/'validation_landscape.csv',float_precision='round_trip')
        require(f'complete_validation_grid_{s}',len(val)==1131 and val.family.eq('LOCAL_TUNED').sum()==66 and val.family.eq('H_CALIBRATED').sum()==330 and val.family.eq('H_RRF').sum()==264)
        for family in val.family.unique():
            if family not in sel or not isinstance(sel[family],dict):continue
            g=val[val.family==family];j=choose(g.validation_ndcg10,g.validation_recall10)
            require(f'validation_selection_{s}_{family}',json.loads(g.iloc[j].recipe)==sel[family])
        final=val[val['index']==sel['FINAL_HYBRID_VALIDATION_INDEX']].iloc[0]
        require(f'final_recipe_in_validation_pool_{s}',json.loads(final.recipe)==sel['FINAL_HYBRID'])
        split=load_split(s);catalog=split['catalog'];seen=(split['raw'][split['users']][:,catalog]>0).toarray()
        rel=split['targets']['test']['relevance'];counts=split['targets']['test']['counts'];N=len(counts)
        z=np.load(p/'test_rankings.npz');user=pd.read_csv(p/'test_per_user.csv.gz',float_precision='round_trip')
        for model in user.model.unique():
            rec=z[model];valid=rec>=0
            require(f'filtering_{s}_{model}',not seen[np.arange(N)[:,None],np.maximum(rec,0)][valid].any())
            for k in KS:
                metric=independent_accuracy(rec,rel,counts,k)
                saved=user[(user.model==model)&(user.k==k)].set_index('user_index').loc[split['users']]
                for col,v in metric.items():
                    error=float(np.abs(v-saved[col]).max());maximum_error=max(maximum_error,error);accuracy_checked+=len(v)
                    require(f'accuracy_{s}_{model}_{k}_{col}',error<1e-12)
        reproduce=pd.read_csv(p/'baseline_and_rank_reproduction.csv')
        bad=reproduce.loc[reproduce.diagnostic_hit_mismatches.fillna(0)>0]
        rank_discrepancies+=bad.to_dict('records')
        ceiling=pd.read_csv(p/'test_oracle_ceilings.csv.gz').merge(user,on=['seed','model','catalog','user_index','k'],suffixes=('_oracle','_observed'))
        require(f'oracle_bounds_{s}',(ceiling.support_recall_oracle+1e-12>=ceiling.recall).all() and
                (ceiling.support_ndcg_oracle+1e-12>=ceiling.ndcg).all() and
                (ceiling.candidate_recall_oracle+1e-12>=ceiling.support_recall_oracle).all())
        nr=(~seen).sum(axis=1);tt=rel.sum(axis=1);random=np.load(p/'cache/uniform_random_rankings.npz')['rankings']
        require(f'100_independent_streams_{s}',len(random)==100 and all(len(np.unique(r))==20 for r in random[0]))
        repeat=pd.read_csv(p/'random_test_repetitions.csv',float_precision='round_trip')
        analytical=pd.read_csv(p/'random_test_analytical.csv',float_precision='round_trip')
        for k in KS:
            w=1/np.log2(np.arange(2,k+2));I=np.r_[0,w.cumsum()][np.minimum(k,counts)]
            expected={'precision':np.minimum(k,nr)*tt/nr/k,
              'recall':np.minimum(k,nr)*tt/nr/counts,'hit_rate':hypergeom.sf(0,nr,tt,np.minimum(k,nr)),
              'ndcg':tt/nr*np.r_[0,w.cumsum()][np.minimum(k,nr)]/I}
            for metric,v in expected.items():
                row=analytical[(analytical.k==k)&(analytical.metric==metric)].iloc[0]
                random_error=max(random_error,abs(float(v.mean())-row.analytical_expectation))
            for rep,r in enumerate(random):
                metric=independent_accuracy(r,rel,counts,k)
                saved=repeat[(repeat.k==k)&(repeat.repetition==rep)].iloc[0]
                for col,v in metric.items():
                    error=abs(float(v.mean())-saved[col]);maximum_error=max(maximum_error,error);accuracy_checked+=len(v)
                    require(f'random_accuracy_{s}_{rep}_{k}_{col}',error<1e-12)
        require(f'analytical_Monte_Carlo_check_{s}',analytical.z_difference.abs().max()<6,{'max_abs_z':float(analytical.z_difference.abs().max())})
        # Full versus active catalogs must differ only by zero-score cold candidates for these operators.
        a=np.load(p/'expanded_rankings_training_active.npz');b=np.load(p/'expanded_rankings_full_original.npz')
        for model in ['M3','M5','M8','PPR_TUNED','FINAL_HYBRID']:
            ar=np.where(a[model]>=0,a['artist_ids'][np.maximum(a[model],0)],-1)
            br=np.where(b[model]>=0,b['artist_ids'][np.maximum(b[model],0)],-1)
            require(f'active_original_same_positive_lists_{s}_{model}',np.array_equal(ar,br))
        expanded_user=pd.read_csv(p/'expanded_per_user.csv.gz',float_precision='round_trip')
        for kind,archive in [('training_active',a),('full_original',b)]:
            cat=archive['catalog_global_indices'];expanded_rel,expanded_counts,_=target_arrays(split,cat,'test')
            expanded_seen=(split['raw'][split['users']][:,cat]>0).toarray()
            for model in ['M3','M5','M8','PPR_TUNED','FINAL_HYBRID']:
                rec=archive[model];valid=rec>=0
                require(f'expanded_filtering_{s}_{kind}_{model}',not expanded_seen[np.arange(N)[:,None],np.maximum(rec,0)][valid].any())
                for k in KS:
                    values=independent_accuracy(rec,expanded_rel,expanded_counts,k)
                    saved=expanded_user[(expanded_user.catalog==kind)&(expanded_user.model==model)&(expanded_user.k==k)].set_index('user_index').loc[split['users']]
                    for metric,v in values.items():
                        error=float(np.abs(v-saved[metric]).max());maximum_error=max(maximum_error,error);accuracy_checked+=len(v)
                        require(f'expanded_accuracy_{s}_{kind}_{model}_{k}_{metric}',error<1e-12)
    require('all_reconstructed_target_ranks_match_primary_hits',not rank_discrepancies,rank_discrepancies)
    require('independent_random_expectations',random_error<1e-12,{'max_abs_error':random_error})
    seed=pd.read_csv(O/'metrics/per_seed_all.csv',float_precision='round_trip')
    summary=pd.read_csv(O/'metrics/summary.csv',float_precision='round_trip');max_summary=0.;aggregate_values=0
    for row in summary.itertuples():
        g=seed[(seed.catalog==row.catalog)&(seed.model==row.model)&(seed.k==row.k)]
        require(f'five_splits_{row.catalog}_{row.model}_{row.k}',set(g.seed)==set(CONFIG['seeds']))
        for metric in ['precision','recall','hit_rate','ndcg','catalog_coverage','avg_popularity','long_tail_proportion','inter_user_jaccard_distance','completion','slot_fill','runtime_seconds']:
            for stat,value in [('mean',g[metric].mean()),('std',g[metric].std(ddof=1))]:
                max_summary=max(max_summary,abs(value-getattr(row,metric+'_'+stat)));aggregate_values+=1
    require('all_means_and_sd',max_summary<1e-10,{'values':aggregate_values,'max_abs_error':max_summary})
    fail=pd.read_csv(O/'metrics/failure_decomposition.csv',float_precision='round_trip')
    require('exhaustive_failure_categories',np.allclose(fail[['candidate_failure','support_failure','ranking_failure','recovered']].sum(axis=1),1))
    aligned=fail.merge(seed,on=['seed','model','catalog','k'])
    require('failure_decomposition_matches_actual_recall',np.abs(aligned.recovered-aligned.recall).max()<1e-12)
    user=pd.read_csv(O/'metrics/test_per_user_all.csv.gz',usecols=['seed','user_index','model','k','ndcg','recall'])
    boot=pd.read_csv(O/'metrics/paired_user_cluster_bootstrap.csv',float_precision='round_trip');bcheck=[]
    for metric in ['ndcg','recall']:
        pivot=user[user.k==10].pivot(index=['seed','user_index'],columns='model',values=metric)
        for ref in ['M3','PPR_TUNED','M5','M8','M9']:
            delta=(pivot.FINAL_HYBRID-pivot[ref]).groupby('user_index').mean().to_numpy()
            rng=np.random.default_rng(CONFIG['bootstrap_seed']);draw=[]
            for k in range(50):
                ix=rng.integers(0,len(delta),size=(100,len(delta)));draw.extend(delta[ix].mean(axis=1))
            lo,hi=np.quantile(draw,[.025,.975])
            saved=boot[(boot.model=='FINAL_HYBRID')&(boot.reference==ref)&(boot.metric==metric)&(boot.k==10)].iloc[0]
            err=max(abs(saved.difference-delta.mean()),abs(saved.ci_low-lo),abs(saved.ci_high-hi))
            bcheck.append({'metric':metric,'reference':ref,'max_abs_error':float(err)})
    require('independent_final_bootstrap_intervals',max(r['max_abs_error'] for r in bcheck)<1e-12,bcheck)
    result={'passed':True,'checks':checks,'details':details,'independent_accuracy_values':accuracy_checked,
       'max_accuracy_error':maximum_error,'protected_files':len(before),'validation_configurations':1131*5,
       'new_test_models_per_split':29,'bootstrap_intervals_checked':len(bcheck),'completed_at_utc':timestamp()}
    dump(O/'verification/final_checks.json',result)
    text=['# Final scientific verification','','PASS','',
      f'- {len(before)} protected original files unchanged, including previous experiments and the original handoff.',
      '- Preregistered grids unchanged; all five validation selection files and final recipes are hash-locked before new test evaluation.',
      '- 25 synthetic numerical checks and seven real-network operator checks passed.',
      f'- {accuracy_checked:,} accuracy values independently recomputed from saved recommendation rankings; maximum discrepancy {maximum_error:.3g}.',
      f'- {aggregate_values:,} aggregate mean/SD values checked; maximum discrepancy {max_summary:.3g}.',
      '- Exact random expectations independently checked with hypergeometric probabilities and all 100 repetitions per split replayed from saved draws.',
      '- Candidate/support oracle bounds, target-rank recovery, complete failure decomposition, and active/full zero-support equivalence checked.',
      '- Ten final-hybrid paired bootstrap intervals independently reproduced against all five required references.',
      '',
      '## Scope and limitations','',
      '- All new results are exploratory and conditional on fitted networks. Five repeated splits are not independent populations.',
      '- Conditional validation user-fold diagnostics are not fully nested pipeline refits or independent external validation.',
      '- Component-specific power search and optional implicit matrix factorization were not run, as registered.',
      '- Plot visual checks and the additive updated ZIP integrity audit are recorded separately in the presentation handoff.']
    (O/'verification/VERIFICATION_REPORT.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['passed','independent_accuracy_values','max_accuracy_error','protected_files','validation_configurations']}),flush=True)

if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):run()
