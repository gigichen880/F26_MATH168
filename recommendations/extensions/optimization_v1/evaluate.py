"""New test evaluation is impossible until all five validation selections are locked."""
from time import perf_counter
import gc
from core import *
from analysis_support import evaluate,target_ranks,random_baseline,oracle

ORIGINALS=['M1','M2','M3','M4','M5','M6','M7','M8','M9','CF','CS','FS']
SELECTED=['PPR_TUNED','LOCAL_TUNED','DEGREE_TUNED','COSINE_TUNED','SEMANTIC_TUNED','SOCIAL_TUNED','SPECTRAL_TUNED',
 'H_RESELECTED_BASE','H_CALIBRATED','H_RRF','H_COLLAB_ONLY','H_SEMANTIC_ONLY','H_SOCIAL_ONLY','H_NETWORK','H_NETWORK_SOCIAL','H_SPECTRAL_BLEND','FINAL_HYBRID']
def old_recipe(seed,name):
    if name not in ['CF','CS','FS']:return {'type':'base','name':name}
    d=pd.read_csv(OLD/'outputs/run_h1/metrics/selected_weights.csv')
    w=d[(d.seed==seed)&(d.model==name)][['alpha','beta','gamma']].iloc[0].to_numpy()
    return {'type':'hybrid','components':[{'type':'base','name':m} for m in ['M5','M6','M7']],
            'fusion':'score','power':1,'weights':w.tolist()}

def union_oracles(factory,stage):
    rel,m,_=factory.target(stage)
    ranks=[topk(factory.score({'type':'base','name':name}),factory.ids,100) for name in ['M5','M6','M7']]
    rows=[]
    for length in [20,50,100]:
        available=np.zeros(len(m),int)
        for u in range(len(m)):
            union=np.unique(np.concatenate([r[u,:length] for r in ranks]));union=union[union>=0]
            available[u]=rel[u,union].sum()
        for k in KS:
            recall,ndcg=oracle(available,m,k)
            for u in range(len(m)):rows.append((factory.seed,stage,length,k,int(factory.users[u]),int(m[u]),int(available[u]),float(recall[u]),float(ndcg[u])))
    return pd.DataFrame(rows,columns=['seed','stage','component_list_length','final_budget_k','user_index','original_targets','targets_in_union','union_oracle_recall','union_oracle_ndcg'])

def evaluate_seed(seed):
    folder=O/f'seed_{seed}'
    if (folder/'test_complete.json').exists():
        print('Reusing completed test seed',seed,flush=True);return
    selected=json.loads((folder/'selected_models.json').read_text())
    f=Factory(seed);users=[];seeds=[];ranks=[];ceilings=[];rankings={};reproduction=[]
    saved=np.load(OLD/f'outputs/run_h1/seed_{seed}/recommendations/top20_local.npz')
    original_metrics=pd.read_csv(OLD/'outputs/run_h1/metrics/per_seed_all.csv')
    for name in ORIGINALS+SELECTED:
        recipe=old_recipe(seed,name) if name in ORIGINALS else selected[name]
        begin=perf_counter();score=f.score(recipe);recs=topk(score,f.ids,20);elapsed=perf_counter()-begin
        if name in ORIGINALS:
            exact=np.array_equal(recs,saved[name])
            # Preserve authoritative historical lists even in a numeric near-tie.
            mismatch=int((recs!=saved[name]).sum())
            reproduction.append({'seed':seed,'model':name,'reconstructed_slots_equal':exact,'mismatching_slots':mismatch})
            recs=saved[name]
        pu,ps=evaluate(score,recs,f,'test',name,elapsed)
        if name in ORIGINALS:
            ref=original_metrics[(original_metrics.seed==seed)&(original_metrics.model==name)&(original_metrics.stage=='test')].sort_values('k')
            fields=['precision','recall','hit_rate','ndcg','catalog_coverage','avg_popularity','long_tail_proportion','inter_user_jaccard_distance','completion','slot_fill']
            err=float(np.nanmax(np.abs(ref[fields].to_numpy()-ps.sort_values('k')[fields].to_numpy())))
            assert err<1e-10,(seed,name,err)
            reproduction[-1]['max_metric_error']=err
        rr,cc=target_ranks(score,f,'test',name)
        # A diagnostic score reconstruction must not silently disagree with its saved primary accuracy.
        hit=rr.assign(hit=rr['rank'].le(10)).groupby('user_index').hit.sum().reindex(f.users).to_numpy()
        actual=pu[pu.k==10].hits.to_numpy()
        reproduction.append({'seed':seed,'model':name,'rank_diagnostics_match_authoritative_hits':bool(np.array_equal(hit,actual)),
                             'diagnostic_hit_mismatches':int((hit!=actual).sum())})
        users.append(pu);seeds.append(ps);ranks.append(rr);ceilings.append(cc);rankings[name]=recs
        print(f'Seed {seed}: evaluated {name}, test NDCG@10 {ps.loc[ps.k==10,"ndcg"].iloc[0]:.6f}',flush=True)
        del score
    pd.concat(users,ignore_index=True).to_csv(folder/'test_per_user.csv.gz',index=False,float_format='%.17g')
    pd.concat(seeds,ignore_index=True).to_csv(folder/'test_per_seed.csv',index=False,float_format='%.17g')
    pd.concat(ranks,ignore_index=True).to_csv(folder/'test_target_ranks.csv.gz',index=False,float_format='%.17g')
    pd.concat(ceilings,ignore_index=True).to_csv(folder/'test_oracle_ceilings.csv.gz',index=False,float_format='%.17g')
    np.savez_compressed(folder/'test_rankings.npz',**rankings,user_indices=f.users,catalog_global_indices=f.catalog,artist_ids=f.ids)
    pd.DataFrame(reproduction).to_csv(folder/'baseline_and_rank_reproduction.csv',index=False)
    union_oracles(f,'test').to_csv(folder/'component_union_oracles.csv.gz',index=False,float_format='%.17g')
    random_baseline(f,'test')
    del users,seeds,ranks,ceilings,rankings,f;gc.collect()
    expanded_users=[];expanded_seeds=[];expanded_ranks=[];expanded_ceilings=[]
    for catalog in ['training_active','full_original']:
        f=Factory(seed,catalog);expanded_lists={}
        for name in ['M3','M5','M8','PPR_TUNED','FINAL_HYBRID']:
            recipe=old_recipe(seed,name) if name in ORIGINALS else selected[name]
            begin=perf_counter();score=f.score(recipe);rec=topk(score,f.ids);elapsed=perf_counter()-begin
            pu,ps=evaluate(score,rec,f,'test',name,elapsed);rr,cc=target_ranks(score,f,'test',name)
            expanded_users.append(pu);expanded_seeds.append(ps);expanded_ranks.append(rr);expanded_ceilings.append(cc)
            expanded_lists[name]=rec
            print(f'Seed {seed}: transferred {name} to {catalog}',flush=True)
            del score
        np.savez_compressed(folder/f'expanded_rankings_{catalog}.npz',**expanded_lists,user_indices=f.users,
                            catalog_global_indices=f.catalog,artist_ids=f.ids)
        del f,expanded_lists;gc.collect()
    pd.concat(expanded_users,ignore_index=True).to_csv(folder/'expanded_per_user.csv.gz',index=False,float_format='%.17g')
    pd.concat(expanded_seeds,ignore_index=True).to_csv(folder/'expanded_per_seed.csv',index=False,float_format='%.17g')
    pd.concat(expanded_ranks,ignore_index=True).to_csv(folder/'expanded_target_ranks.csv.gz',index=False,float_format='%.17g')
    pd.concat(expanded_ceilings,ignore_index=True).to_csv(folder/'expanded_oracle_ceilings.csv.gz',index=False,float_format='%.17g')
    dump(folder/'test_complete.json',{'completed_at_utc':timestamp(),'common_models':len(ORIGINALS)+len(SELECTED),
      'expanded_catalogs':['training_active','full_original'],'test_used_for_selection':False})

def run():
    lock=O/'ALL_VALIDATION_SELECTIONS_LOCKED.json'
    assert lock.exists(),'New tests blocked until all validation selections are committed'
    locked=json.loads(lock.read_text());assert digest(O/'preregistered_configuration.json')==locked['configuration_sha256']
    for s in CONFIG['seeds']:
        assert digest(O/f'seed_{s}/selected_models.json')==locked['selection_file_hashes'][str(s)]
    dump(O/'test_evaluation_started.json',{'started_at_utc':timestamp(),'validation_lock_sha256':digest(lock),
         'core_source_sha256':digest(E/'core.py'),'parameters_locked_before_test':True})
    for s in CONFIG['seeds']:evaluate_seed(s)
    dump(O/'all_tests_complete.json',{'completed_at_utc':timestamp(),'seeds':CONFIG['seeds'],'exploratory':True})

if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):run()
