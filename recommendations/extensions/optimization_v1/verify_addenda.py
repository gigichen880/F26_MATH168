"""Focused checks of additional interpretation, compact tables and figure inputs."""
from core import *
def run():
    checks={};details={}
    def check(name,condition):checks[name]=bool(condition);assert condition,name
    supports=[];stage=pd.read_csv(O/'reports/stagewise_incremental_effects_per_seed.csv',float_precision='round_trip')
    hist=pd.read_csv(O/'figure_source_data/recommended_degree_histogram.csv')
    perseed=pd.read_csv(O/'metrics/per_seed_all.csv',float_precision='round_trip')
    for seed in CONFIG['seeds']:
        d=pd.read_csv(O/f'seed_{seed}/test_target_ranks.csv.gz',usecols=['model','user_index','artistID','positive_support'])
        p=d[d.model.isin(['M5','DEGREE_TUNED'])].pivot(index=['user_index','artistID'],columns='model',values='positive_support')
        check(f'degree_reweighting_preserves_target_support_{seed}',(p.M5==p.DEGREE_TUNED).all());supports.append(len(p))
        selections=json.loads((O/f'seed_{seed}/selected_models.json').read_text())
        for row in stage[stage.seed==seed].itertuples():
            if row.after=='H_SPECTRAL_BLEND':
                check(f'spectral_precursor_chosen_by_validation_{seed}_{row.metric}',selections['H_SPECTRAL_BLEND']['hybrid']==selections[row.validation_chosen_precursor])
            u=pd.read_csv(O/f'seed_{seed}/test_per_user.csv.gz',usecols=['model','user_index','k',row.metric])
            p=u[(u.k==10)&u.model.isin([row.after,row.validation_chosen_precursor])].pivot(index='user_index',columns='model',values=row.metric)
            check(f'stage_delta_{seed}_{row.after}_{row.metric}',abs(float((p[row.after]-p[row.validation_chosen_precursor]).mean())-row.paired_mean_difference)<1e-13)
        for model in ['M3','M8','DEGREE_TUNED','FINAL_HYBRID']:
            h=hist[(hist.seed==seed)&(hist.model==model)]
            z=np.load(O/f'seed_{seed}/test_rankings.npz');rec=z[model][:,:10]
            degree=pd.read_csv(REC/f'outputs/run_v2/seed_{seed}/audit/artist_training_statistics.csv').degree.to_numpy()[z['catalog_global_indices']]
            slots=degree[rec[rec>=0]]
            # Short/empty lists make pooled-slot means differ from macro-user means.
            check(f'popularity_histogram_{seed}_{model}',int(h.slots.sum())==len(slots) and
                  abs(float((h.slots*h.training_degree).sum()/h.slots.sum())-float(slots.mean()))<1e-10)
    compact=pd.read_csv(O/'metrics/main_model_comparison.csv',float_precision='round_trip')
    summary=pd.read_csv(O/'metrics/summary.csv',float_precision='round_trip')
    check('compact_current_scope',len(compact)==21 and set(compact.model)=={'M1','M2','M3','M4','M8','FINAL_HYBRID','RANDOM_ANALYTICAL'})
    for row in compact[compact.model!='RANDOM_ANALYTICAL'].itertuples():
        r=summary[(summary.catalog=='common')&(summary.model==row.model)&(summary.k==row.k)].iloc[0]
        for m in ['precision','recall','hit_rate','ndcg','catalog_coverage','avg_popularity','long_tail_proportion','inter_user_jaccard_distance']:
            check(f'compact_{row.model}_{row.k}_{m}',abs(getattr(row,m+'_mean')-r[m+'_mean'])<1e-12)
    check('no_fabricated_random_runtime',compact.loc[compact.model=='RANDOM_ANALYTICAL','runtime_seconds_mean'].isna().all())
    result={'passed':True,'checks':checks,'same_support_target_pairs_checked':sum(supports),'recorded_at_utc':timestamp()}
    dump(O/'verification/additional_checks.json',result)
    print(json.dumps({'passed':True,'checks':len(checks),'target_pairs':sum(supports)}))
if __name__=='__main__':run()
