"""Execute frozen-split exploratory heterogeneous recommendation experiments."""
from pathlib import Path
from time import perf_counter
import argparse
import importlib.metadata
import json
import platform
import sys
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits
from .common import EXT,REC,FROZEN,SEEDS,KS,CONFIG,MAIN,COMPONENTS,BASELINES,GROUPS,LABELS,dump,digest,load_split,verify_preserved,friend_group
from .models import transitions,component_scores,eligible_l1,weight_grid,combine,topk,validation_metrics,choose_weight
from .evaluation import evaluate_model,score_correlations,component_overlap,target_recovery,cluster_bootstrap


def message(text):
    print(text,flush=True)


def run_seed(seed,out,friendship,friend_degree,friend_groups):
    p=out/f'seed_{seed}'
    if (p/'complete.json').exists():
        message(f'Seed {seed}: reused completed extension outputs')
        return
    for name in ['cache','metrics','recommendations','diagnostics']:
        (p/name).mkdir(parents=True,exist_ok=True)
    begin=perf_counter();s=load_split(seed)
    users,catalog,raw=s['users'],s['catalog'],s['raw']
    seen=(raw[users][:,catalog]>0).toarray()
    t0=perf_counter();t=transitions(raw,friendship,s['features']);transition_seconds=perf_counter()-t0
    transition_audit={}
    for name in ['R','C','PF','PAT','PTA']:
        m=t[name];rows=np.asarray(m.sum(axis=1)).ravel();active=np.diff(m.indptr)>0
        transition_audit[name]=dict(shape=list(m.shape),nonzero=m.nnz,zero_rows=int((~active).sum()),
            max_active_row_error=float(np.max(np.abs(rows[active]-1))) if active.any() else 0.)
        sparse.save_npz(p/f'cache/{name}.npz',m)
    dump(p/'diagnostics/transitions.json',transition_audit)
    shape=(3,len(users),len(catalog))
    components=np.lib.format.open_memmap(p/'cache/eligible_l1_components.npy',mode='w+',dtype=np.float64,shape=shape)
    masses=[];timings=[]
    generator=component_scores(t,users,catalog)
    for j,model in enumerate(COMPONENTS):
        t0=perf_counter();name,scores=next(generator);assert name==model
        before=scores.sum(axis=1)
        norm,mass=eligible_l1(scores,seen)
        components[j]=norm
        elapsed=perf_counter()-t0
        masses.append(mass)
        timings.append(dict(model=model,phase='path_product_and_eligible_L1',seconds=elapsed))
        message(f'Seed {seed}: {model} built, {sum(mass==0)} unavailable users, {elapsed:.2f}s')
        del scores,norm
    components.flush()
    available=np.array(masses).T>0
    availability=pd.DataFrame(dict(seed=seed,user_index=users,userID=s['user_ids'][users],friend_group=friend_groups[users],
        M5_eligible_mass=masses[0],M6_eligible_mass=masses[1],M7_eligible_mass=masses[2],
        M5_available=available[:,0],M6_available=available[:,1],M7_available=available[:,2]))
    availability.to_csv(p/'diagnostics/component_availability.csv',index=False)
    score_correlations(components,seen,users,seed).to_csv(p/'diagnostics/component_score_correlations.csv',index=False)
    grid=weight_grid();val_ndcg=[];val_recall=[];grid_ranks=[];landscape=[];prediction_seconds=[]
    target=s['targets']['validation']
    search_begin=perf_counter()
    for index,w in enumerate(grid):
        t0=perf_counter();score,effective,mass=combine(components,w,available)
        rec=topk(score,s['catalog_ids'])
        elapsed=perf_counter()-t0
        metrics=validation_metrics(rec,target['relevance'],target['counts'],10)
        val_ndcg.append(metrics['ndcg']);val_recall.append(metrics['recall']);grid_ranks.append(rec)
        prediction_seconds.append(elapsed)
        landscape.append(dict(seed=seed,grid_index=index,alpha=w[0],beta=w[1],gamma=w[2],
            validation_ndcg10=float(metrics['ndcg'].mean()),validation_recall10=float(metrics['recall'].mean()),
            empty_users=int((mass==0).sum()),renormalized_users=int(((mass>0)&(mass<1-1e-12)).sum()),
            score_rank_seconds=elapsed))
        if (index+1)%11==0:
            message(f'Seed {seed}: validation simplex {index+1}/66')
        del score,effective
    search_seconds=perf_counter()-search_begin
    val_ndcg=np.array(val_ndcg);val_recall=np.array(val_recall);grid_ranks=np.array(grid_ranks)
    np.savez_compressed(p/'cache/validation_grid.npz',weights=grid,ndcg10=val_ndcg,recall10=val_recall,
        rankings_local=grid_ranks,user_indices=users,catalog_global_indices=catalog)
    pd.DataFrame(landscape).to_csv(p/'metrics/validation_weight_landscape.csv',index=False)
    values=val_ndcg.mean(axis=1)
    selected={'M8':choose_weight(values),
        'CF':choose_weight(values,np.flatnonzero(grid[:,2]==0)),
        'CS':choose_weight(values,np.flatnonzero(grid[:,1]==0)),
        'FS':choose_weight(values,np.flatnonzero(grid[:,0]==0))}
    selected.update({m:int(np.flatnonzero(np.all(grid==w,axis=1))[0]) for m,w in zip(COMPONENTS,np.eye(3))})
    group_rows=[];group_indices=np.full(len(users),selected['M8'],int)
    for group in GROUPS:
        mask=friend_groups[users]==group
        index=choose_weight(val_ndcg[:,mask].mean(axis=1)) if mask.any() else selected['M8']
        group_indices[mask]=index
        group_rows.append(dict(seed=seed,friend_group=group,users=int(mask.sum()),grid_index=index,
            alpha=grid[index,0],beta=grid[index,1],gamma=grid[index,2],
            validation_ndcg10=float(val_ndcg[index,mask].mean()) if mask.any() else None,
            empty_group_global_inheritance=not bool(mask.any())))
    chosen=[]
    for model,index in selected.items():
        chosen.append(dict(seed=seed,model=model,grid_index=index,alpha=grid[index,0],beta=grid[index,1],gamma=grid[index,2],
            validation_ndcg10=float(values[index])))
    # These records are committed before any new model's test metrics exist.
    pd.DataFrame(chosen).to_csv(p/'selected_weights.csv',index=False)
    pd.DataFrame(group_rows).to_csv(p/'adaptive_group_weights.csv',index=False)
    dump(p/'selection_complete.json',dict(stage='validation only',global_grid_index=selected['M8'],
        global_weights=grid[selected['M8']].tolist(),all_66_evaluated=True,test_used_for_selection=False,
        adaptive_group_records=group_rows))
    rankings={model:grid_ranks[index].copy() for model,index in selected.items()}
    rankings['M9']=grid_ranks[group_indices,np.arange(len(users))].copy()
    baseline_seed=pd.read_csv(s['path']/'metrics/per_seed.csv')
    for model,name in BASELINES.items():
        with np.load(s['path']/f'recommendations/{name}.npz') as z:
            assert np.array_equal(z['user_indices'],users)
            r=z['common'];local=np.full_like(r,-1)
            local[r>=0]=s['global_to_local'][r[r>=0]]
            assert (local[r>=0]>=0).all()
            rankings[model]=local
    np.savez_compressed(p/'recommendations/top20_local.npz',**rankings,user_indices=users,
        user_ids=s['user_ids'][users],catalog_global_indices=catalog,catalog_artist_ids=s['catalog_ids'])
    per=[];seeds=[];baseline_checks=[];effective_rows=[]
    component_cost=transition_seconds+sum(x['seconds'] for x in timings)
    for model in MAIN+['CF','CS','FS']:
        r=rankings[model]
        assert not seen[np.arange(len(users))[:,None],np.maximum(r,0)][r>=0].any()
        if model in BASELINES:
            runtime=float(baseline_seed.loc[(baseline_seed.model==BASELINES[model])&(baseline_seed.catalog=='common')&(baseline_seed.stage=='test')&(baseline_seed.k==10),'runtime_seconds'].iloc[0])
        elif model in COMPONENTS:
            runtime=transition_seconds+timings[COMPONENTS.index(model)]['seconds']+prediction_seconds[selected[model]]
        elif model=='M9':
            runtime=component_cost+float(np.mean(np.array(prediction_seconds)[group_indices]))
        else:
            runtime=component_cost+prediction_seconds[selected[model]]
        for stage in ['validation','test']:
            frame,summary=evaluate_model(r,s,stage,model,friend_degree,friend_groups,runtime)
            per.append(frame);seeds.append(summary)
            if model in BASELINES:
                original=baseline_seed.loc[(baseline_seed.model==BASELINES[model])&(baseline_seed.catalog=='common')&(baseline_seed.stage==stage)].sort_values('k')
                fields=['precision','recall','hit_rate','ndcg','completion','slot_fill','avg_popularity','long_tail_proportion','catalog_coverage','unique_recommended_artists']
                assert np.allclose(original[fields],summary.sort_values('k')[fields],atol=1e-12,equal_nan=True),(seed,model,stage)
                baseline_checks.append(dict(seed=seed,model=model,stage=stage,k_values=[5,10,20],reproduced=True,
                    max_error=float(np.nanmax(np.abs(original[fields].to_numpy()-summary.sort_values('k')[fields].to_numpy())))))
        if model in ['M8','M9','CF','CS','FS']:
            weights=grid[group_indices] if model=='M9' else np.broadcast_to(grid[selected[model]],(len(users),3))
            effective=weights*available;mass=effective.sum(axis=1)
            np.divide(effective,mass[:,None],out=effective,where=mass[:,None]>0)
            for j,u in enumerate(users):
                effective_rows.append(dict(seed=seed,model=model,user_index=int(u),userID=int(s['user_ids'][u]),
                    alpha=weights[j,0],beta=weights[j,1],gamma=weights[j,2],effective_alpha=effective[j,0],
                    effective_beta=effective[j,1],effective_gamma=effective[j,2],
                    available_positive_weight_mass=mass[j],renormalized=bool(0<mass[j]<1-1e-12),empty=mass[j]==0))
    pu=pd.concat(per,ignore_index=True);ss=pd.concat(seeds,ignore_index=True)
    pu.to_csv(p/'metrics/per_user.csv.gz',index=False)
    ss.to_csv(p/'metrics/per_seed.csv',index=False)
    pd.DataFrame(effective_rows).to_csv(p/'diagnostics/effective_hybrid_weights.csv.gz',index=False)
    dump(p/'diagnostics/baseline_reproduction.json',baseline_checks)
    component_overlap(rankings,users,seed).to_csv(p/'diagnostics/component_list_overlap.csv.gz',index=False)
    recovery=target_recovery(rankings,s,MAIN+['CF','CS','FS'])
    recovery.to_csv(p/'metrics/heldout_target_recovery.csv.gz',index=False)
    # Per-user source winners are descriptive test analyses, never gate inputs.
    q=pu.loc[(pu.stage=='test')&(pu.k==10)&pu.model.isin(COMPONENTS)]
    winner=q.pivot(index='user_index',columns='model',values='ndcg')
    winner['best_component_set']=['+'.join(m for m in COMPONENTS if row[m]==max(row[m] for m in COMPONENTS)) for _,row in winner.iterrows()]
    winner.to_csv(p/'diagnostics/observed_best_components_by_user.csv')
    # Save actual named recommendation rows, including source score contributions.
    rec_rows=[];degrees=s['stats'].degree.to_numpy()[catalog]
    for model in MAIN+['CF','CS','FS']:
        for j,u in enumerate(users):
            for rank,artist in enumerate(rankings[model][j],1):
                if artist<0:continue
                rec_rows.append((seed,model,int(u),int(s['user_ids'][u]),rank,int(catalog[artist]),
                    int(s['catalog_ids'][artist]),int(degrees[artist]),
                    bool(s['targets']['test']['relevance'][j,artist]),
                    float(components[0,j,artist]),float(components[1,j,artist]),float(components[2,j,artist])))
    pd.DataFrame(rec_rows,columns=['seed','model','user_index','userID','rank','artist_index','artistID','training_degree','test_hit',
        'collaborative_component','social_component','semantic_component']).to_csv(p/'recommendations/top20.csv.gz',index=False)
    timings.extend([dict(model='shared',phase='transition_construction',seconds=transition_seconds),
        dict(model='M8',phase='all_66_validation_mixtures',seconds=search_seconds)])
    pd.DataFrame(timings).to_csv(p/'metrics/runtime.csv',index=False)
    dump(p/'complete.json',dict(seed=seed,seconds=perf_counter()-begin,global_weights=grid[selected['M8']].tolist(),
        primary_baselines_reproduced=True,existing_split_reused=True,new_test_results_exploratory=True))
    nd=ss.loc[(ss.stage=='test')&(ss.k==10),['model','ndcg','catalog_coverage']]
    message(f'Seed {seed} complete, {perf_counter()-begin:.1f}s; weights {grid[selected["M8"]].tolist()}')
    message(nd.to_string(index=False))
    del components


def aggregate(out):
    (out/'metrics').mkdir(exist_ok=True)
    per=pd.concat([pd.read_csv(out/f'seed_{s}/metrics/per_user.csv.gz') for s in SEEDS],ignore_index=True)
    seed=pd.concat([pd.read_csv(out/f'seed_{s}/metrics/per_seed.csv') for s in SEEDS],ignore_index=True)
    per.to_csv(out/'metrics/per_user_all.csv.gz',index=False);seed.to_csv(out/'metrics/per_seed_all.csv',index=False)
    columns=['precision','recall','hit_rate','ndcg','catalog_coverage','avg_popularity','long_tail_proportion',
        'completion','slot_fill','inter_user_jaccard_distance','runtime_seconds']
    summary=seed.groupby(['model','stage','k'])[columns].agg(['mean','std']);summary.columns=['_'.join(x) for x in summary.columns]
    summary.reset_index().to_csv(out/'metrics/summary.csv',index=False)
    for group in ['friend_group','activity']:
        per.groupby(['seed','stage','model','k',group],as_index=False).agg(ndcg=('ndcg','mean'),recall=('recall','mean'),
            users=('user_index','nunique'),completion=('completion','mean'),avg_popularity=('avg_popularity','mean')).to_csv(out/f'metrics/{group}_performance.csv',index=False)
    bootstrap,diff=cluster_bootstrap(per,CONFIG['bootstrap_replicates'],CONFIG['bootstrap_seed'])
    bootstrap.to_csv(out/'metrics/paired_cluster_bootstrap.csv',index=False)
    diff.to_csv(out/'metrics/paired_user_differences.csv.gz',index=False)
    landscape=pd.concat([pd.read_csv(out/f'seed_{s}/metrics/validation_weight_landscape.csv') for s in SEEDS],ignore_index=True)
    landscape.to_csv(out/'metrics/complete_validation_landscape.csv',index=False)
    pd.concat([pd.read_csv(out/f'seed_{s}/selected_weights.csv') for s in SEEDS],ignore_index=True).to_csv(out/'metrics/selected_weights.csv',index=False)
    pd.concat([pd.read_csv(out/f'seed_{s}/adaptive_group_weights.csv') for s in SEEDS],ignore_index=True).to_csv(out/'metrics/adaptive_group_weights.csv',index=False)
    recover=pd.concat([pd.read_csv(out/f'seed_{s}/metrics/heldout_target_recovery.csv.gz') for s in SEEDS],ignore_index=True)
    for model in MAIN+['CF','CS','FS']:
        recover.groupby(['seed','k','popularity_group'],as_index=False).agg(targets=('artistID','size'),recovery=(model,'mean'),
            common_eligible=('common_eligible','mean')).assign(model=model).to_csv(out/f'metrics/popularity_recovery_{model}.csv',index=False)
    recover.groupby(['seed','k','component_recovery_pattern'],as_index=False).agg(targets=('artistID','size')).to_csv(out/'metrics/component_exclusive_recovery.csv',index=False)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=EXT/'outputs/run_h1');parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();out=args.output.resolve()
    assert (out/'audit/complete.json').exists(),'Run hetero.audit first'
    assert json.loads((out/'configuration.json').read_text(encoding='utf-8'))==CONFIG
    if (out/'experiment_complete.json').exists() and not args.resume:
        raise SystemExit('Completed extension exists; preserve it or explicitly resume unchanged configuration')
    verify_preserved(json.loads((out/'preservation_before.json').read_text(encoding='utf-8')))
    source={p.relative_to(EXT).as_posix():digest(p) for folder in ['hetero','tests'] for p in sorted((EXT/folder).glob('*.py'))}
    if (out/'experiment_source_sha256.json').exists():
        previous=json.loads((out/'experiment_source_sha256.json').read_text(encoding='utf-8'));assert previous==source,'Core source changed; use a new output version'
    else:dump(out/'experiment_source_sha256.json',source)
    dump(out/'environment.json',dict(python=sys.version,platform=platform.platform(),packages={x:importlib.metadata.version(x)
        for x in ['numpy','pandas','scipy','scikit-learn','networkx','matplotlib','pytest','threadpoolctl']}))
    friendship=sparse.load_npz(out/'audit/friendship_binary.npz')
    degree=np.asarray(friendship.sum(axis=1)).ravel();groups=friend_group(degree)
    with threadpool_limits(limits=CONFIG['blas_threads']):
        for seed in SEEDS:run_seed(seed,out,friendship,degree,groups)
        aggregate(out)
    protected=verify_preserved(json.loads((out/'preservation_before.json').read_text(encoding='utf-8')))
    dump(out/'experiment_complete.json',dict(all_five_splits_executed=True,main_models=MAIN,
        pairwise_ablations=['CF','CS','FS'],test_extension_exploratory=True,old_files_preserved=protected,
        primary_split_and_catalog_unchanged=True))
    message('All heterogeneous experiments and paired bootstrap analyses completed.')


if __name__=='__main__':main()
