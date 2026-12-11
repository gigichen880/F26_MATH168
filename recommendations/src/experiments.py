"""Run all five splits on the actual dataset. See README for commands."""
from pathlib import Path
from time import perf_counter
from datetime import datetime, timezone
import argparse
import importlib.metadata
import platform
import json
import sys
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits
from .preprocessing import load_data, split_edges, training_matrix, training_tags, dump_json, hashes, activity_group
from .popularity import popularity_scores, rank_positive
from .personalized_pagerank import BipartitePPR, networkx_check
from .content_based import fit_features, cosine_neighbors, truncate_neighbors, content_scores, user_profiles
from .evaluation import evaluate, aggregate_seed, paired_cluster_bootstrap, ranking_metrics

CONFIG=dict(seeds=[42,43,44,45,46],restart=[.10,.15,.20,.30],k=[5,10,20],
    neighbors=100,validation_neighbor_sensitivity=[50,100,200],min_activity=10,
    ppr_weight_modes=['log','raw','user_normalized'],bootstrap_samples=5000,
    tag_policy='only exact training listening (tagger,artist) pairs; unique taggers',
    primary='common catalog; all original held-out targets; all evaluation users',
    tie_break='descending positive score, ascending artistID',
    split_rounding='validation and test each max(1,floor(0.1*n+0.5)); training remainder',
    head_definition='degree >= higher-method 80th percentile of positive training artist degrees',
    test_refit=False,blas_threads=4,frequent_tag_ablation_topn=10,implementation_version=2)


def log(message):
    print(f'[{datetime.now().strftime("%H:%M:%S")}] {message}',flush=True)


def target_lists(data,part,value,users):
    g=data.edges.loc[part==value].groupby('u').i.apply(list).to_dict()
    return {int(u):g.get(int(u),[]) for u in users}


def recommend(score_batches,users,raw,items,catalogs):
    result={c:{} for c in catalogs}
    for us,scores in score_batches:
        for u,score in zip(us,scores):
            seen=raw.indices[raw.indptr[u]:raw.indptr[u+1]]
            for name,allowed in catalogs.items():
                rec=rank_positive(score,items,allowed,seen)
                assert not np.intersect1d(rec,seen).size
                result[name][int(u)]=rec.tolist()
    assert all(len(r)==len(users) for r in result.values())
    return result


def sparse_batches(scores,users,batch=96):
    for start in range(0,len(users),batch):
        us=users[start:start+batch]
        yield us,scores[us].toarray()


def constant_batches(scores,users,batch=96):
    for start in range(0,len(users),batch):
        us=users[start:start+batch]
        yield us,np.broadcast_to(scores,(len(us),len(scores)))


def validation_score(recs,targets,users):
    return np.mean([ranking_metrics(recs[int(u)],targets[int(u)],10)['ndcg'] for u in users])


def save_rankings(path,recs,users):
    arrays={'user_indices':users}
    for catalog,rs in recs.items():
        a=np.full((len(users),20),-1,dtype=np.int32)
        for n,u in enumerate(users):
            a[n,:len(rs[int(u)])]=rs[int(u)]
        arrays[catalog]=a
    np.savez_compressed(path,**arrays)


def run_seed(data,seed,out,users,activity):
    p=out/f'seed_{seed}'
    if (p/'complete.json').exists():
        log(f'seed {seed}: using complete saved results')
        return
    for folder in ['splits','metrics','recommendations','cache','audit']:
        (p/folder).mkdir(parents=True,exist_ok=True)
    begin=perf_counter()
    part=split_edges(data.edges,seed)
    raw=training_matrix(data,part)
    sparse.save_npz(p/'cache/training_raw.npz',raw)
    sp=data.edges.copy(); sp['partition']=np.choose(part,['train','validation','test'])
    sp.to_csv(p/'splits/interactions.csv.gz',index=False)
    np.savez_compressed(p/'splits/index.npz',partition=part,user_ids=data.users,artist_ids=data.items)
    assert sum(part==0)==raw.nnz
    held=data.edges.loc[part!=0]
    assert not raw[held.u.to_numpy(),held.i.to_numpy()].A.ravel().any()
    targets=target_lists(data,part,2,users); val=target_lists(data,part,1,users)
    assert all(len(targets[int(u)]) and len(val[int(u)]) for u in users)
    pop=popularity_scores(raw); degree=pop['degree']
    threshold=float(np.quantile(degree[degree>0],.8,method='higher'))
    feature_start=perf_counter()
    counts,allowed,tag_ids=training_tags(data,part)
    features,usable,idf=fit_features(counts)
    feature_seconds=perf_counter()-feature_start
    common=(degree>0)&usable
    catalogs={'common':common,'full':np.ones(len(data.items),bool)}
    pd.DataFrame(dict(artistID=data.items,degree=degree,strength=pop['strength'],usable_tags=usable,common_catalog=common,
        tag_count=np.asarray(counts.sum(axis=1)).ravel(),distinct_tags=np.diff(counts.indptr))).to_csv(p/'audit/artist_training_statistics.csv',index=False)
    df=np.asarray((counts>0).sum(axis=0)).ravel()
    energy=np.asarray(features.power(2).sum(axis=0)).ravel()
    tagstat=pd.DataFrame(dict(tagID=tag_ids,artist_document_frequency=df,idf=idf,feature_squared_mass=energy)).merge(data.tag_names,on='tagID',how='left')
    tagstat.to_csv(p/'audit/tag_statistics.csv',index=False)
    eligible_count={s:int(common[data.edges.loc[part==v,'i']].sum()) for s,v in [('validation',1),('test',2)]}
    q=user_profiles(raw)
    profile_mass=np.asarray(q[:,usable].sum(axis=1)).ravel()
    profile_n=np.asarray((raw[:,usable]>0).sum(axis=1)).ravel()
    pd.DataFrame(dict(userID=data.users,tag_profile_mass=profile_mass,tagged_training_artists=profile_n)).to_csv(p/'audit/content_profile_coverage.csv',index=False)
    audit=dict(seed=seed,training_interactions=int(sum(part==0)),validation_interactions=int(sum(part==1)),test_interactions=int(sum(part==2)),
        common_catalog_size=int(common.sum()),original_catalog_size=len(data.items),train_active_artists=int((degree>0).sum()),
        common_catalog_artist_fraction=float(common.mean()),
        common_training_interaction_fraction=float(common[data.edges.loc[part==0,'i']].mean()),
        common_all_interaction_fraction=float(common[data.edges.i].mean()),
        validation_eligible_targets=eligible_count['validation'],test_eligible_targets=eligible_count['test'],
        validation_target_eligibility=eligible_count['validation']/sum(part==1),test_target_eligibility=eligible_count['test']/sum(part==2),
        macro_validation_target_eligibility=float(np.mean([np.mean(common[val[int(u)]]) for u in users])),
        macro_test_target_eligibility=float(np.mean([np.mean(common[targets[int(u)]]) for u in users])),
        users_with_eligible_test_target=sum(any(common[i] for i in targets[int(u)]) for u in users),
        users_with_no_eligible_test_target=sum(not any(common[i] for i in targets[int(u)]) for u in users),
        eval_users_with_no_tag_profile=int(sum(profile_n[users]==0)),
        eval_users_with_partial_tag_profile=int(sum(profile_mass[users]<1-1e-12)),
        eval_mean_tag_profile_mass=float(profile_mass[users].mean()),
        training_tag_assignments=len(allowed),removed_tag_assignments=len(data.tags)-len(allowed),
        removed_heldout_pair_tag_assignments=len(data.tags.merge(held[['userID','artistID']],on=['userID','artistID'])),
        retained_heldout_pair_tag_assignments=0,tag_documents=int(usable.sum()),
        rare_single_document_tags=int(sum(df==1)),ubiquitous_tags_20pct=int(sum(df>=.2*usable.sum())),
        rare_tag_feature_mass_fraction=float(energy[df==1].sum()/energy.sum()),
        ubiquitous_tag_feature_mass_fraction=float(energy[df>=.2*usable.sum()].sum()/energy.sum()),
        tags_per_usable_artist_quantiles=pd.Series(np.diff(counts.indptr)[usable]).quantile([0,.25,.5,.75,.9,1]).to_dict(),
        head_degree_threshold=threshold,head_train_artist_fraction=float(np.mean(degree[degree>0]>=threshold)),
        full_catalog_test_cold_targets=int(sum(degree[data.edges.loc[part==2,'i']]==0)))
    dump_json(p/'audit/preprocessing.json',audit)
    sparse.save_npz(p/'cache/tag_counts.npz',counts)
    sparse.save_npz(p/'cache/tfidf.npz',features)
    runtimes=[dict(model='content',phase='training_tags_and_tfidf_fit',seconds=feature_seconds)]
    diagnostics=[]; tuning=[]; all_per=[]; all_seed=[]; rec_rows=[]; recovery=[]

    def record(model,recs,runtime,stage='test'):
        if stage=='test':
            save_rankings(p/f'recommendations/{model}.npz',recs,users)
        for catalog,rs in recs.items():
            tar=targets if stage=='test' else val
            pu=evaluate(rs,tar,users,degree,common,threshold,activity,seed,model,catalog,stage)
            all_per.append(pu)
            all_seed.append(aggregate_seed(pu,rs,int(catalogs[catalog].sum()),runtime))
            if stage!='test':
                continue
            for u in users:
                for rank,i in enumerate(rs[int(u)],1):
                    rec_rows.append((seed,model,catalog,int(data.users[u]),int(u),rank,int(data.items[i]),int(i),int(degree[i]),bool(0<degree[i]<threshold),bool(i in targets[int(u)])))
                for i in targets[int(u)]:
                    group='cold (degree 0)' if degree[i]==0 else ('long tail' if degree[i]<threshold else 'head')
                    recovery.append((seed,model,catalog,int(u),int(data.items[i]),group,bool(common[i]),
                        *[bool(i in rs[int(u)][:k]) for k in (5,10,20)]))

    for name,scores in pop.items():
        start=perf_counter()
        recs=recommend(constant_batches(scores,users),users,raw,data.items,catalogs)
        elapsed=perf_counter()-start
        record(name,recs,elapsed); record(name,recs,elapsed,'validation')
        runtimes.append(dict(model=name,phase='score_and_rank_both_catalogs',seconds=elapsed))

    log(f'seed {seed}: {raw.nnz} train edges; {common.sum()} common artists; test eligibility {audit["test_target_eligibility"]:.3%}')
    for mode in CONFIG['ppr_weight_modes']:
        start=perf_counter(); ppr=BipartitePPR(raw,mode); prep=perf_counter()-start
        runtimes.append(dict(model=f'ppr_{mode}',phase='prepare_reduced_system',seconds=prep))
        best=None
        for restart in CONFIG['restart']:
            start=perf_counter(); ppr.solve(restart)
            recs=recommend(ppr.score_batches(users),users,raw,data.items,catalogs)
            elapsed=perf_counter()-start
            score=float(validation_score(recs['common'],val,users))
            tuning.append(dict(seed=seed,family='ppr',mode=mode,parameter=restart,validation_ndcg10=score,seconds=elapsed))
            diagnostics.append(dict(seed=seed,**ppr.diagnostics))
            if best is None or score>best[0]+1e-14:
                best=(score,restart,recs,prep+elapsed)
            log(f'seed {seed}: PPR {mode} r={restart:.2f}, validation NDCG@10={score:.6f}, {elapsed:.1f}s')
        score,selected,recs,elapsed=best
        model='ppr' if mode=='log' else f'ppr_{mode}'
        record(model,recs,elapsed); record(model,recs,elapsed,'validation')
        dump_json(p/f'audit/selected_{model}.json',dict(restart=selected,validation_ndcg10=score))
        # Validate real users for primary weighting in every seed. Includes
        # first, median-index, last evaluated user (chosen without outcomes).
        if mode=='log':
            ppr.solve(selected)
            checks=networkx_check(ppr,[users[0],users[len(users)//2],users[-1]])
            dump_json(p/'audit/networkx_reference.json',checks)
        del ppr

    start=perf_counter()
    neighbors=cosine_neighbors(features,data.items,200)
    build=perf_counter()-start
    sparse.save_npz(p/'cache/cosine_top200.npz',neighbors)
    runtimes.append(dict(model='content',phase='build_top200_neighbors',seconds=build))
    for n in CONFIG['validation_neighbor_sensitivity']:
        start=perf_counter()
        kn=truncate_neighbors(neighbors,data.items,n)
        scores=content_scores(raw,kn)
        recs=recommend(sparse_batches(scores,users),users,raw,data.items,catalogs)
        elapsed=perf_counter()-start
        tuning.append(dict(seed=seed,family='content',mode='tfidf',parameter=n,validation_ndcg10=validation_score(recs['common'],val,users),seconds=elapsed+build))
        if n==100:
            record('content',recs,feature_seconds+elapsed+build); record('content',recs,feature_seconds+elapsed+build,'validation')
            audit['eval_users_with_no_positive_content_candidates']=sum(not recs['common'][int(u)] for u in users)
            unseen=scores-scores.multiply(raw>0)
            audit['positive_content_candidates_per_user_quantiles']=pd.Series(np.asarray((unseen[users][:,common]>0).sum(axis=1)).ravel()).quantile([0,.25,.5,.75,1]).to_dict()
        log(f'seed {seed}: content {n} neighbors validation NDCG@10={tuning[-1]["validation_ndcg10"]:.6f}')
    # Validation-only feature ablations quantify rare/ubiquitous tag effects.
    # Fixed primary TF-IDF is unchanged, independent of these results.
    from sklearn.preprocessing import normalize
    most_frequent=np.lexsort((tag_ids,-df))[:CONFIG['frequent_tag_ablation_topn']]
    nofrequent=np.ones(len(df),bool); nofrequent[most_frequent]=False
    for label,tagmask in [('drop_single_document',df!=1),('drop_ubiquitous_20pct',df<.2*usable.sum()),('drop_top10_frequent',nofrequent)]:
        start=perf_counter()
        ablated=normalize(features.multiply(tagmask).tocsr(),norm='l2',axis=1)
        abn=cosine_neighbors(ablated,data.items,100)
        abscores=content_scores(raw,abn)
        abrec=recommend(sparse_batches(abscores,users),users,raw,data.items,{'common':common})
        tuning.append(dict(seed=seed,family='content_tag_ablation',mode=label,parameter=100,
            validation_ndcg10=validation_score(abrec['common'],val,users),seconds=perf_counter()-start))
    dump_json(p/'audit/preprocessing.json',audit)
    pd.concat(all_per,ignore_index=True).to_csv(p/'metrics/per_user.csv.gz',index=False)
    pd.concat(all_seed,ignore_index=True).to_csv(p/'metrics/per_seed.csv',index=False)
    pd.DataFrame(tuning).to_csv(p/'metrics/validation_tuning.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(p/'audit/ppr_diagnostics.csv',index=False)
    pd.DataFrame(runtimes).to_csv(p/'metrics/runtime.csv',index=False)
    pd.DataFrame(rec_rows,columns=['seed','model','catalog','userID','user_index','rank','artistID','artist_index','training_degree','long_tail','test_hit']).to_csv(p/'recommendations/top20.csv.gz',index=False)
    pd.DataFrame(recovery,columns=['seed','model','catalog','user_index','artistID','popularity_group','common_eligible','hit5','hit10','hit20']).to_csv(p/'metrics/target_recovery.csv.gz',index=False)
    dump_json(p/'complete.json',dict(seed=seed,seconds=perf_counter()-begin,selected_ppr=json.loads((p/'audit/selected_ppr.json').read_text())))
    log(f'seed {seed} complete in {perf_counter()-begin:.1f}s')


def aggregate(out):
    per=pd.concat([pd.read_csv(out/f'seed_{s}/metrics/per_user.csv.gz') for s in CONFIG['seeds']],ignore_index=True)
    seed=pd.concat([pd.read_csv(out/f'seed_{s}/metrics/per_seed.csv') for s in CONFIG['seeds']],ignore_index=True)
    per.to_csv(out/'metrics/per_user_all.csv.gz',index=False)
    seed.to_csv(out/'metrics/per_seed_all.csv',index=False)
    cols=['precision','recall','hit_rate','ndcg','catalog_coverage','avg_popularity','long_tail_proportion','completion','slot_fill','runtime_seconds']
    summary=seed.groupby(['catalog','stage','model','k'])[cols].agg(['mean','std'])
    summary.columns=['_'.join(c) for c in summary.columns]
    summary.reset_index().to_csv(out/'metrics/summary.csv',index=False)
    paired_cluster_bootstrap(per,CONFIG['bootstrap_samples']).to_csv(out/'metrics/paired_cluster_bootstrap.csv',index=False)
    # Group accuracy: averaging user metrics in each seed, not pooled edges.
    per.groupby(['seed','catalog','stage','model','k','activity'],as_index=False).agg(ndcg=('ndcg','mean'),recall=('recall','mean'),users=('user_index','nunique')).to_csv(out/'metrics/activity_groups.csv',index=False)
    recovery=pd.concat([pd.read_csv(out/f'seed_{s}/metrics/target_recovery.csv.gz') for s in CONFIG['seeds']],ignore_index=True)
    # Interaction-denominated target recovery, explicitly distinct from macro recall.
    recovery.groupby(['seed','catalog','model','popularity_group'],as_index=False).agg(targets=('artistID','size'),eligible_fraction=('common_eligible','mean'),recovery5=('hit5','mean'),recovery10=('hit10','mean'),recovery20=('hit20','mean')).to_csv(out/'metrics/popularity_group_recovery.csv',index=False)
    # Also retain user-macro target-group recall (users without group omitted explicitly).
    grp=recovery.groupby(['seed','catalog','model','user_index','popularity_group'],as_index=False).agg(targets=('artistID','size'),recall10=('hit10','mean'))
    grp.to_csv(out/'metrics/user_popularity_group_recovery.csv.gz',index=False)
    grp.groupby(['seed','catalog','model','popularity_group'],as_index=False).agg(users=('user_index','nunique'),recall10=('recall10','mean')).to_csv(out/'metrics/macro_popularity_group_recovery.csv',index=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output',type=Path)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    out=args.output or root/'outputs'/datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%SZ')
    if out.exists() and not args.resume:
        raise SystemExit('Output already exists. Use --resume for this exact configuration, or a new path.')
    for folder in ['metrics','figures','reports']:
        (out/folder).mkdir(parents=True,exist_ok=True)
    data=load_data(args.data_dir)
    if args.resume and (out/'configuration.json').exists():
        assert json.loads((out/'configuration.json').read_text())==CONFIG
        assert json.loads((out/'data_audit.json').read_text(encoding='utf-8'))['raw_sha256']==data.audit['raw_sha256']
    dump_json(out/'configuration.json',CONFIG)
    dump_json(out/'source_sha256.json',{str(p.relative_to(root)):__import__('hashlib').sha256(p.read_bytes()).hexdigest()
        for folder in ['src','tests'] for p in sorted((root/folder).glob('*.py'))})
    dump_json(out/'data_audit.json',data.audit)
    dump_json(out/'environment.json',dict(python=sys.version,platform=platform.platform(),
        packages={n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','networkx','matplotlib','seaborn','pytest','nbformat','nbclient','threadpoolctl']}))
    n=data.edges.groupby('u').size()
    users=n[n>=CONFIG['min_activity']].index.to_numpy()
    activity={int(u):activity_group(int(n[u])) for u in users}
    with threadpool_limits(limits=CONFIG['blas_threads']):
        for seed in CONFIG['seeds']:
            run_seed(data,seed,out,users,activity)
        aggregate(out)
    assert data.audit['raw_sha256']==hashes(args.data_dir)
    dump_json(out/'execution_complete.json',dict(all_five_seeds_complete=True,raw_hashes_unchanged=True,
        users_per_seed=len(users),primary_models=['degree','strength','ppr','content'],
        output=out.name,completed_at_utc=datetime.now(timezone.utc).isoformat()))
    log(f'ALL EXPERIMENTS COMPLETE: {out}')


if __name__=='__main__':
    main()
