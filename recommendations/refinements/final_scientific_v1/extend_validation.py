"""Additive validation-only restart sensitivity; never fits to test targets.

Run from recommendation/: python -B refinements/final_scientific_v1/extend_validation.py
All results are written beside this file under supplementary_validation/.
The frozen run, source modules, and notebook are read-only inputs.
"""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import sys
from time import perf_counter
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
sys.dont_write_bytecode=True
from src.personalized_pagerank import BipartitePPR, networkx_check
from src.popularity import rank_positive
from src.evaluation import ranking_metrics

SEEDS=[42,43,44,45,46]
ADDED=[.4,.5,.6,.7,.8,.9]


def dump(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=lambda x:x.item() if hasattr(x,'item') else str(x)),encoding='utf-8')


def fingerprint(folder):
    return {p.relative_to(folder).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob('*')) if p.is_file()}


def run():
    frozen=ROOT/'outputs/run_v2'
    out=HERE/'supplementary_validation'
    if out.exists():
        raise SystemExit('Supplementary output exists; preserve it and choose a new refinement directory.')
    out.mkdir()
    before=fingerprint(frozen)
    dump(HERE/'frozen_run_v2_before.json',before)
    # Snapshot all pre-existing raw sources and existing component modules too.
    other={str(p.relative_to(ROOT.parent)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in list(ROOT.parent.glob('*.dat'))+list((ROOT/'src').glob('*.py'))+[ROOT/'recommendation.ipynb',ROOT/'README.md',ROOT/'requirements.txt']}
    dump(HERE/'existing_sources_before.json',other)
    config=dict(frozen_result='outputs/run_v2',seeds=SEEDS,new_restarts=ADDED,weight='symmetric log1p',
        original_grid=[.1,.15,.2,.3],evaluation_stage='validation only',catalogs=['common','full'],
        selection_catalog='common',selection_metric='validation NDCG@10',selection_tie='smaller restart',
        target_denominator='all original validation targets',exclude='training history only',
        primary_test_results_changed=False,new_test_evaluation=False,blas_threads=4,
        scope='Additional grid for primary log-weighted PPR; existing raw/normalized sensitivities left frozen',
        packages={x:importlib.metadata.version(x) for x in ['numpy','pandas','scipy','networkx','threadpoolctl']})
    dump(out/'configuration.json',config)
    all_users=[]; all_seed=[]; diagnostics=[]; reference=[]; runtimes=[]
    start_all=perf_counter()
    with threadpool_limits(limits=4):
        for seed in SEEDS:
            p=frozen/f'seed_{seed}'
            ix=np.load(p/'splits/index.npz')
            raw=sparse.load_npz(p/'cache/training_raw.npz')
            items=ix['artist_ids']; user_ids=ix['user_ids']
            split=pd.read_csv(p/'splits/interactions.csv.gz')
            # Only training matrix and validation records enter new scoring/evaluation.
            validation=split.loc[split.partition=='validation',['userID','artistID']]
            users=np.load(p/'recommendations/ppr.npz')['user_indices']
            assert len(users)==1874
            lookup_u=pd.Index(user_ids); lookup_i=pd.Index(items)
            validation=validation.assign(u=lookup_u.get_indexer(validation.userID),i=lookup_i.get_indexer(validation.artistID))
            targets=validation.groupby('u').i.apply(list).to_dict()
            assert set(targets)==set(users) and sum(map(len,targets.values()))==9277
            assert not np.asarray(raw[validation.u.to_numpy(),validation.i.to_numpy()]).any()
            stats=pd.read_csv(p/'audit/artist_training_statistics.csv')
            assert np.array_equal(stats.artistID,items)
            common=stats.common_catalog.to_numpy(bool)
            catalogs=dict(common=common,full=np.ones(len(items),bool))
            begin=perf_counter(); model=BipartitePPR(raw,'log')
            runtimes.append(dict(seed=seed,restart=None,phase='prepare_user_system',seconds=perf_counter()-begin))
            for restart in ADDED:
                begin=perf_counter(); model.solve(restart)
                recs={catalog:{} for catalog in catalogs}
                for us,scores in model.score_batches(users):
                    for u,score in zip(us,scores):
                        seen=raw.indices[raw.indptr[u]:raw.indptr[u+1]]
                        for catalog,mask in catalogs.items():
                            rec=rank_positive(score,items,mask,seen,20)
                            assert not np.intersect1d(rec,seen).size
                            recs[catalog][int(u)]=rec.tolist()
                elapsed=perf_counter()-begin
                arrays=dict(user_indices=users,user_ids=user_ids[users])
                for catalog,rs in recs.items():
                    rows=[]
                    array=np.full((len(users),20),-1,dtype=np.int32)
                    for j,u in enumerate(users):
                        rec=rs[int(u)]; array[j,:len(rec)]=rec
                        for k in [5,10,20]:
                            # This metric function receives validation targets only.
                            metrics=ranking_metrics(rec,targets[int(u)],k)
                            row=dict(seed=seed,restart=restart,catalog=catalog,stage='validation',
                                user_index=int(u),userID=int(user_ids[u]),k=k,**metrics)
                            rows.append(row); all_users.append(row)
                    arrays[catalog]=array
                    frame=pd.DataFrame(rows)
                    for k,g in frame.groupby('k'):
                        union=set(i for rec in rs.values() for i in rec[:k])
                        all_seed.append(dict(seed=seed,restart=restart,catalog=catalog,stage='validation',k=int(k),
                            users=len(users),**{m:float(g[m].mean()) for m in ['precision','recall','hit_rate','ndcg']},
                            unique_recommended_artists=len(union),catalog_size=int(catalogs[catalog].sum()),
                            catalog_coverage=len(union)/catalogs[catalog].sum(),seconds=elapsed))
                np.savez_compressed(out/f'validation_rankings_seed_{seed}_r_{restart:.2f}.npz',**arrays)
                diagnostics.append(dict(seed=seed,**model.diagnostics))
                runtimes.append(dict(seed=seed,restart=restart,phase='solve_and_rank_both_catalogs',seconds=elapsed))
                print(f'seed {seed}, r={restart:.2f}: validation NDCG@10={all_seed[-5]["ndcg"]:.6f}',flush=True)
            # New-grid endpoints checked independently against NetworkX using
            # the first evaluation user; target labels do not enter this check.
            for restart in [.4,.9]:
                model.solve(restart)
                reference.extend(dict(seed=seed,restart=restart,**check) for check in networkx_check(model,[users[0]]))
    added=pd.DataFrame(all_seed)
    added.to_csv(out/'additional_per_seed_validation.csv',index=False)
    pd.DataFrame(all_users).to_csv(out/'additional_per_user_validation.csv.gz',index=False)
    pd.DataFrame(diagnostics).to_csv(out/'stationary_diagnostics.csv',index=False)
    pd.DataFrame(reference).to_csv(out/'networkx_reference.csv',index=False)
    pd.DataFrame(runtimes).to_csv(out/'runtime.csv',index=False)
    old=[]
    for seed in SEEDS:
        t=pd.read_csv(frozen/f'seed_{seed}/metrics/validation_tuning.csv')
        t=t.loc[(t.family=='ppr') & (t['mode']=='log')]
        old.extend(dict(seed=seed,restart=float(row.parameter),ndcg=float(row.validation_ndcg10),origin='frozen original grid') for row in t.itertuples())
    combined=pd.DataFrame(old+[
        dict(seed=int(row.seed),restart=float(row.restart),ndcg=float(row.ndcg),origin='additional validation only')
        for row in added.loc[(added.catalog=='common')&(added.k==10)].itertuples()])
    combined=combined.sort_values(['seed','restart'])
    combined.to_csv(out/'combined_common_validation_ndcg10.csv',index=False)
    combined.groupby('restart',as_index=False).ndcg.agg(['mean','std']).reset_index().to_csv(out/'restart_summary.csv',index=False)
    winners=[]
    for seed,g in combined.groupby('seed'):
        best=g.sort_values(['ndcg','restart'],ascending=[False,True]).iloc[0]
        original=float(g.loc[g.restart==.3,'ndcg'].iloc[0])
        winners.append(dict(seed=int(seed),exploratory_validation_best_restart=float(best.restart),
            validation_ndcg10=float(best.ndcg),frozen_r030_validation_ndcg10=original,
            validation_difference=float(best.ndcg-original),primary_test_restart_unchanged=.3,
            new_test_metrics_computed=False))
    pd.DataFrame(winners).to_csv(out/'validation_only_grid_winners.csv',index=False)
    dump(out/'model_execution.json',dict(seconds=perf_counter()-start_all,all_added_models_completed=True))
    verify_existing()


def verify_existing():
    """Verify cached output without recomputing models or reopening NPZ per slot."""
    frozen=ROOT/'outputs/run_v2'
    out=HERE/'supplementary_validation'
    if (out/'verification.json').exists():
        raise SystemExit('Verification record already exists; preserve it.')
    begin=perf_counter()
    before=json.loads((HERE/'frozen_run_v2_before.json').read_text())
    other=json.loads((HERE/'existing_sources_before.json').read_text())
    per=pd.read_csv(out/'additional_per_user_validation.csv.gz')
    perseed=pd.read_csv(out/'additional_per_seed_validation.csv')
    assert set(per.stage)=={'validation'} and set(per.restart)==set(ADDED)
    assert len(per)==337320 and len(perseed)==180
    checked=0
    discounts=1/np.log2(np.arange(2,22))
    cumulative_discount=np.cumsum(discounts)
    for seed in SEEDS:
        p=frozen/f'seed_{seed}'
        ix=np.load(p/'splits/index.npz')
        artist_ids=ix['artist_ids']
        raw=sparse.load_npz(p/'cache/training_raw.npz')
        common=pd.read_csv(p/'audit/artist_training_statistics.csv').common_catalog.to_numpy(bool)
        split=pd.read_csv(p/'splits/interactions.csv.gz')
        val=split.loc[split.partition=='validation']
        tar=val.groupby('userID').artistID.apply(set).to_dict()
        for restart in ADDED:
            rec=np.load(out/f'validation_rankings_seed_{seed}_r_{restart:.2f}.npz')
            us,uids=rec['user_indices'],rec['user_ids']
            assert len(us)==1874 and set(uids)==set(tar)
            counts=np.array([len(tar[int(uid)]) for uid in uids])
            for catalog in ['common','full']:
                array=rec[catalog]
                valid=array>=0
                actual=artist_ids[np.maximum(array,0)]
                hits=np.array([[bool(ok and artist in tar[int(uid)]) for artist,ok in zip(row,mask)]
                    for uid,row,mask in zip(uids,actual,valid)])
                assert all(len(set(row[row>=0]))==sum(row>=0) for row in array)
                assert not np.asarray(raw[np.repeat(us,20),np.maximum(array.ravel(),0)]).ravel()[valid.ravel()].any()
                if catalog=='common':
                    assert common[array[valid]].all()
                cumulative_hits=np.cumsum(hits,axis=1)
                cumulative_dcg=np.cumsum(hits*discounts,axis=1)
                for k in [5,10,20]:
                    nh=cumulative_hits[:,k-1]
                    expected=np.column_stack([nh/k,nh/counts,nh>0,
                        cumulative_dcg[:,k-1]/cumulative_discount[np.minimum(k,counts)-1]])
                    rows=per.loc[(per.seed==seed)&(per.restart==restart)&(per.catalog==catalog)&(per.k==k)].sort_values('user_index')
                    assert np.array_equal(rows.user_index,us)
                    assert np.allclose(rows[['precision','recall','hit_rate','ndcg']],expected,atol=1e-13)
                    row=perseed.loc[(perseed.seed==seed)&(perseed.restart==restart)&(perseed.catalog==catalog)&(perseed.k==k)].iloc[0]
                    assert np.allclose(row[['precision','recall','hit_rate','ndcg']].to_numpy(float),expected.mean(axis=0),atol=1e-13)
                    unique=np.unique(array[:,:k][array[:,:k]>=0]).size
                    assert row.unique_recommended_artists==unique
                    assert np.isclose(row.catalog_coverage,unique/(common.sum() if catalog=='common' else len(artist_ids)))
                    checked+=expected.size
        print(f'Independently verified all added validation metrics: seed {seed}',flush=True)
    diagnostics=pd.read_csv(out/'stationary_diagnostics.csv')
    reference=pd.read_csv(out/'networkx_reference.csv')
    assert diagnostics.max_stationary_residual.max()<1e-9 and diagnostics.max_mass_error.max()<1e-9
    assert reference.max_artist_abs_error.max()<1e-9
    after=fingerprint(frozen)
    assert before==after,'Frozen primary output changed'
    assert all(hashlib.sha256((ROOT.parent/p).read_bytes()).hexdigest()==v for p,v in other.items())
    dump(out/'verification.json',dict(passed=True,additional_seed_restart_pairs=30,evaluation_users_per_split=1874,
        new_per_user_rows=len(per),independent_metric_values_checked=checked,
        no_new_test_metrics=True,original_grid_loaded_from_frozen_validation=True,
        frozen_run_files_preserved=len(before),frozen_run_hashes_unchanged=True,existing_sources_unchanged=True,
        max_stationary_residual=float(diagnostics.max_stationary_residual.max()),
        max_probability_mass_error=float(diagnostics.max_mass_error.max()),
        max_networkx_abs_error=float(reference.max_artist_abs_error.max()),
        recorded_prepare_solve_rank_seconds=float(pd.read_csv(out/'runtime.csv').seconds.sum()),
        verification_seconds=perf_counter()-begin))
    print('Supplementary validation and frozen-file verification complete.',flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true',help='Verify cached completed model outputs without refitting')
    args=parser.parse_args()
    verify_existing() if args.verify_only else run()
