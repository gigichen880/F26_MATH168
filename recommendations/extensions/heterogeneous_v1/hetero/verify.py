"""Independent checks of saved scores, all metrics, selectors, and preservation."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy import sparse
from .common import EXT,FROZEN,SEEDS,KS,MAIN,COMPONENTS,BASELINES,GROUPS,dump,digest,load_split,verify_preserved,friend_group
from .models import weight_grid


def independent_metrics(recs,relevance,counts,k):
    hits=np.array([[(i>=0 and relevance[j,i]) for i in row[:k]] for j,row in enumerate(recs)],float)
    n=hits.sum(axis=1);discount=1/np.log2(np.arange(2,k+2))
    denominator=np.array([sum(discount[:min(k,int(m))]) for m in counts])
    return np.column_stack([n/k,n/counts,(n>0).astype(float),(hits*discount).sum(axis=1)/denominator])


def independent_jaccard_mean(recs,k):
    n=len(recs);rr=recs[:,:k];m=int(rr.max())+1
    valid=rr>=0
    incidence=sparse.csr_matrix((np.ones(valid.sum(),dtype=np.int16),
        (np.repeat(np.arange(n),k)[valid.ravel()],rr[valid])),shape=(n,max(m,1)))
    intersection=(incidence@incidence.T).toarray()
    sizes=valid.sum(axis=1);ii,jj=np.triu_indices(n,k=1)
    ints=intersection[ii,jj];union=sizes[ii]+sizes[jj]-ints
    distance=np.zeros(len(ii),float)
    np.divide(union-ints,union,out=distance,where=union>0)
    return float(distance.mean())


def run(out):
    out=Path(out).resolve()
    assert (out/'experiment_complete.json').exists()
    result=out/'verification'
    if result.exists():raise SystemExit('Verification output exists; preserve it.')
    result.mkdir()
    protected=json.loads((out/'preservation_before.json').read_text(encoding='utf-8'))
    nprotected=verify_preserved(protected)
    source=json.loads((out/'experiment_source_sha256.json').read_text(encoding='utf-8'))
    assert all(digest(EXT/name)==value for name,value in source.items())
    degree=pd.read_csv(out/'audit/friendship_users.csv').degree.to_numpy()
    groups=friend_group(degree)
    agreement=[];checks=[];metric_values=0;validation_values=0;slots=0;diversity_checks=[]
    fields=['precision','recall','hit_rate','ndcg']
    for seed in SEEDS:
        p=out/f'seed_{seed}';s=load_split(seed);users=s['users'];n=len(users)
        with np.load(p/'recommendations/top20_local.npz') as z:
            assert np.array_equal(z['user_indices'],users)
            ranks={m:z[m] for m in MAIN+['CF','CS','FS']}
        per=pd.read_csv(p/'metrics/per_user.csv.gz');summ=pd.read_csv(p/'metrics/per_seed.csv')
        components=np.load(p/'cache/eligible_l1_components.npy',mmap_mode='r')
        assert components.shape==(3,n,len(s['catalog']))
        assert np.isfinite(components).all() and components.min()>=0
        sums=components.sum(axis=2);available=sums.T>0
        assert np.allclose(sums[sums>0],1,atol=1e-12)
        seen=(s['raw'][users][:,s['catalog']]>0).toarray()
        assert not components[:,seen].any()
        # Check each cached transition and direct path scoring for outcome-blind users.
        matrices={name:sparse.load_npz(p/f'cache/{name}.npz') for name in ['R','C','PF','PAT','PTA']}
        for name,m in matrices.items():
            row=np.asarray(m.sum(axis=1)).ravel();active=np.diff(m.indptr)>0
            assert np.allclose(row[active],1,atol=1e-12) and not row[~active].any()
            assert np.isfinite(m.data).all() and (m.data>=0).all()
        selected_users=np.array([0,n//2,n-1])
        us=users[selected_users]
        direct=[((matrices['R'][us]@matrices['C'])@matrices['R'][:,s['catalog']]).toarray(),
            (matrices['PF'][us]@matrices['R'][:,s['catalog']]).toarray(),
            ((matrices['R'][us]@matrices['PAT'])@matrices['PTA'][:,s['catalog']]).toarray()]
        for j,x in enumerate(direct):
            x[seen[selected_users]]=0;total=x.sum(axis=1)
            for row in range(len(x)):
                if total[row]>0:x[row]/=total[row]
            assert np.allclose(x,components[j,selected_users],atol=1e-12)
        # Full validation landscape verified independently, before selector checks.
        with np.load(p/'cache/validation_grid.npz') as z:
            grid=z['weights'];ndcg=z['ndcg10'];recall=z['recall10'];grid_ranks=z['rankings_local']
        assert np.array_equal(grid,weight_grid()) and grid.shape==(66,3)
        val=s['targets']['validation']
        for index in range(66):
            values=independent_metrics(grid_ranks[index],val['relevance'],val['counts'],10)
            assert np.allclose(values[:,3],ndcg[index],atol=1e-13)
            assert np.allclose(values[:,1],recall[index],atol=1e-13)
            validation_values+=2*n
        selected=pd.read_csv(p/'selected_weights.csv')
        mean=ndcg.mean(axis=1);constraints={'M8':np.arange(66),'CF':np.flatnonzero(grid[:,2]==0),
            'CS':np.flatnonzero(grid[:,1]==0),'FS':np.flatnonzero(grid[:,0]==0)}
        for model,candidates in constraints.items():
            best=int(candidates[np.argmax(mean[candidates])])
            row=selected.loc[selected.model==model].iloc[0]
            assert row.grid_index==best and np.array_equal(grid[best],row[['alpha','beta','gamma']].to_numpy(float))
            assert np.array_equal(ranks[model],grid_ranks[best])
        adapt=pd.read_csv(p/'adaptive_group_weights.csv');m9indices=np.zeros(n,int)
        for group in GROUPS:
            mask=groups[users]==group;row=adapt.loc[adapt.friend_group==group].iloc[0]
            expected=int(np.argmax(ndcg[:,mask].mean(axis=1))) if mask.any() else int(selected.loc[selected.model=='M8','grid_index'].iloc[0])
            assert row.grid_index==expected and row.users==mask.sum()
            m9indices[mask]=expected
        assert np.array_equal(ranks['M9'],grid_ranks[m9indices,np.arange(n)])
        effective=pd.read_csv(p/'diagnostics/effective_hybrid_weights.csv.gz')
        for model in ['M8','M9','CF','CS','FS']:
            e=effective.loc[effective.model==model].sort_values('user_index')
            w=e[['alpha','beta','gamma']].to_numpy(float)
            expected=w*available;mass=expected.sum(axis=1)
            np.divide(expected,mass[:,None],out=expected,where=mass[:,None]>0)
            assert np.allclose(e[['effective_alpha','effective_beta','effective_gamma']],expected,atol=1e-13)
            assert np.array_equal(e['empty'],mass==0)
        # Ranking spot checks use an independent complete lexicographic sort.
        for model in COMPONENTS+['M8','M9','CF','CS','FS']:
            for j in selected_users:
                if model in COMPONENTS:
                    score=np.array(components[COMPONENTS.index(model),j])
                else:
                    e=effective.loc[(effective.model==model)&(effective.user_index==users[j])].iloc[0]
                    w=e[['effective_alpha','effective_beta','effective_gamma']].to_numpy(float)
                    score=np.sum(w[:,None]*components[:,j],axis=0)
                eligible=np.flatnonzero(score>0)
                expected=eligible[np.lexsort((s['catalog_ids'][eligible],-score[eligible]))][:20]
                assert np.array_equal(ranks[model][j][ranks[model][j]>=0],expected),(seed,model,j)
        for model,r in ranks.items():
            valid=r>=0
            assert (r[valid]<len(s['catalog'])).all()
            assert not seen[np.arange(n)[:,None],np.maximum(r,0)][valid].any()
            assert all(len(set(row[row>=0]))==sum(row>=0) for row in r)
            slots+=int(valid.sum())
            for stage in ['validation','test']:
                target=s['targets'][stage]
                for k in KS:
                    rows=per.loc[(per.model==model)&(per.stage==stage)&(per.k==k)].sort_values('user_index')
                    assert np.array_equal(rows.user_index,users)
                    expected=independent_metrics(r,target['relevance'],target['counts'],k)
                    assert np.allclose(rows[fields],expected,atol=1e-13)
                    metric_values+=expected.size
                    row=summ.loc[(summ.model==model)&(summ.stage==stage)&(summ.k==k)].iloc[0]
                    assert np.allclose(row[fields].to_numpy(float),expected.mean(axis=0),atol=1e-13)
                    union=len(np.unique(r[:,:k][r[:,:k]>=0]))
                    assert row.unique_recommended_artists==union and np.isclose(row.catalog_coverage,union/len(s['catalog']))
                    if stage=='test':
                        assert np.isclose(rows.inter_user_jaccard_distance.mean(),row.inter_user_jaccard_distance)
                        assert row.unordered_user_pairs==n*(n-1)//2
                if stage=='test' and model in ['M1','M5','M8']:
                    value=independent_jaccard_mean(r,10)
                    row=summ.loc[(summ.model==model)&(summ.stage==stage)&(summ.k==10)].iloc[0]
                    assert np.isclose(value,row.inter_user_jaccard_distance,atol=1e-12)
                    diversity_checks.append(dict(seed=seed,model=model,k=10,exact_unordered_pairs=n*(n-1)//2,verified_mean=value))
        old=pd.read_csv(s['path']/'metrics/per_user.csv.gz')
        old=old.loc[old.catalog=='common']
        for model,name in BASELINES.items():
            left=old.loc[old.model==name].sort_values(['stage','k','user_index'])
            right=per.loc[per.model==model].sort_values(['stage','k','user_index'])
            cols=fields+['completion','slot_fill','avg_popularity','long_tail_proportion']
            assert np.allclose(left[cols],right[cols],atol=1e-12,equal_nan=True)
            agreement.append(dict(seed=seed,model=model,compared_user_metric_values=left[cols].size,matched=True))
        checks.append(dict(seed=seed,users=n,all_66_grid_points_verified=True,selected_on_validation=True,
            adaptive_groups_verified=True,all_saved_metrics_verified=True,filtered_and_normalized=True))
        print(f'Verified heterogeneous seed {seed}',flush=True)
    allper=pd.read_csv(out/'metrics/per_user_all.csv.gz')
    bootstrap=pd.read_csv(out/'metrics/paired_cluster_bootstrap.csv')
    q=allper.loc[(allper.stage=='test')&(allper.k==10)]
    for metric in ['ndcg','recall']:
        pivot=q.pivot(index=['seed','user_index'],columns='model',values=metric)
        for row in bootstrap.loc[bootstrap.metric==metric].itertuples():
            delta=(pivot[row.model]-pivot[row.reference]).groupby('user_index').mean()
            assert len(delta)==1874 and np.isclose(delta.mean(),row.mean_difference,atol=1e-13)
            if (row.model,row.reference) in [('M5','M3'),('M8','M3'),('M9','M8')]:
                rng=np.random.default_rng(20261203);x=delta.to_numpy();means=[]
                for i in range(50):means.extend(x[rng.integers(0,len(x),size=(100,len(x)))].mean(axis=1))
                lower,upper=np.quantile(means,[.025,.975])
                assert np.allclose([lower,upper],[row.ci_low,row.ci_high],atol=1e-12)
    pd.DataFrame(agreement).to_csv(result/'frozen_baseline_agreement.csv',index=False)
    pd.DataFrame(diversity_checks).to_csv(result/'independent_exact_jaccard_checks.csv',index=False)
    report=dict(passed=True,protected_original_files_unchanged=verify_preserved(protected),
        primary_and_refinement_preserved=True,core_experiment_sources_unchanged=True,
        independently_recomputed_accuracy_values=metric_values,
        independently_recomputed_validation_landscape_values=validation_values,
        recommendation_slots_checked=slots,exact_jaccard_cases_verified=len(diversity_checks),
        exact_user_pairs_per_model_seed_k=1874*1873//2,
        baseline_user_level_comparisons=len(agreement),bootstrap_key_intervals_reproduced=6,
        seed_checks=checks,issues=[])
    dump(result/'verification.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=EXT/'outputs/run_h1')
    run(p.parse_args().output)
