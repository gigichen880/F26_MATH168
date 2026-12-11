"""Independent artifact checks, including direct recomputation of every metric."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy import sparse
from .preprocessing import load_data, dump_json, hashes, training_tags


def verify(out,data_dir):
    data=load_data(data_dir)
    original=json.loads((out/'data_audit.json').read_text(encoding='utf-8'))
    assert hashes(data_dir)==original['raw_sha256']
    checks=[]
    checked_metrics=0; checked_recommendations=0
    for seed in [42,43,44,45,46]:
        p=out/f'seed_{seed}'
        index=np.load(p/'splits/index.npz')
        part=index['partition']
        assert np.array_equal(index['artist_ids'],data.items)
        assert np.array_equal(index['user_ids'],data.users)
        split=pd.read_csv(p/'splits/interactions.csv.gz')
        assert np.array_equal(split[['userID','artistID','weight']],data.edges[['userID','artistID','weight']])
        assert np.array_equal(split.partition,np.choose(part,['train','validation','test']))
        raw=sparse.load_npz(p/'cache/training_raw.npz')
        held=data.edges.loc[part!=0]
        assert not np.asarray(raw[held.u.to_numpy(),held.i.to_numpy()]).any()
        train=data.edges.loc[part==0]
        degree=np.bincount(train.i,minlength=len(data.items))
        strength=np.bincount(train.i,weights=train.weight,minlength=len(data.items))
        artist=pd.read_csv(p/'audit/artist_training_statistics.csv')
        assert np.array_equal(artist.degree,degree)
        assert np.array_equal(artist.strength,strength)
        counts,allowed,_=training_tags(data,part)
        saved=sparse.load_npz(p/'cache/tag_counts.npz')
        assert (counts!=saved).nnz==0
        v=sparse.load_npz(p/'cache/tfidf.npz')
        norms=np.asarray(v.power(2).sum(axis=1)).ravel()
        assert np.allclose(norms[norms>0],1)
        c=sparse.load_npz(p/'cache/cosine_top200.npz')
        assert c.diagonal().sum()==0 and np.diff(c.indptr).max()<=200
        assert c.data.min()>0 and c.data.max()<=1+1e-12
        n=data.edges.groupby('u').size()
        expected_users=n[n>=10].index.to_numpy()
        seen_by_user=train.groupby('u').i.apply(set).to_dict()
        targets_by_stage={stage:data.edges.loc[part==value].groupby('u').i.apply(set).to_dict() for stage,value in [('test',2),('validation',1)]}
        for u,g in data.edges.groupby('u'):
            pp=part[g.index]
            if len(g)<10:
                assert not pp.any()
            else:
                assert sum(pp==1)>=1 and sum(pp==2)>=1 and sum(pp==0)>=1
        metrics=pd.read_csv(p/'metrics/per_user.csv.gz')
        mi=metrics.set_index(['model','catalog','stage','user_index','k'])
        common=artist.common_catalog.to_numpy(bool)
        for model in ['degree','strength','ppr','content','ppr_raw','ppr_user_normalized']:
            ranks=np.load(p/f'recommendations/{model}.npz')
            assert np.array_equal(ranks['user_indices'],expected_users)
            for catalog in ['common','full']:
                for u,r in zip(expected_users,ranks[catalog]):
                    rr=r[r>=0].tolist()
                    assert len(rr)==len(set(rr)) and len(rr)<=20
                    seen=seen_by_user[u]
                    assert not seen.intersection(rr)
                    if catalog=='common':
                        assert common[rr].all()
                    checked_recommendations+=len(rr)
                    for stage,value in [('test',2),('validation',1)]:
                        target=targets_by_stage[stage][u]
                        for k in [5,10,20]:
                            row=mi.loc[(model,catalog,stage,u,k)]
                            got=rr[:k]
                            hit_ranks=[j for j,i in enumerate(got,1) if i in target]
                            expected=dict(precision=len(hit_ranks)/k,recall=len(hit_ranks)/len(target),hit_rate=float(bool(hit_ranks)),
                                ndcg=sum(1/np.log2(j+1) for j in hit_ranks)/sum(1/np.log2(j+1) for j in range(1,min(k,len(target))+1)))
                            for metric,val in expected.items():
                                assert np.isclose(row[metric],val,atol=1e-13)
                                checked_metrics+=1
                            assert row.targets==len(target) and row.returned==len(got)
        diagnostics=pd.read_csv(p/'audit/ppr_diagnostics.csv')
        assert diagnostics.max_mass_error.max()<1e-9
        assert diagnostics.max_stationary_residual.max()<1e-9
        assert diagnostics.min_user_probability.min()>-1e-11
        nx=json.loads((p/'audit/networkx_reference.json').read_text())
        assert max(x['max_artist_abs_error'] for x in nx)<1e-9
        tune=pd.read_csv(p/'metrics/validation_tuning.csv')
        for mode,model in [('log','ppr'),('raw','ppr_raw'),('user_normalized','ppr_user_normalized')]:
            grid=tune.query("family=='ppr' and mode==@mode").sort_values(['validation_ndcg10','parameter'],ascending=[False,True])
            chosen=json.loads((p/f'audit/selected_{model}.json').read_text())
            assert chosen['restart']==grid.iloc[0].parameter
        checks.append(dict(seed=seed,all_users_retained=True,split_edges_disjoint=True,training_tags_only=True,
            metrics_recomputed=True,recommendations_filtered=True,ppr_residual_pass=True,networkx_reference_pass=True))
        print(f'Verified seed {seed}',flush=True)
    seed=pd.read_csv(out/'metrics/per_seed_all.csv')
    per=pd.read_csv(out/'metrics/per_user_all.csv.gz')
    recomputed=per.groupby(['seed','model','catalog','stage','k'])[['precision','recall','ndcg','hit_rate']].mean().sort_index()
    actual=seed.set_index(['seed','model','catalog','stage','k'])[recomputed.columns].sort_index()
    assert np.allclose(recomputed,actual,atol=1e-13)
    result=dict(passed=True,raw_sha256_unchanged=True,seeds=checks,
        independently_recomputed_accuracy_values=checked_metrics,recommendation_slots_checked=checked_recommendations,
        aggregate_means_verified=True,issues=[])
    dump_json(out/'reports/verification.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--data-dir',type=Path,default=Path(__file__).resolve().parents[2])
    args=parser.parse_args()
    print(json.dumps(verify(args.output,args.data_dir),indent=2))
