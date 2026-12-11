"""Audit added relationships before recommendation evaluation."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.preprocessing import normalize
from .common import EXT,REC,DATA,FROZEN,SEEDS,CONFIG,dump,protected_snapshot,verify_preserved,load_split,friend_group


def friendship(users):
    f=pd.read_csv(DATA/'user_friends.dat',sep='\t')
    index=pd.Index(users);i=index.get_indexer(f.userID);j=index.get_indexer(f.friendID)
    assert (i>=0).all() and (j>=0).all(),'Unknown friendship endpoint must be resolved explicitly'
    assert not (i==j).any(),'Self friendships are not silently removed'
    g=sparse.csr_matrix((np.ones(len(i)),(i,j)),shape=(len(users),len(users)))
    g.data[:]=1
    asymmetric=(g!=g.T).nnz
    g=g.maximum(g.T).tocsr()
    degree=np.asarray(g.sum(axis=1)).ravel()
    n,labels=connected_components(g,directed=False)
    audit=dict(raw_rows=len(f),duplicate_directed_rows=int(f.duplicated().sum()),self_links=int((i==j).sum()),
        asymmetric_entries_before_OR=int(asymmetric),all_raw_edges_reciprocal=asymmetric==0,
        undirected_edges=g.nnz//2,with_friends=int((degree>0).sum()),without_friends=int((degree==0).sum()),
        components=int(n),largest_component=int(np.bincount(labels).max()),
        degree_quantiles=dict(zip(['min','q25','median','q75','q90','q95','max'],np.quantile(degree,[0,.25,.5,.75,.9,.95,1]))),
        temporal_assumption='No friendship timestamps. Observed social snapshot assumed available with training; not established as historically prior to test listening.')
    return g,degree,labels,audit


def run(out):
    out=Path(out)
    if out.exists():
        raise SystemExit('Output exists; use an additive new run path')
    (out/'audit').mkdir(parents=True)
    dump(out/'preservation_before.json',protected_snapshot())
    dump(out/'configuration.json',CONFIG)
    first=load_split(42)
    g,degree,components,summary=friendship(first['user_ids'])
    sparse.save_npz(out/'audit/friendship_binary.npz',g)
    pd.DataFrame(dict(userID=first['user_ids'],degree=degree,friend_group=friend_group(degree),component=components)).to_csv(out/'audit/friendship_users.csv',index=False)
    dump(out/'audit/friendship.json',summary)
    # Fixed uniform nonfriend sample, without replacement; all actual friend pairs.
    ii,jj=np.triu_indices(len(degree),k=1)
    isfriend=np.asarray(g[ii,jj]).ravel()>0
    friend=np.flatnonzero(isfriend)
    choices=np.random.default_rng(20261203).choice(np.flatnonzero(~isfriend),size=len(friend),replace=False)
    selected=np.r_[friend,choices];kind=np.array(['friend']*len(friend)+['nonfriend']*len(choices))
    pd.DataFrame(dict(userID=first['user_ids'][ii[selected]],other_userID=first['user_ids'][jj[selected]],kind=kind)).to_csv(out/'audit/friend_nonfriend_pairs.csv.gz',index=False)
    similarity=[];coverage=[]
    from src.preprocessing import load_data,training_tags
    data=load_data(DATA)
    for seed in SEEDS:
        split=first if seed==42 else load_split(seed)
        raw=split['raw'];x=raw.copy();x.data=np.log1p(x.data);x=normalize(x,axis=1)
        cosine=np.asarray(x[ii[selected]].multiply(x[jj[selected]]).sum(axis=1)).ravel()
        pd.DataFrame(dict(seed=seed,kind=kind,cosine=cosine)).to_csv(out/f'audit/friend_nonfriend_similarity_seed_{seed}.csv.gz',index=False)
        for label in ['friend','nonfriend']:
            values=cosine[kind==label]
            similarity.append(dict(seed=seed,pair_type=label,pairs=len(values),mean_cosine=float(values.mean()),median_cosine=float(np.median(values))))
        counts,allowed,tags=training_tags(data,split['partition'])
        assert (counts!=split['counts']).nnz==0
        degree_a=split['stats'].degree.to_numpy()
        features=split['features'];norms=np.asarray(features.power(2).sum(axis=1)).ravel()
        assert np.allclose(norms[norms>0],1,atol=1e-12)
        coverage.append(dict(seed=seed,users=raw.shape[0],artists=raw.shape[1],tags=features.shape[1],
            evaluated_users=len(split['users']),common_catalog_artists=len(split['catalog']),
            users_without_training_edges=int((np.diff(raw.indptr)==0).sum()),
            training_cold_artists=int((degree_a==0).sum()),artists_without_tag_features=int((np.diff(features.indptr)==0).sum()),
            unused_tag_nodes=int((np.asarray(features.sum(axis=0)).ravel()==0).sum()),
            retained_training_pair_tag_assignments=len(allowed),retained_heldout_pair_tags=0,
            users_without_friends=int((degree[split['users']]==0).sum()),
            users_without_tagged_training_artists=int((np.asarray((raw[:,split['common']]>0).sum(axis=1)).ravel()[split['users']]==0).sum())))
    pd.DataFrame(similarity).to_csv(out/'audit/friend_nonfriend_similarity_summary.csv',index=False)
    pd.DataFrame(coverage).to_csv(out/'audit/coverage_and_isolates.csv',index=False)
    audit=dict(dataset=data.audit,friendship=summary,
        friend_similarity=float(pd.DataFrame(similarity).query("pair_type=='friend'").mean_cosine.mean()),
        sampled_nonfriend_similarity=float(pd.DataFrame(similarity).query("pair_type=='nonfriend'").mean_cosine.mean()),
        interpretation='Uncontrolled training-vector association, not causal social influence. Fixed pairs reused across splits, not independent replications.',
        original_files_verified=verify_preserved(json.loads((out/'preservation_before.json').read_text())))
    dump(out/'audit/complete.json',audit)
    print(json.dumps({k:audit[k] for k in ['friendship','friend_similarity','sampled_nonfriend_similarity','original_files_verified']},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=EXT/'outputs/run_h1')
    run(p.parse_args().output)
