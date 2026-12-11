"""Portable paths, frozen-data loading, and preservation for the extension."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from scipy import sparse

EXT=Path(__file__).resolve().parents[1]
REC=EXT.parents[1]
DATA=REC.parent
FROZEN=REC/'outputs/run_v2'
REFINEMENT=REC/'refinements/final_scientific_v1'
sys.dont_write_bytecode=True
sys.path.insert(0,str(REC))

SEEDS=[42,43,44,45,46]
KS=[5,10,20]
LABELS=dict(M1='Degree popularity',M2='Strength popularity',M3='PPR (frozen r=0.30)',M4='TF-IDF cosine',
    M5='Collaborative RCR',M6='Social P_F R',M7='Semantic R P_AT P_TA',M8='Global heterogeneous hybrid',
    M9='Friendship-group adaptive hybrid',CF='Collaborative + social',CS='Collaborative + semantic',FS='Social + semantic')
MAIN=[f'M{i}' for i in range(1,10)]
COMPONENTS=['M5','M6','M7']
BASELINES=dict(M1='degree',M2='strength',M3='ppr',M4='content')
GROUPS=['zero (0)','low (1–5)','medium (6–15)','high (16+)']
CONFIG=dict(seeds=SEEDS,k=KS,primary_metric='NDCG@10',catalog='frozen common catalog only',
    splits='reuse saved run_v2 partitions verbatim; no split generator',listening='symmetric log1p',
    semantics='frozen training-linked unique-tagger smooth TF-IDF with L2 artist vectors as nonnegative edge weights',
    friendship='undirected binary OR of observed edges; reciprocal raw table verified',
    friendship_time='no friendship timestamps; assume snapshot side information available with training data',
    simplex_step=.1,weight_tie='lexicographic descending (collaborative, social, semantic)',
    component_normalization='filter common catalog and training history, remove nonpositive/nonfinite, then eligible-row L1',
    missing_component='renormalize positively weighted available components; empty if none available',
    adaptive='validation-selected same 66 weights independently within fixed friendship groups 0,1–5,6–15,16+',
    adaptive_empty_group='inherit global validation weights; record event',
    diversity='exact all unordered evaluated-user pairs; two empty lists distance0, one empty distance1',
    bootstrap_replicates=5000,bootstrap_seed=20261203,blas_threads=4,exploratory=True,
    original_primary_and_refinement='read-only',implementation_version=1)


def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=lambda x:x.item() if hasattr(x,'item') else str(x)),encoding='utf-8')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def protected_snapshot():
    paths=[p for p in REC.rglob('*') if p.is_file() and not p.is_relative_to(EXT)]
    paths += [p for p in DATA.iterdir() if p.is_file()]
    return {p.relative_to(DATA).as_posix():dict(bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(paths)}


def verify_preserved(before):
    after=protected_snapshot()
    assert before==after,'Protected original files or file names changed'
    return len(before)


def friend_group(degree):
    d=np.asarray(degree)
    return np.select([d==0,(d>=1)&(d<=5),(d>=6)&(d<=15)],GROUPS[:3],default=GROUPS[3])


def load_split(seed):
    p=FROZEN/f'seed_{seed}'
    with np.load(p/'splits/index.npz') as z:
        ids=z['user_ids'];items=z['artist_ids'];partition=z['partition']
    with np.load(p/'recommendations/ppr.npz') as z:
        users=z['user_indices']
    edges=pd.read_csv(p/'splits/interactions.csv.gz')
    assert np.array_equal(edges.partition,np.choose(partition,['train','validation','test']))
    assert len(users)==1874
    raw=sparse.load_npz(p/'cache/training_raw.npz').tocsr()
    stats=pd.read_csv(p/'audit/artist_training_statistics.csv')
    assert np.array_equal(items,stats.artistID)
    common=stats.common_catalog.to_numpy(bool)
    catalog=np.flatnonzero(common)
    global_to_local=np.full(len(items),-1,dtype=int);global_to_local[catalog]=np.arange(len(catalog))
    uidlookup=pd.Index(ids);ailookup=pd.Index(items)
    targets={}
    for stage in ['validation','test']:
        held=edges.loc[edges.partition==stage]
        u=uidlookup.get_indexer(held.userID);i=ailookup.get_indexer(held.artistID)
        assert not np.asarray(raw[u,i]).ravel().any()
        mapping=pd.DataFrame(dict(u=u,i=i)).groupby('u').i.apply(list).to_dict()
        counts=np.array([len(mapping[int(x)]) for x in users])
        relevance=np.zeros((len(users),len(catalog)),bool)
        for j,x in enumerate(users):
            local=global_to_local[mapping[int(x)]];local=local[local>=0]
            relevance[j,local]=True
        targets[stage]=dict(global_indices=mapping,counts=counts,relevance=relevance)
    sizes=edges.groupby('userID').size().reindex(ids).to_numpy()
    activity=np.where(sizes[users]<40,'10–39 artists',np.where(sizes[users]<50,'40–49 artists','50 artists'))
    assert np.array_equal((np.diff(sparse.load_npz(p/'cache/tfidf.npz').indptr)>0)&(stats.degree.to_numpy()>0),common)
    return dict(seed=seed,path=p,raw=raw,users=users,user_ids=ids,items=items,partition=partition,edges=edges,
        common=common,catalog=catalog,catalog_ids=items[catalog],global_to_local=global_to_local,
        targets=targets,stats=stats,activity=activity,
        features=sparse.load_npz(p/'cache/tfidf.npz').tocsr(),counts=sparse.load_npz(p/'cache/tag_counts.npz').tocsr())
