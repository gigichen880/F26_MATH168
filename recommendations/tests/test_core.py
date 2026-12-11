import numpy as np
import pandas as pd
from scipy import sparse
from src.preprocessing import split_edges, training_tags, Dataset
from src.popularity import rank_positive, popularity_scores
from src.evaluation import ranking_metrics, paired_cluster_bootstrap
from src.personalized_pagerank import BipartitePPR, networkx_check
from src.content_based import fit_features, cosine_neighbors, truncate_neighbors, content_scores, user_profiles


def test_exact_metrics_and_short_lists():
    m=ranking_metrics([2,4,1],[1,2],5)
    assert m['precision']==.4 and m['recall']==1 and m['hit_rate']==1
    assert np.isclose(m['ndcg'],(1+1/np.log2(4))/(1+1/np.log2(3)))
    assert ranking_metrics([], [1], 10)['ndcg']==0
    assert ranking_metrics([1], [1,2,3], 10)['precision']==.1
    assert ranking_metrics([1], [1,2,3], 10)['recall']==1/3


def test_candidates_seen_ties_and_nonpositive():
    s=np.array([1.,3.,3.,0.,-1.,2.])
    ids=np.array([7,10,8,5,1,9])
    assert rank_positive(s,ids,np.ones(6,bool),[2],20).tolist()==[1,5,0]
    assert rank_positive(s,ids,np.ones(6,bool),[],1).tolist()==[2]
    assert rank_positive(s,ids,np.array([1,0,0,0,0,1]),[],20).tolist()==[5,0]


def test_splits_complete_disjoint_deterministic_and_background():
    e=pd.DataFrame(dict(userID=[3]*50+[5]*10+[7]*9,artistID=list(range(50))+list(range(10))+list(range(9))))
    p=split_edges(e,42)
    assert np.array_equal(p,split_edges(e,42))
    assert not np.array_equal(p,split_edges(e,43))
    assert np.bincount(p[:50]).tolist()==[40,5,5]
    assert np.bincount(p[50:60]).tolist()==[8,1,1]
    assert not p[60:].any()


def test_popularity_raw_strength_vs_degree():
    raw=sparse.csr_matrix([[100,1,0],[0,2,4]])
    p=popularity_scores(raw)
    assert p['degree'].tolist()==[1,2,1]
    assert p['strength'].tolist()==[100,3,4]


def test_train_only_tags_unique_users():
    e=pd.DataFrame(dict(userID=[1,1,2,2],artistID=[10,11,10,12]))
    tags=pd.DataFrame(dict(userID=[1,1,1,2,2,1],artistID=[10,10,11,10,12,99],tagID=[5,5,5,5,6,6]))
    data=Dataset(e,tags,pd.DataFrame(),pd.DataFrame(dict(tagID=[5,6])),np.array([1,2]),np.array([10,11,12]),{})
    c,allowed,_=training_tags(data,np.array([0,2,0,1]))
    assert c.toarray().tolist()==[[2.,0.],[0.,0.],[0.,0.]]
    assert len(allowed)==2


def test_ppr_exact_agrees_networkx_and_conserves_mass():
    raw=sparse.csr_matrix([[8.,2.,0.,0.],[0.,3.,4.,0.],[0.,0.,0.,2.]])
    for mode in ['log','raw','user_normalized']:
        p=BipartitePPR(raw,mode).solve(.15)
        checks=networkx_check(p,[0,1,2])
        assert max(x['max_artist_abs_error'] for x in checks)<1e-10
        scores=np.vstack([v for _,v in p.score_batches([0,1,2])])
        assert scores[0,3]==scores[2,0]==0
        assert np.allclose(scores.sum(axis=1),(1-.15)/(2-.15))
        assert p.H[0,0]>p.H[0,1]
        assert p.diagnostics['max_stationary_residual']<1e-12


def test_normalized_symmetric_edges_change_artist_transition_only():
    raw=sparse.csr_matrix([[100.,2.],[1.,2.]])
    p=BipartitePPR(raw,'log'); q=BipartitePPR(raw,'user_normalized')
    assert np.allclose(p.R.toarray(),q.R.toarray())
    assert not np.allclose(p.C.toarray(),q.C.toarray())


def test_tfidf_cosine_top_neighbors_and_profile_formula():
    counts=sparse.csr_matrix([[2.,0.],[1.,0.],[0.,3.],[1.,1.],[0.,0.]])
    v,usable,idf=fit_features(counts)
    assert usable.tolist()==[1,1,1,1,0]
    assert np.allclose(np.asarray(v.power(2).sum(axis=1)).ravel()[:4],1)
    ids=np.array([10,11,12,13,14])
    neighbors=cosine_neighbors(v,ids,3,block_size=2)
    assert not neighbors.diagonal().any()
    assert np.isclose(neighbors[0,1],1)
    assert neighbors[0,2]==0
    small=truncate_neighbors(neighbors,ids,1)
    assert np.diff(small.indptr).max()<=1
    raw=sparse.csr_matrix([[8.,1.,0.,0.,0.]])
    scores=content_scores(raw,neighbors).toarray()
    q=user_profiles(raw).toarray()
    assert np.allclose(scores,q @ neighbors.toarray())
    assert np.isclose(q[0,0],np.log(9)/(np.log(9)+np.log(2)))


def test_unrecommendable_targets_remain_in_denominator():
    m=ranking_metrics([1],[1,999],10)
    assert m['recall']==.5
    assert np.isclose(m['ndcg'],1/(1+1/np.log2(3)))


def test_cluster_bootstrap_keeps_repeated_user_observations():
    rows=[]
    for seed in range(5):
        for u in range(3):
            for model,score in [('degree',.1),('strength',.2),('ppr',.3),('content',.05)]:
                rows.append(dict(seed=seed,user_index=u,model=model,catalog='common',stage='test',k=10,ndcg=score,recall=score))
    result=paired_cluster_bootstrap(pd.DataFrame(rows),100)
    row=result.query("metric=='ndcg' and model=='ppr' and baseline=='degree'").iloc[0]
    assert row.users==3 and np.isclose(row.difference,.2)
    assert np.isclose(row.ci_low,.2) and np.isclose(row.ci_high,.2)
