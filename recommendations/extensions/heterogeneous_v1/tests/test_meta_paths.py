import numpy as np
from scipy import sparse
from hetero.models import row_normalize,transitions,component_scores,eligible_l1,combine,weight_grid,choose_weight,topk,validation_metrics
from hetero.evaluation import pairwise_diversity


def test_sparse_paths_equal_hand_matrix_products_and_mass():
    raw=sparse.csr_matrix([[3.,1.,0.],[0.,2.,5.],[0.,0.,4.]])
    friend=sparse.csr_matrix([[0,1,0],[1,0,0],[0,0,0]])
    tags=sparse.csr_matrix([[1.,0.],[1.,1.],[0.,0.]])
    t=transitions(raw,friend,tags)
    r,c,pf,pat,pta=[t[k].toarray() for k in ['R','C','PF','PAT','PTA']]
    got=dict(component_scores(t,np.arange(3),np.arange(3)))
    assert np.allclose(got['M5'],r@c@r)
    assert np.allclose(got['M6'],pf@r)
    assert np.allclose(got['M7'],r@pat@pta)
    assert np.allclose(got['M5'].sum(axis=1),1)
    assert not got['M6'][2].any()
    assert not got['M7'][2].any()


def test_transition_rows_empty_nodes_and_normalization():
    p,s=row_normalize(sparse.csr_matrix([[2.,3.],[0.,0.]]))
    assert np.allclose(p.toarray(),[[.4,.6],[0,0]])
    assert s.tolist()==[5.,0.]


def test_filter_before_l1_then_mix_and_renormalize_missing_sources():
    seen=np.array([[1,0,0],[0,1,0]],bool)
    a,m=eligible_l1(np.array([[100.,2.,2.],[0.,9.,0.]]),seen)
    b,_=eligible_l1(np.array([[0.,0.,0.],[1.,0.,3.]]),seen)
    c=np.zeros_like(a)
    assert np.allclose(a,[[0,.5,.5],[0,0,0]])
    score,effective,mass=combine(np.stack([a,b,c]),[.4,.3,.3])
    assert np.allclose(effective,[[1,0,0],[0,1,0]])
    assert np.allclose(score,[[0,.5,.5],[.25,0,.75]])
    score,effective,mass=combine(np.stack([a,b,c]),[0,0,1])
    assert not score.any() and not mass.any()


def test_invalid_and_nonpositive_scores_removed_without_fallback():
    f,m=eligible_l1(np.array([[np.nan,-1.,0.,np.inf],[2.,0.,1.,0.]]),np.zeros((2,4),bool))
    assert not f[0].any()
    assert np.allclose(f[1],[2/3,0,1/3,0])


def test_all_66_grid_points_and_deterministic_exact_ties():
    g=weight_grid()
    assert g.shape==(66,3) and len(np.unique(g,axis=0))==66
    assert (g>=0).all() and np.allclose(g.sum(axis=1),1)
    assert np.allclose(g[0],[1,0,0])
    assert choose_weight(np.zeros(66))==0
    edge=np.flatnonzero(g[:,2]==0)
    assert len(edge)==11 and choose_weight(np.zeros(66),edge)==0


def test_vectorized_rank_exact_boundary_ties_and_short_empty_lists():
    ids=np.array([8,2,5,1,9])
    scores=np.array([[1.,1.,1.,1.,1.],[0.,2.,0.,1.,0.],[0.,0.,0.,0.,0.]])
    r=topk(scores,ids,3)
    assert r[0,:3].tolist()==[3,1,2]
    assert r[1,:3].tolist()==[1,3,-1]
    assert not (r[2]>=0).any()


def test_unconditional_metrics_targets_outside_catalog_and_missing_ranks():
    rec=np.full((2,20),-1);rec[0,:2]=[0,2]
    relevance=np.array([[1,0,1],[0,1,0]],bool)
    m=validation_metrics(rec,relevance,np.array([3,2]),5)
    assert np.isclose(m['precision'][0],.4)
    assert np.isclose(m['recall'][0],2/3)
    assert np.isclose(m['ndcg'][0],(1+1/np.log2(3))/(1+1/np.log2(3)+1/np.log2(4)))
    assert m['ndcg'][1]==0 and m['recall'][1]==0


def test_exact_pairwise_jaccard_and_empty_conventions():
    r=np.full((4,20),-1);r[0,:2]=[0,1];r[1,:2]=[1,2]
    mean,per,info=pairwise_diversity(r,2,3)
    # Six pairs: one distance2/3, four distances1, one distance0.
    assert np.isclose(mean,(2/3+4)/6)
    assert np.isclose(per.mean(),mean)
    assert info['pairs']==6 and info['both_empty_pairs']==1


def test_adaptive_weights_are_user_specific_and_availability_respected():
    comp=np.array([[[1.,0.],[1.,0.]],[[0.,1.],[0.,0.]],[[0.,0.],[0.,1.]]])
    w=np.array([[.2,.8,0],[.5,.5,0]])
    score,effective,_=combine(comp,w)
    assert np.allclose(score,[[.2,.8],[1,0]])
    assert np.allclose(effective[1],[1,0,0])
