"""Sparse typed-path transitions and explicitly normalized hybrid scores."""
import numpy as np
from scipy import sparse


def row_normalize(matrix):
    x=sparse.csr_matrix(matrix,dtype=float)
    if not np.isfinite(x.data).all() or (x.data<0).any():
        raise ValueError('Transition edge weights must be finite and nonnegative')
    strengths=np.asarray(x.sum(axis=1)).ravel()
    inv=np.divide(1.,strengths,out=np.zeros_like(strengths),where=strengths>0)
    p=(sparse.diags(inv)@x).tocsr()
    sums=np.asarray(p.sum(axis=1)).ravel()
    assert np.allclose(sums[strengths>0],1,atol=1e-13)
    assert not sums[strengths==0].any()
    return p,strengths


def transitions(raw,friendship,features):
    b=raw.copy().astype(float);b.data=np.log1p(b.data)
    R,du=row_normalize(b);C,da=row_normalize(b.T)
    PF,df=row_normalize(friendship)
    PAT,at=row_normalize(features);PTA,ta=row_normalize(features.T)
    assert R.shape==raw.shape and C.shape==raw.T.shape
    assert PF.shape==(raw.shape[0],raw.shape[0])
    assert PAT.shape==features.shape and PTA.shape==features.T.shape
    return dict(B=b,R=R,C=C,PF=PF,PAT=PAT,PTA=PTA,du=du,da=da,df=df,at=at,ta=ta)


def component_scores(t,users,catalog):
    """All intermediate training nodes remain available; restrict destinations only."""
    R,C,PF,PAT,PTA=(t[k] for k in ['R','C','PF','PAT','PTA'])
    rc=(R[users]@C).tocsr()
    yield 'M5',(rc@R[:,catalog]).toarray()
    yield 'M6',(PF[users]@R[:,catalog]).toarray()
    yield 'M7',((R[users]@PAT)@PTA[:,catalog]).toarray()


def eligible_l1(scores,seen):
    f=np.asarray(scores,dtype=float).copy()
    invalid=~np.isfinite(f)|(f<=0)
    f[invalid]=0
    f[np.asarray(seen,dtype=bool)]=0
    mass=f.sum(axis=1)
    np.divide(f,mass[:,None],out=f,where=mass[:,None]>0)
    assert np.allclose(f[mass>0].sum(axis=1),1,atol=1e-13)
    assert not f[mass==0].any()
    return f,mass


def weight_grid():
    # Earlier rows win exact validation ties: collaborative, then social.
    return np.array([(a,b,10-a-b) for a in range(10,-1,-1) for b in range(10-a,-1,-1)],dtype=float)/10


def combine(components,weights,available=None):
    weights=np.asarray(weights,float)
    if weights.ndim==1:
        weights=np.broadcast_to(weights,(components.shape[1],3))
    if weights.shape!=(components.shape[1],3) or (weights<0).any() or not np.allclose(weights.sum(axis=1),1):
        raise ValueError('Weights must be nonnegative and sum to one')
    if available is None:
        available=components.sum(axis=2).T>0
    effective=weights*available
    mass=effective.sum(axis=1)
    np.divide(effective,mass[:,None],out=effective,where=mass[:,None]>0)
    score=np.einsum('uc,cui->ui',effective,components,optimize=True)
    assert np.allclose(score[mass>0].sum(axis=1),1,atol=1e-12)
    assert not score[mass==0].any()
    return score,effective,mass


def topk(scores,item_ids,k=20):
    """Vectorized exact-float ranking, with boundary ties by actual artist ID."""
    scores=np.asarray(scores,float)
    n,m=scores.shape;k=min(k,m)
    work=np.where(np.isfinite(scores)&(scores>0),scores,-np.inf)
    part=np.argpartition(work,m-k,axis=1)[:,-k:]
    val=np.take_along_axis(work,part,axis=1)
    cutoff=val.min(axis=1)
    boundary=(np.sum(work==cutoff[:,None],axis=1)>np.sum(val==cutoff[:,None],axis=1))&np.isfinite(cutoff)
    for u in np.flatnonzero(boundary):
        possible=np.flatnonzero(work[u]>=cutoff[u])
        part[u]=possible[np.lexsort((item_ids[possible],-work[u,possible]))[:k]]
    val=np.take_along_axis(work,part,axis=1)
    order=np.lexsort((item_ids[part],-val),axis=1)
    ranked=np.take_along_axis(part,order,axis=1)
    ranked[np.take_along_axis(work,ranked,axis=1)==-np.inf]=-1
    result=np.full((n,20),-1,dtype=np.int32);result[:,:k]=ranked
    return result


def validation_metrics(recs,relevance,target_counts,k=10):
    r=recs[:,:k];valid=r>=0
    hits=relevance[np.arange(len(r))[:,None],np.maximum(r,0)]&valid
    nh=hits.sum(axis=1)
    discounts=1/np.log2(np.arange(2,k+2))
    ideal=np.cumsum(discounts)[np.minimum(k,target_counts)-1]
    return dict(precision=nh/k,recall=nh/target_counts,hit_rate=(nh>0).astype(float),
        ndcg=(hits*discounts).sum(axis=1)/ideal,hits=nh,returned=valid.sum(axis=1))


def choose_weight(values,indices=None):
    values=np.asarray(values)
    indices=np.arange(len(values)) if indices is None else np.asarray(indices)
    return int(indices[np.argmax(values[indices])])
