"""Shared-denominator metrics, exact inter-user diversity, and component diagnostics."""
import numpy as np
import pandas as pd
from scipy import sparse
from .models import validation_metrics
from .common import KS


def pairwise_diversity(recs,k,catalog_size):
    """All unordered user pairs. Empty/empty distance0; empty/nonempty1."""
    n=len(recs);r=recs[:,:k];valid=r>=0
    rows=np.repeat(np.arange(n),k)[valid.ravel()]
    matrix=sparse.csr_matrix((np.ones(valid.sum(),dtype=np.int16),(rows,r[valid])),shape=(n,catalog_size))
    intersection=(matrix@matrix.T).toarray()
    size=np.asarray(matrix.sum(axis=1)).ravel()
    union=size[:,None]+size[None,:]-intersection
    similarity=np.ones((n,n),float)
    np.divide(intersection,union,out=similarity,where=union>0)
    distance=1-similarity;np.fill_diagonal(distance,0)
    peruser=distance.sum(axis=1)/(n-1) if n>1 else np.zeros(n)
    return float(peruser.mean()),peruser,dict(pairs=n*(n-1)//2,empty_lists=int((size==0).sum()),
        both_empty_pairs=int((size==0).sum()*((size==0).sum()-1)//2))


def evaluate_model(recs,split,stage,model,friend_degree,friend_groups,runtime,diversity=True):
    n=len(recs);assert n==len(split['users'])
    target=split['targets'][stage]
    degrees=split['stats'].degree.to_numpy()[split['catalog']]
    threshold=float(np.quantile(split['stats'].degree[split['stats'].degree>0],.8,method='higher'))
    allrows=[];summary=[]
    for k in KS:
        m=validation_metrics(recs,target['relevance'],target['counts'],k)
        rr=recs[:,:k];valid=rr>=0
        pop=degrees[np.maximum(rr,0)]*valid
        avg=np.divide(pop.sum(axis=1),m['returned'],out=np.full(n,np.nan),where=m['returned']>0)
        tail=((degrees[np.maximum(rr,0)]>0)&(degrees[np.maximum(rr,0)]<threshold)&valid).sum(axis=1)
        tail=np.divide(tail,m['returned'],out=np.full(n,np.nan),where=m['returned']>0)
        if diversity and stage=='test':
            div,divu,info=pairwise_diversity(recs,k,len(split['catalog']))
        else:
            div=np.nan;divu=np.full(n,np.nan);info=dict(pairs=0,empty_lists=int((m['returned']==0).sum()),both_empty_pairs=0)
        frame=pd.DataFrame(dict(seed=split['seed'],model=model,catalog='common',stage=stage,k=k,
            user_index=split['users'],userID=split['user_ids'][split['users']],
            friendship_degree=friend_degree[split['users']],friend_group=friend_groups[split['users']],
            activity=split['activity'],targets=target['counts'],**m,
            completion=(m['returned']==k).astype(float),slot_fill=m['returned']/k,
            avg_popularity=avg,long_tail_proportion=tail,inter_user_jaccard_distance=divu))
        allrows.append(frame)
        union=len(np.unique(rr[valid]))
        cols=['precision','recall','hit_rate','ndcg','completion','slot_fill','avg_popularity','long_tail_proportion']
        summary.append(dict(seed=split['seed'],model=model,catalog='common',stage=stage,k=k,
            **{c:float(frame[c].mean()) for c in cols},unique_recommended_artists=union,
            catalog_size=len(split['catalog']),catalog_coverage=union/len(split['catalog']),
            inter_user_jaccard_distance=div,evaluated_users=n,runtime_seconds=runtime,
            unordered_user_pairs=info['pairs'],empty_recommendation_lists=info['empty_lists'],both_empty_pairs=info['both_empty_pairs']))
    return pd.concat(allrows,ignore_index=True),pd.DataFrame(summary)


def score_correlations(components,seen,users,seed):
    neligible=(~seen).sum(axis=1)
    sums=components.sum(axis=2)
    squares=np.einsum('cui,cui->cu',components,components,optimize=True)
    rows=[]
    for a,b in [(0,1),(0,2),(1,2)]:
        product=np.einsum('ui,ui->u',components[a],components[b])
        numerator=product-sums[a]*sums[b]/neligible
        va=np.maximum(squares[a]-sums[a]**2/neligible,0)
        vb=np.maximum(squares[b]-sums[b]**2/neligible,0)
        denom=np.sqrt(va*vb)
        rho=np.divide(numerator,denom,out=np.full(len(users),np.nan),where=denom>1e-30)
        rho=np.clip(rho,-1,1)
        cosine=np.divide(product,np.sqrt(squares[a]*squares[b]),out=np.full(len(users),np.nan),where=(squares[a]*squares[b])>0)
        for j,u in enumerate(users):
            rows.append(dict(seed=seed,user_index=int(u),component_a=f'M{a+5}',component_b=f'M{b+5}',
                eligible_unseen_artists=int(neligible[j]),pearson=rho[j],score_cosine=cosine[j]))
    return pd.DataFrame(rows)


def component_overlap(rankings,users,seed):
    rows=[]
    for a,b in [('M5','M6'),('M5','M7'),('M6','M7')]:
        for k in KS:
            for j,u in enumerate(users):
                aa=set(rankings[a][j,:k]);bb=set(rankings[b][j,:k]);aa.discard(-1);bb.discard(-1)
                union=len(aa|bb);inter=len(aa&bb)
                rows.append(dict(seed=seed,user_index=int(u),component_a=a,component_b=b,k=k,
                    intersection=inter,union=union,jaccard=inter/union if union else 1.,both_empty=not union))
    return pd.DataFrame(rows)


def target_recovery(rankings,split,models):
    rows=[];alltargets=split['targets']['test']['global_indices']
    degree=split['stats'].degree.to_numpy()
    threshold=float(np.quantile(degree[degree>0],.8,method='higher'))
    for j,u in enumerate(split['users']):
        for k in KS:
            sets={m:set(split['catalog'][r[r>=0]]) for m in models for r in [rankings[m][j,:k]]}
            for artist in alltargets[int(u)]:
                local=int(split['global_to_local'][artist])
                pattern=''.join(str(int(artist in sets[m])) for m in ['M5','M6','M7'])
                group='cold (degree 0)' if degree[artist]==0 else ('long tail' if degree[artist]<threshold else 'head')
                row=dict(seed=split['seed'],user_index=int(u),userID=int(split['user_ids'][u]),k=k,
                    artist_index=artist,artistID=int(split['items'][artist]),common_eligible=local>=0,
                    popularity_group=group,component_recovery_pattern=pattern)
                row.update({m:int(artist in sets[m]) for m in models})
                rows.append(row)
    return pd.DataFrame(rows)


def cluster_bootstrap(per,replicates=5000,seed=20261203):
    q=per.loc[(per.stage=='test')&(per.k==10)]
    pairs=[(m,'M3') for m in ['M5','M6','M7','M8','M9']]+[
        ('M7','M4'),('M8','M5'),('CF','M5'),('CS','M5'),('FS','M5'),
        ('M8','CF'),('M8','CS'),('M8','FS'),('M9','M8')]
    rows=[];differences=[]
    for metric in ['ndcg','recall']:
        p=q.pivot(index=['seed','user_index'],columns='model',values=metric)
        for a,b in pairs:
            diff=(p[a]-p[b]).groupby('user_index').mean()
            x=diff.to_numpy();rng=np.random.default_rng(seed)
            draws=[]
            for i in range(0,replicates,100):
                ix=rng.integers(0,len(x),size=(min(100,replicates-i),len(x)))
                draws.extend(x[ix].mean(axis=1))
            low,high=np.quantile(draws,[.025,.975])
            base=float(p[b].mean())
            rows.append(dict(metric=metric,model=a,reference=b,mean_difference=float(x.mean()),
                relative_difference=float(x.mean()/base) if base else np.nan,ci_low=low,ci_high=high,
                users=len(x),bootstrap_replicates=replicates,positive_splits=int(((p[a]-p[b]).groupby('seed').mean()>0).sum())))
            differences.extend(dict(metric=metric,model=a,reference=b,user_index=int(u),five_split_mean_difference=float(v)) for u,v in diff.items())
    return pd.DataFrame(rows),pd.DataFrame(differences)
