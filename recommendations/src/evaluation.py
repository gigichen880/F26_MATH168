"""Unconditional per-user metrics; missing recommendation slots are misses."""
import numpy as np
import pandas as pd

ACCURACY = ['precision','recall','hit_rate','ndcg']


def ranking_metrics(recs, targets, k):
    targets=set(targets)
    hits=np.array([int(i in targets) for i in recs[:k]],dtype=float)
    nh=hits.sum()
    ideal=np.sum(1/np.log2(np.arange(2,min(k,len(targets))+2)))
    dcg=np.sum(hits/np.log2(np.arange(2,len(hits)+2)))
    return dict(precision=float(nh/k),recall=float(nh/len(targets)) if targets else 0.,
        hit_rate=float(nh>0),ndcg=float(dcg/ideal) if ideal else 0.,hits=int(nh),targets=len(targets))


def evaluate(recommendations, targets, users, degree, common, threshold, activity, seed, model, catalog, stage='test'):
    rows=[]
    for u in users:
        rec=recommendations[int(u)]
        target=targets[int(u)]
        for k in (5,10,20):
            rr=rec[:k]
            m=ranking_metrics(rr,target,k)
            eligible=[i for i in target if common[i]]
            cm=ranking_metrics(rr,eligible,k)
            rows.append(dict(seed=seed,model=model,catalog=catalog,stage=stage,user_index=int(u),k=k,
                activity=activity[int(u)],**m,eligible_targets=len(eligible),
                eligible_recall=cm['recall'] if eligible else np.nan,
                eligible_ndcg=cm['ndcg'] if eligible else np.nan,
                returned=len(rr),completion=float(len(rr)==k),slot_fill=len(rr)/k,
                avg_popularity=float(np.mean(degree[rr])) if len(rr) else np.nan,
                long_tail_proportion=float(np.mean((degree[rr]>0)&(degree[rr]<threshold))) if len(rr) else np.nan))
    return pd.DataFrame(rows)


def aggregate_seed(per_user, recs, catalog_size, runtime):
    cols=ACCURACY+['eligible_recall','eligible_ndcg','completion','slot_fill','avg_popularity','long_tail_proportion']
    df=per_user.groupby(['seed','model','catalog','stage','k'],as_index=False)[cols].mean()
    for row in df.itertuples():
        used=set(i for r in recs.values() for i in r[:row.k])
        mask=df.k==row.k
        df.loc[mask,'catalog_coverage']=len(used)/catalog_size
        df.loc[mask,'unique_recommended_artists']=len(used)
        df.loc[mask,'catalog_size']=catalog_size
    df['runtime_seconds']=runtime
    df['evaluated_users']=per_user.user_index.nunique()
    return df


def paired_cluster_bootstrap(per_user, n_boot=5000, seed=20261201):
    """Average each user's five paired differences, then resample users.

    This keeps all split observations from a user in one resampling cluster.
    It is conditional on trained models/splits and does not capture refitting
    uncertainty or network dependence between different users.
    """
    df=per_user.query("catalog=='common' and stage=='test' and k==10")
    rows=[]
    rng=np.random.default_rng(seed)
    for metric in ['ndcg','recall']:
        pivot=df.pivot(index=['seed','user_index'],columns='model',values=metric)
        for model in ['ppr','content']:
            for baseline in ['degree','strength']:
                diff=(pivot[model]-pivot[baseline]).groupby('user_index').mean().to_numpy()
                boot=[]
                for start in range(0,n_boot,100):
                    ix=rng.integers(0,len(diff),size=(min(100,n_boot-start),len(diff)))
                    boot.extend(diff[ix].mean(axis=1))
                lo,hi=np.quantile(boot,[.025,.975])
                base=float(pivot[baseline].mean())
                sd=(pivot[model]-pivot[baseline]).groupby('seed').mean()
                rows.append(dict(metric=metric,model=model,baseline=baseline,difference=float(diff.mean()),
                    relative_improvement=float(diff.mean()/base) if base else np.nan,ci_low=lo,ci_high=hi,
                    users=len(diff),bootstrap_samples=n_boot,positive_splits=int((sd>0).sum())))
    return pd.DataFrame(rows)
