"""Analytical random baseline, exact failure ranks and catalog-aware evaluation."""
from core import *

def random_expectations(n,m,t,k):
    n=np.asarray(n,float);m=np.asarray(m,float);t=np.asarray(t,float);ku=np.minimum(k,n)
    p=np.divide(t,n,out=np.zeros_like(n),where=n>0)
    eh=ku*p;rec=np.divide(eh,m,out=np.zeros_like(n),where=m>0)
    nohit=np.ones_like(n)
    for j in range(k):
        active=(ku>j)&(n>j);fraction=np.divide(t,n-j,out=np.zeros_like(n),where=active)
        nohit*=np.where(active,np.maximum(0,1-fraction),1)
    hr=1-nohit
    d=1/np.log2(np.arange(2,k+2));ds=np.r_[0,np.cumsum(d)];d2=np.r_[0,np.cumsum(d*d)]
    idcg=ds[np.minimum(k,m).astype(int)]
    ndcg=np.divide(p*ds[ku.astype(int)],idcg,out=np.zeros_like(n),where=idcg>0)
    vx=np.where(n>1,ku*p*(1-p)*np.divide(n-ku,n-1,out=np.zeros_like(n),where=n>1),0)
    variance_ndcg=np.divide(p*(1-p)*(d2[ku.astype(int)]-np.divide(ds[ku.astype(int)]**2-d2[ku.astype(int)],n-1,out=np.zeros_like(n),where=n>1)),
        idcg**2,out=np.zeros_like(n),where=idcg>0)
    return {'precision':eh/k,'recall':rec,'hit_rate':hr,'ndcg':ndcg,
      'precision_variance':vx/k**2,'recall_variance':np.divide(vx,m*m,out=np.zeros_like(n),where=m>0),
      'hit_rate_variance':hr*(1-hr),'ndcg_variance':np.maximum(variance_ndcg,0)}

def oracle(t,m,k):
    d=np.r_[0,np.cumsum(1/np.log2(np.arange(2,k+2)))]
    recall=np.divide(np.minimum(k,t),m,out=np.zeros(len(m)),where=m>0)
    ideal=d[np.minimum(k,m).astype(int)]
    ndcg=np.divide(d[np.minimum(k,t).astype(int)],ideal,out=np.zeros(len(m)),where=ideal>0)
    return recall,ndcg

def evaluate(score,recs,factory,stage,model,runtime=0):
    rel,counts,_=factory.target(stage);n=len(recs);rows=[];seedrows=[]
    deg=factory.degree[factory.catalog];threshold=float(np.quantile(factory.degree[factory.degree>0],.8,method='higher'))
    hhi=np.asarray(factory.R.multiply(factory.R).sum(axis=1)).ravel()[factory.users]
    cuts=np.quantile(hhi,[1/3,2/3]);concentration=np.where(hhi<=cuts[0],'low',np.where(hhi<=cuts[1],'middle','high'))
    fg=friend_group(factory.t['df'][factory.users])
    for k in KS:
        m=accuracy(recs,rel,counts,k);r=recs[:,:k];valid=r>=0;returned=valid.sum(axis=1)
        pop=(deg[np.maximum(r,0)]*valid).sum(axis=1)
        pop=np.divide(pop,returned,out=np.full(n,np.nan),where=returned>0)
        tail=(((deg[np.maximum(r,0)]>0)&(deg[np.maximum(r,0)]<threshold))&valid).sum(axis=1)
        tail=np.divide(tail,returned,out=np.full(n,np.nan),where=returned>0)
        div,divu=diversity(recs,k,len(factory.catalog)) if stage=='test' else (np.nan,np.full(n,np.nan))
        frame=pd.DataFrame({'seed':factory.seed,'model':model,'catalog':factory.catalog_kind,'stage':stage,'k':k,
           'user_index':factory.users,'userID':factory.s['user_ids'][factory.users],'targets':counts,**m,
           'completion':(returned==k).astype(float),'slot_fill':returned/k,'avg_popularity':pop,'long_tail_proportion':tail,
           'inter_user_jaccard_distance':divu,'friend_group':fg,'preference_concentration':concentration,'training_hhi':hhi})
        rows.append(frame);used=len(np.unique(r[valid]))
        seedrows.append({'seed':factory.seed,'model':model,'catalog':factory.catalog_kind,'stage':stage,'k':k,
            **{x:float(frame[x].mean()) for x in ['precision','recall','hit_rate','ndcg','completion','slot_fill','avg_popularity','long_tail_proportion']},
            'inter_user_jaccard_distance':div,'catalog_coverage':used/len(factory.catalog) if len(factory.catalog) else 0,
            'catalog_size':len(factory.catalog),'unique_recommended_artists':used,'runtime_seconds':runtime,'evaluated_users':n})
    return pd.concat(rows,ignore_index=True),pd.DataFrame(seedrows)

def target_ranks(score,factory,stage,model):
    rel,counts,remap=factory.target(stage);n=len(factory.users);maxm=int(counts.max());local=np.full((n,maxm),-1,int)
    actual=np.full_like(local,-1)
    for uidx,u in enumerate(factory.users):
        target=factory.s['targets'][stage]['global_indices'][int(u)];actual[uidx,:len(target)]=target;local[uidx,:len(target)]=remap[target]
    ranks=np.full(local.shape,np.nan);supports=np.zeros_like(local,bool)
    for j in range(maxm):
        good=local[:,j]>=0;values=score[np.arange(n),np.maximum(local[:,j],0)] if score.shape[1] else np.zeros(n)
        good &= np.isfinite(values)&(values>0);supports[:,j]=good
        greater=(score>values[:,None]).sum(axis=1)
        ids=factory.ids[np.maximum(local[:,j],0)] if len(factory.ids) else np.zeros(n)
        tied=((score==values[:,None])&(factory.ids[None,:]<ids[:,None])).sum(axis=1)
        ranks[good,j]=1+greater[good]+tied[good]
    records=[];ceiling=[]
    for uidx,u in enumerate(factory.users):
        for j in range(counts[uidx]):
            a=actual[uidx,j];eligible=local[uidx,j]>=0;support=bool(supports[uidx,j]);rank=ranks[uidx,j]
            d=factory.degree[a];group='cold' if d==0 else ('long_tail' if d<3 else 'head')
            records.append((factory.seed,stage,model,factory.catalog_kind,int(u),int(factory.s['user_ids'][u]),int(factory.s['items'][a]),eligible,support,rank,group))
    t=(local>=0).sum(axis=1);support=supports.sum(axis=1)
    for k in KS:
        rc,nc=oracle(t,counts,k);rs,ns=oracle(support,counts,k)
        for j,u in enumerate(factory.users):
            ceiling.append((factory.seed,stage,model,factory.catalog_kind,int(u),k,int(counts[j]),int(t[j]),int(support[j]),float(rc[j]),float(nc[j]),float(rs[j]),float(ns[j])))
    return (pd.DataFrame(records,columns=['seed','stage','model','catalog','user_index','userID','artistID','candidate_eligible','positive_support','rank','popularity_group']),
        pd.DataFrame(ceiling,columns=['seed','stage','model','catalog','user_index','k','targets','eligible_targets','supported_targets','candidate_recall_oracle','candidate_ndcg_oracle','support_recall_oracle','support_ndcg_oracle']))

def random_rankings(factory):
    path=factory.folder/'cache/uniform_random_rankings.npz'
    if path.exists():return np.load(path)['rankings']
    allowed=[np.flatnonzero(~row) for row in factory.seen]
    ranks=np.full((CONFIG['random_repetitions'],len(factory.users),20),-1,np.int32)
    for repeat in range(CONFIG['random_repetitions']):
        rng=np.random.default_rng(np.random.SeedSequence(CONFIG['random_seed_entropy'],spawn_key=(factory.seed,repeat)))
        for u,candidates in enumerate(allowed):
            take=min(20,len(candidates))
            if take:ranks[repeat,u,:take]=rng.choice(candidates,take,replace=False)
    np.savez_compressed(path,rankings=ranks)
    return ranks

def random_baseline(factory,stage):
    rel,m,_=factory.target(stage);n=(~factory.seen).sum(axis=1);t=rel.sum(axis=1);ranks=random_rankings(factory)
    allrep=[];userrows=[];analytical=[]
    for k in KS:
        a=random_expectations(n,m,t,k);samples={name:[] for name in ['precision','recall','hit_rate','ndcg']}
        for rep,rec in enumerate(ranks):
            vals=accuracy(rec,rel,m,k)
            row={'seed':factory.seed,'stage':stage,'catalog':'common','repetition':rep,'k':k,
                 'seed_entropy':CONFIG['random_seed_entropy'],'seed_spawn_key':f'{factory.seed},{rep}'}
            row.update({name:float(vals[name].mean()) for name in samples})
            for name in samples:samples[name].append(vals[name])
            if stage=='test':
                rr=rec[:,:k];valid=rr>=0;deg=factory.degree[factory.catalog][np.maximum(rr,0)];returned=valid.sum(axis=1)
                pop=np.divide((deg*valid).sum(axis=1),returned,out=np.full(len(rec),np.nan),where=returned>0)
                tail=np.divide((((deg>0)&(deg<3))&valid).sum(axis=1),returned,out=np.full(len(rec),np.nan),where=returned>0)
                row.update(catalog_coverage=len(np.unique(rr[valid]))/len(factory.catalog),avg_popularity=float(np.nanmean(pop)),
                    long_tail_proportion=float(np.nanmean(tail)),completion=float((returned==k).mean()),slot_fill=float((returned/k).mean()),
                    inter_user_jaccard_distance=diversity(rec,k,len(factory.catalog))[0])
            allrep.append(row)
        for name in samples:
            array=np.asarray(samples[name]);mean=array.mean(axis=0)
            for u in range(len(m)):
                userrows.append((factory.seed,stage,k,int(factory.users[u]),name,float(a[name][u]),float(mean[u]),int(n[u]),int(m[u]),int(t[u])))
            theory=float(a[name].mean());mc=float(array.mean());se=float(np.sqrt(a[name+'_variance'].sum()/len(m)**2/len(ranks)))
            analytical.append({'seed':factory.seed,'stage':stage,'catalog':'common','k':k,'metric':name,'analytical_expectation':theory,
                'monte_carlo_mean':mc,'monte_carlo_rep_sd':float(array.mean(axis=1).std(ddof=1)),
                'analytic_monte_carlo_standard_error':se,'z_difference':(mc-theory)/se if se else 0,'repetitions':len(ranks)})
    pd.DataFrame(allrep).to_csv(factory.folder/f'random_{stage}_repetitions.csv',index=False,float_format='%.17g')
    pd.DataFrame(userrows,columns=['seed','stage','k','user_index','metric','analytical_expectation','monte_carlo_mean','eligible_unseen_candidates','original_targets','eligible_targets']).to_csv(factory.folder/f'random_{stage}_users.csv.gz',index=False,float_format='%.17g')
    pd.DataFrame(analytical).to_csv(factory.folder/f'random_{stage}_analytical.csv',index=False,float_format='%.17g')
    return pd.DataFrame(analytical)
