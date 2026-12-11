"""Derived diagnostics and transparent named examples from completed outputs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import sparse
from .common import DATA,FROZEN,SEEDS,MAIN,COMPONENTS,GROUPS,dump,load_split


def derive(out,per,seed):
    folder=out/'reports';folder.mkdir(exist_ok=True)
    scores=pd.concat([pd.read_csv(out/f'seed_{s}/diagnostics/component_score_correlations.csv') for s in SEEDS],ignore_index=True)
    score_summary=scores.groupby(['seed','component_a','component_b'],as_index=False).agg(pearson=('pearson','mean'),
        cosine=('score_cosine','mean'),valid_users=('pearson','count'))
    score_summary.to_csv(out/'metrics/component_score_correlations_summary.csv',index=False)
    overlap=pd.concat([pd.read_csv(out/f'seed_{s}/diagnostics/component_list_overlap.csv.gz') for s in SEEDS],ignore_index=True)
    overlap.groupby(['seed','component_a','component_b','k'],as_index=False).agg(jaccard=('jaccard','mean'),
        overlap_count=('intersection','mean'),both_empty=('both_empty','sum')).to_csv(out/'metrics/component_list_overlap_summary.csv',index=False)
    # Source winners use user means across splits, avoiding five independent user counts.
    test=per.loc[(per.stage=='test')&(per.k==10)&per.model.isin(COMPONENTS)]
    source=test.groupby(['user_index','model']).ndcg.mean().unstack('model')
    source['best_components']=['+'.join(m for m in COMPONENTS if row[m]==max(row[m] for m in COMPONENTS)) for _,row in source.iterrows()]
    info=per.loc[(per.seed==42)&(per.stage=='test')&(per.k==10)&(per.model=='M5')].set_index('user_index')
    source['friend_group']=info.friend_group;source['activity']=info.activity
    source.to_csv(out/'metrics/source_winners_five_split_user_means.csv')
    source.groupby(['friend_group','best_components']).size().reset_index(name='users').to_csv(out/'metrics/source_winner_groups.csv',index=False)
    # Entropy and peak scores show that L1 mass is not equivalent to predictive importance.
    entropy=[];availability=[];effective=[]
    for s in SEEDS:
        p=out/f'seed_{s}';comp=np.load(p/'cache/eligible_l1_components.npy',mmap_mode='r')
        for index,model in enumerate(COMPONENTS):
            x=np.asarray(comp[index]);active=x.sum(axis=1)>0
            logs=np.log(np.where(x>0,x,1))
            h=-(x*logs).sum(axis=1);peak=x.max(axis=1)
            entropy.append(dict(seed=s,model=model,available_users=int(active.sum()),
                mean_entropy=float(h[active].mean()),mean_effective_support=float(np.exp(h[active]).mean()),mean_peak=float(peak[active].mean())))
        availability.append(pd.read_csv(p/'diagnostics/component_availability.csv'))
        effective.append(pd.read_csv(p/'diagnostics/effective_hybrid_weights.csv.gz'))
    pd.DataFrame(entropy).to_csv(out/'metrics/component_score_concentration.csv',index=False)
    av=pd.concat(availability,ignore_index=True);ef=pd.concat(effective,ignore_index=True)
    ef.groupby(['seed','model'],as_index=False).agg(users=('user_index','size'),renormalized=('renormalized','sum'),
        empty=('empty','sum'),mean_effective_alpha=('effective_alpha','mean'),mean_effective_beta=('effective_beta','mean'),mean_effective_gamma=('effective_gamma','mean')).to_csv(out/'metrics/hybrid_availability_summary.csv',index=False)
    av.groupby('seed',as_index=False).agg(M5_unavailable=('M5_available',lambda x:int((~x).sum())),
        M6_unavailable=('M6_available',lambda x:int((~x).sum())),M7_unavailable=('M7_available',lambda x:int((~x).sum()))).to_csv(out/'metrics/component_availability_summary.csv',index=False)
    means=seed.loc[(seed.stage=='test')&(seed.k==10)].groupby('model').mean(numeric_only=True)
    weight=pd.read_csv(out/'metrics/selected_weights.csv').query("model=='M8'")
    summary=dict(test_ndcg10=means.ndcg.to_dict(),test_recall10=means.recall.to_dict(),
        catalog_coverage10=means.catalog_coverage.to_dict(),long_tail_slot_share10=means.long_tail_proportion.to_dict(),
        mean_degree10=means.avg_popularity.to_dict(),inter_user_jaccard_distance10=means.inter_user_jaccard_distance.to_dict(),
        global_weights=[dict(seed=int(r.seed),alpha=r.alpha,beta=r.beta,gamma=r.gamma) for r in weight.itertuples()],
        zero_social_weight_splits=int((weight.beta==0).sum()),source_winner_counts=source.best_components.value_counts().to_dict(),
        source_unavailable_user_split_counts={m:int((~av[m+'_available']).sum()) for m in COMPONENTS})
    dump(out/'reports/key_findings.json',summary)
    return summary,score_summary,overlap


def examples_and_network(out,per):
    p=out/'seed_42';s=load_split(42);users=s['users']
    q=per.loc[(per.seed==42)&(per.stage=='test')&(per.k==10)].pivot(index='user_index',columns='model',values='ndcg')
    gain=q.M8-q.M5;social=q.M6-q.M5
    chosen=[('Largest hybrid gain',int(gain.idxmax())),('Largest social advantage',int(social.idxmax())),
        ('Largest hybrid loss',int(gain.idxmin())),('Closest to median hybrid gain',int((gain-gain.median()).abs().idxmin()))]
    # Keep distinct cases; deterministic next closest unused user if two criteria coincide.
    used=set();cases=[]
    for kind,u in chosen:
        if u in used:
            order=(social.sort_values(ascending=False,kind='stable') if kind=='Largest social advantage' else (gain-gain.median()).abs().sort_values(kind='stable'))
            u=next(int(x) for x in order.index if int(x) not in used)
        used.add(u);cases.append((kind,u))
    dump(out/'reports/example_selection.json',[dict(criterion=kind,user_index=u) for kind,u in cases])
    artist=pd.read_csv(DATA/'artists.dat',sep='\t',encoding='utf-8').set_index('id').name.to_dict()
    tags=pd.read_csv(DATA/'tags.dat',sep='\t',encoding='latin-1')
    tag_ids=np.sort(tags.tagID.unique());tag_names=tags.set_index('tagID').tagValue.to_dict()
    rec=pd.read_csv(p/'recommendations/top20.csv.gz')
    selected=pd.read_csv(p/'selected_weights.csv');gw=selected.loc[selected.model=='M8'].iloc[0]
    R=sparse.load_npz(p/'cache/R.npz');C=sparse.load_npz(p/'cache/C.npz');PF=sparse.load_npz(p/'cache/PF.npz')
    PAT=sparse.load_npz(p/'cache/PAT.npz');PTA=sparse.load_npz(p/'cache/PTA.npz')
    raw=s['raw'];rows=[];text=['# Transparent recommendation examples','',
        'Cases are selected from seed 42 by the largest M8-minus-M5 NDCG@10 gain, largest M6-minus-M5 gain, largest M8-minus-M5 loss, and closest-to-median M8-minus-M5 difference. Ties use ascending user ID. If criteria coincide, the next unused user in that ordering is used. Outcome-selected extremes illustrate mechanisms and are not representative frequency estimates. All original targets remain in denominators. Bold artists are test hits.','']
    selected_artists={}
    for kind,u in cases:
        j=int(np.flatnonzero(users==u)[0]);uid=int(s['user_ids'][u])
        train=s['edges'].loc[(s['edges'].userID==uid)&(s['edges'].partition=='train')].sort_values(['weight','artistID'],ascending=[False,True])
        target=s['targets']['test']['global_indices'][u]
        text.extend([f'## {kind}: user {uid}','',
            'Top training artists: '+', '.join(f'{artist.get(r.artistID,r.artistID)} ({r.weight:,})' for r in train.head(6).itertuples())+'.','',
            'Original test artists: '+', '.join(str(artist.get(int(s['items'][i]),s['items'][i]))+(' [outside common catalog]' if not s['common'][i] else '') for i in target)+'.','',
            f'Original test NDCG@10: M5 {q.loc[u,"M5"]:.4f}; M6 {q.loc[u,"M6"]:.4f}; M7 {q.loc[u,"M7"]:.4f}; M8 {q.loc[u,"M8"]:.4f}; M9 {q.loc[u,"M9"]:.4f}.',''])
        for model in ['M3','M5','M6','M7','M8','M9']:
            rr=rec.loc[(rec.user_index==u)&(rec.model==model)&(rec['rank']<=10)]
            names=[]
            for r in rr.itertuples():
                name=str(artist.get(r.artistID,r.artistID));names.append('**'+name+'**' if r.test_hit else name)
                rows.append(dict(case=kind,user_index=u,userID=uid,model=model,rank=r.rank,artistID=r.artistID,artist_name=name,test_hit=r.test_hit))
            text.append(f'- {model}: '+('; '.join(names) if names else '[empty list]'))
        text.append('')
        old=set(rec.loc[(rec.user_index==u)&(rec.model=='M5')&(rec['rank']<=10),'artistID'])
        modified=rec.loc[(rec.user_index==u)&(rec.model=='M8')&(rec['rank']<=10)&(~rec.artistID.isin(old))]
        if len(modified):
            candidate=modified.sort_values(['test_hit','rank'],ascending=[False,True],kind='stable').iloc[0]
        else:candidate=rec.loc[(rec.user_index==u)&(rec.model=='M8')].iloc[0]
        item=int(candidate.artist_index);selected_artists[u]=item
        text.append(f'Illustrated candidate: **{artist.get(int(candidate.artistID),candidate.artistID)}**, '+('a test hit' if candidate.test_hit else 'not a recorded test target')+
            f'. Eligible-row L1 source scores are collaborative {candidate.collaborative_component:.6f}, social {candidate.social_component:.6f}, semantic {candidate.semantic_component:.6f}; global weights are ({gw.alpha:.1f}, {gw.beta:.1f}, {gw.gamma:.1f}). These are score contributions, not causal attributions.')
        friend_contrib=PF.getrow(u).toarray().ravel()*R.getcol(item).toarray().ravel()
        friends=np.flatnonzero(friend_contrib>0)
        if len(friends):
            friends=friends[np.argsort(-friend_contrib[friends],kind='stable')][:2]
            text.append('Largest observed friend-to-artist path contributions: '+', '.join(f'user {s["user_ids"][v]} ({friend_contrib[v]:.6f}; raw training count {int(raw[v,item])})' for v in friends)+'.')
        else:text.append('This illustrated candidate has no positive friend-path support; its mixture support comes from the other relations.')
        tag_mass=np.asarray(R.getrow(u)@PAT).ravel() if not sparse.issparse(R.getrow(u)@PAT) else (R.getrow(u)@PAT).toarray().ravel()
        tag_contrib=tag_mass*PTA.getcol(item).toarray().ravel();positive=np.flatnonzero(tag_contrib>0)
        if len(positive):
            positive=positive[np.argsort(-tag_contrib[positive],kind='stable')][:3]
            text.append('Largest tag-path contributions: '+', '.join(f'{tag_names.get(int(tag_ids[t]),tag_ids[t])} ({tag_contrib[t]:.6f})' for t in positive)+'.')
        else:text.append('This illustrated candidate has no positive semantic-path support.')
        local=np.asarray(R.getrow(u)@C).ravel() if not sparse.issparse(R.getrow(u)@C) else (R.getrow(u)@C).toarray().ravel()
        collab=local*R.getcol(item).toarray().ravel();v=int(np.argmax(collab))
        if collab[v]>0:
            bridge=R.getrow(u).multiply(C.getcol(v).T).tocsr();i=int(bridge.indices[np.argmax(bridge.data)])
            text.append(f'One supported collaborative route is user {uid} → {artist.get(int(s["items"][i]),s["items"][i])} → user {s["user_ids"][v]} → {artist.get(int(s["items"][item]),s["items"][item])}. Shared-listening routes need not be friendship edges.')
        text.append('')
    (out/'reports/recommendation_examples.md').write_text(chr(10).join(text),encoding='utf-8')
    caseframe=pd.DataFrame(rows);caseframe.to_csv(out/'reports/recommendation_examples.csv',index=False)
    # A deterministic actual subgraph: first case, actual friends, training artists/tags.
    u=cases[0][1];candidate=selected_artists[u]
    neighbors=PF.getrow(u).indices
    source=R.getrow(u).toarray().ravel();cosines=R[neighbors]@source
    chosen_friends=neighbors[np.lexsort((s['user_ids'][neighbors],-np.asarray(cosines).ravel()))[:3]]
    user_nodes=np.r_[u,chosen_friends]
    items=[]
    for v in user_nodes:
        row=raw.getrow(v);order=np.lexsort((s['items'][row.indices],-row.data))
        items.extend(row.indices[order[:2]].tolist())
    items=list(dict.fromkeys([candidate]+items))[:9]
    tag_weights=np.asarray(s['features'][items].sum(axis=0)).ravel()
    active=np.flatnonzero(tag_weights>0);top_tags=active[np.lexsort((tag_ids[active],-tag_weights[active]))[:6]]
    nodes=[];edges=[]
    for v in user_nodes:nodes.append(dict(node=f'U{v}',kind='User',index=int(v),original_id=int(s['user_ids'][v]),label=f'User {s["user_ids"][v]}'))
    for i in items:nodes.append(dict(node=f'A{i}',kind='Artist',index=int(i),original_id=int(s['items'][i]),label=str(artist.get(int(s['items'][i]),s['items'][i]))))
    for t in top_tags:nodes.append(dict(node=f'T{t}',kind='Tag',index=int(t),original_id=int(tag_ids[t]),label=str(tag_names.get(int(tag_ids[t]),tag_ids[t]))))
    for a,v in enumerate(user_nodes):
        for z in user_nodes[a+1:]:
            if PF[v,z]>0:edges.append(dict(source=f'U{v}',target=f'U{z}',relation='Friendship',weight=1.))
        for i in items:
            if raw[v,i]>0:edges.append(dict(source=f'U{v}',target=f'A{i}',relation='Training listening',weight=float(np.log1p(raw[v,i]))))
    for i in items:
        for t in top_tags:
            value=float(s['features'][i,t])
            if value>0:edges.append(dict(source=f'A{i}',target=f'T{t}',relation='Training-linked TF-IDF',weight=value))
    pd.DataFrame(nodes).to_csv(out/'reports/network_example_nodes.csv',index=False)
    pd.DataFrame(edges).to_csv(out/'reports/network_example_edges.csv',index=False)
    return cases,caseframe
