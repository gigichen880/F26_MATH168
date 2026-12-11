"""Generate paper figures, research narrative, examples, and executed notebook."""
from pathlib import Path
import argparse
import json
import textwrap
import os
import numpy as np
import pandas as pd
from scipy import sparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from .preprocessing import load_data
from .content_based import truncate_neighbors, user_profiles
from .personalized_pagerank import BipartitePPR
from .preprocessing import dump_json
from .content_based import cosine_neighbors, content_scores

MODELS=['degree','strength','ppr','content']
LABELS=dict(degree='Degree popularity',strength='Strength popularity',ppr='Personalized PageRank',content='Content TF-IDF',ppr_raw='PPR raw weights',ppr_user_normalized='PPR user-normalized')
COLORS=dict(zip(MODELS,['#777777','#d98d23','#2166ac','#358c64']))


def markdown_table(df):
    def clean(x):
        return str(x).replace('|',' / ').replace('\n',' ')
    lines=['| '+' | '.join(map(clean,df.columns))+' |','| '+' | '.join(['---']*len(df.columns))+' |']
    lines += ['| '+' | '.join(clean(x) for x in row)+' |' for row in df.itertuples(index=False,name=None)]
    return '\n'.join(lines)


def mean_sd(x,digits=4):
    return f'{x.mean():.{digits}f} ± {x.std(ddof=1):.{digits}f}'


def savefig(fig,out,name):
    fig.savefig(out/'figures'/f'{name}.png',dpi=300,bbox_inches='tight')
    fig.savefig(out/'figures'/f'{name}.pdf',bbox_inches='tight')
    plt.close(fig)


def figures(out,seed,per,tuning,data):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.grid':True,'grid.alpha':.2,'figure.constrained_layout.use':True,'pdf.fonttype':42})
    primary=seed.query("catalog=='common' and stage=='test' and model in @MODELS")
    at10=primary.query('k==10')
    fig,axs=plt.subplots(1,4,figsize=(13.5,3.5))
    for ax,metric,title in zip(axs,['precision','recall','hit_rate','ndcg'],['Precision@10','Recall@10','Hit rate@10','NDCG@10']):
        groups=[at10.loc[at10.model==m,metric] for m in MODELS]
        ax.bar(range(4),[g.mean() for g in groups],yerr=[g.std() for g in groups],color=[COLORS[m] for m in MODELS],capsize=3)
        ax.set_xticks(range(4),['Degree','Strength','PPR','Content'],rotation=30,ha='right')
        ax.set_title(title); ax.set_ylim(bottom=0)
    fig.suptitle('Common catalog · all original test targets · error bars: split SD (5 seeds)')
    savefig(fig,out,'01_model_comparison')
    fig,axs=plt.subplots(2,2,figsize=(10,7))
    for ax,metric,title in zip(axs.flat,['precision','recall','hit_rate','ndcg'],['Precision','Recall','Hit rate','NDCG']):
        for m in MODELS:
            g=primary.loc[primary.model==m].groupby('k')[metric]
            ax.errorbar([5,10,20],g.mean(),yerr=g.std(),marker='o',capsize=3,color=COLORS[m],label=LABELS[m])
        ax.set(xlabel='K',ylabel=title,xticks=[5,10,20],ylim=(0,None))
    axs[0,0].legend(fontsize=8)
    fig.suptitle('Ranking performance · descriptive mean ± split SD')
    savefig(fig,out,'02_performance_by_k')
    fig,ax=plt.subplots(figsize=(7,4))
    ppr=tuning.query("family=='ppr' and mode=='log'")
    for s,g in ppr.groupby('seed'):
        ax.plot(g.parameter,g.validation_ndcg10,'o-',label=f'Seed {s}')
    ax.set(xlabel='Restart probability r (NetworkX alpha = 1 − r)',ylabel='Validation NDCG@10',xticks=[.1,.15,.2,.3])
    ax.legend(ncol=2); ax.set_title('Restart selection uses validation targets only')
    savefig(fig,out,'03_ppr_validation')
    fig,ax=plt.subplots(figsize=(7,4.5))
    for m in MODELS:
        g=at10.loc[at10.model==m]
        ax.errorbar(100*g.catalog_coverage.mean(),g.ndcg.mean(),xerr=100*g.catalog_coverage.std(),yerr=g.ndcg.std(),fmt='o',color=COLORS[m],capsize=3,label=LABELS[m])
    ax.set(xlabel='Catalog coverage@10 (%)',ylabel='NDCG@10',title='Accuracy and catalog breadth · mean ± split SD')
    ax.legend(fontsize=9)
    savefig(fig,out,'04_coverage_accuracy')
    rec=pd.concat([pd.read_csv(out/f'seed_{s}/recommendations/top20.csv.gz') for s in range(42,47)],ignore_index=True)
    r=rec.query("catalog=='common' and rank<=10 and model in @MODELS")
    fig,ax=plt.subplots(figsize=(7,4.5))
    for m in MODELS:
        x=np.sort(r.loc[r.model==m,'training_degree'].to_numpy())
        ax.step(x,np.arange(1,len(x)+1)/len(x),where='post',color=COLORS[m],label=LABELS[m])
    ax.set(xscale='log',xlabel='Artist training listener degree (log scale)',ylabel='Fraction of recommendation slots ≤ degree',title='Popularity of top-10 recommendations · all five seeds')
    ax.legend(fontsize=9)
    savefig(fig,out,'05_recommendation_popularity')
    act=pd.read_csv(out/'metrics/activity_groups.csv').query("catalog=='common' and stage=='test' and k==10 and model in @MODELS")
    order=['10–39 artists','40–49 artists','50 artists']
    fig,ax=plt.subplots(figsize=(9,4.5))
    for j,m in enumerate(MODELS):
        g=act.loc[act.model==m].groupby('activity').ndcg
        ax.bar(np.arange(3)+(j-1.5)*.19,g.mean().reindex(order),.19,yerr=g.std().reindex(order),color=COLORS[m],label=LABELS[m],capsize=2)
    counts=act.query("model=='degree' and seed==42").set_index('activity').users
    ax.set_xticks(range(3),[f'{x}\n(n={counts[x]})' for x in order]); ax.set_ylabel('NDCG@10')
    ax.set_title('User activity from complete observed histories · mean ± split SD')
    ax.legend(fontsize=8)
    savefig(fig,out,'06_user_activity')
    recovery=pd.read_csv(out/'metrics/popularity_group_recovery.csv').query("catalog=='common' and model in @MODELS")
    order=['head','long tail','cold (degree 0)']
    fig,ax=plt.subplots(figsize=(9,4.5))
    for j,m in enumerate(MODELS):
        g=recovery.loc[recovery.model==m].groupby('popularity_group').recovery10
        ax.bar(np.arange(3)+(j-1.5)*.19,g.mean().reindex(order),.19,yerr=g.std().reindex(order),color=COLORS[m],label=LABELS[m],capsize=2)
    ax.set_xticks(range(3),['Head','Long tail','Cold: no training listener'])
    ax.set(ylabel='Fraction of held-out targets recovered@10',title='Target-level recovery · head: degree ≥ training 80th percentile')
    ax.legend(fontsize=8)
    savefig(fig,out,'07_target_popularity_recovery')
    # Slot plots retain artists with no hits and show actual artist names.
    p=per.query("seed==42 and catalog=='common' and stage=='test' and k==10 and model in @MODELS")
    pivot=p.pivot(index='user_index',columns='model',values='ndcg')
    diff=(pivot.ppr-pivot.degree).sort_index()
    case_users=[int(diff.idxmax()),int(diff.idxmin()),int((diff-diff.median()).abs().idxmin())]
    names=data.artists.set_index('id').name.to_dict()
    fig,axs=plt.subplots(3,1,figsize=(14,9))
    for ax,u,kind in zip(axs,case_users,['Largest PPR advantage','Largest PPR disadvantage','Median PPR–degree difference']):
        rr=r.query('seed==42 and user_index==@u')
        ax.set(xlim=(.5,10.5),ylim=(-.7,3.7),xticks=range(1,11),yticks=range(4),yticklabels=['Degree','Strength','PPR','Content'])
        for j,m in enumerate(MODELS):
            for row in rr.loc[rr.model==m].itertuples():
                name=names.get(row.artistID,str(row.artistID))
                label=textwrap.fill(name if len(name)<=25 else name[:23]+'…',width=15)
                ax.text(row.rank,j,label,ha='center',va='center',fontsize=7,color='white' if row.test_hit else '#222222',
                    bbox=dict(boxstyle='round,pad=.25',fc=COLORS[m] if row.test_hit else '#eeeeee',ec='none'))
        ax.grid(False); ax.set_title(f'{kind} · user {data.users[u]} · filled cells are test hits',fontsize=11)
        ax.set_xlabel('Recommendation rank')
    savefig(fig,out,'08_named_recommendation_examples')
    # Additional training-mass groups avoid pretending near-constant top-50
    # history size provides a rich activity gradient.
    groups=[]
    for s in range(42,47):
        raw=sparse.load_npz(out/f'seed_{s}/cache/training_raw.npz')
        lw=raw.copy(); lw.data=np.log1p(lw.data)
        mass=np.asarray(lw.sum(axis=1)).ravel()
        us=np.sort(per.query('seed==@s').user_index.unique())
        bins=pd.qcut(pd.Series(mass[us],index=us),3,labels=['Low training log mass','Middle training log mass','High training log mass'])
        ss=per.query("seed==@s and catalog=='common' and stage=='test' and k==10 and model in @MODELS").copy()
        ss['mass_group']=ss.user_index.map(bins)
        groups.append(ss.groupby(['seed','model','mass_group'],observed=True,as_index=False).agg(ndcg=('ndcg','mean'),users=('user_index','nunique')))
    mass=pd.concat(groups,ignore_index=True)
    mass.to_csv(out/'metrics/training_mass_groups.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4.5))
    for m in MODELS:
        g=mass.loc[mass.model==m].groupby('mass_group',observed=True).ndcg
        order=['Low training log mass','Middle training log mass','High training log mass']
        ax.errorbar(range(3),g.mean().reindex(order),yerr=g.std().reindex(order),marker='o',label=LABELS[m],color=COLORS[m],capsize=3)
    ax.set_xticks(range(3),['Low','Middle','High']); ax.set(xlabel='Training log-count mass tertile (per seed)',ylabel='NDCG@10',title='Supplementary activity measure · mean ± split SD')
    ax.legend(fontsize=9)
    savefig(fig,out,'09_training_mass_activity')
    return case_users


def numerical_tie_audit(out,data):
    """Explain the validation no-op ablation without altering primary scores."""
    from sklearn.preprocessing import normalize
    p=out/'seed_42'
    v=sparse.load_npz(p/'cache/tfidf.npz')
    f=normalize(v.copy(),axis=1)
    primary=truncate_neighbors(sparse.load_npz(p/'cache/cosine_top200.npz'),data.items,100)
    again=cosine_neighbors(f,data.items,100)
    raw=sparse.load_npz(p/'cache/training_raw.npz')
    delta=content_scores(raw,again)-content_scores(raw,primary)
    dv=f-v; dn=again-primary
    df=np.asarray((sparse.load_npz(p/'cache/tag_counts.npz')>0).sum(axis=0)).ravel()
    docs=int(sum(np.diff(v.indptr)>0))
    result=dict(seed=42,no_tags_meet_20pct_document_threshold=bool(not (df>=.2*docs).any()),
        max_vector_change=float(np.abs(dv.data).max()) if dv.nnz else 0.,
        max_neighbor_change=float(np.abs(dn.data).max()) if dn.nnz else 0.,
        changed_neighbor_entries=int(dn.nnz),
        max_candidate_score_change=float(np.abs(delta.data).max()) if delta.nnz else 0.,
        interpretation='Double-precision renormalization can reorder nearly tied cosine neighbors at the hard top-100 cutoff. This is numerical sensitivity, not evidence of a tag-removal effect. Primary model unchanged.')
    dump_json(out/'reports/numerical_tie_audit.json',result)
    return result


def examples(out,data,per,case_users):
    seed=42; p=out/'seed_42'
    part=np.load(p/'splits/index.npz')['partition']
    raw=sparse.load_npz(p/'cache/training_raw.npz')
    neighbors=truncate_neighbors(sparse.load_npz(p/'cache/cosine_top200.npz'),data.items,100)
    names=data.artists.set_index('id').name.to_dict()
    stats=pd.read_csv(p/'audit/artist_training_statistics.csv')
    common=stats.common_catalog.to_numpy(bool)
    rec=pd.read_csv(p/'recommendations/top20.csv.gz')
    metrics=per.query("seed==42 and catalog=='common' and stage=='test' and k==10")
    chosen=json.loads((p/'audit/selected_ppr.json').read_text())['restart']
    with threadpool_limits(limits=4):
        pr=BipartitePPR(raw,'log').solve(chosen)
    q=user_profiles(raw)
    labels=['Largest PPR advantage over degree','Largest PPR disadvantage to degree','Closest to median PPR-minus-degree difference']
    text=['# Transparent recommendation cases','',
        'Selection is fixed to seed 42. Order users by PPR minus degree NDCG@10; choose the maximum, minimum, and closest to the median (ties by user ID). Extremes are illustrative, not representative population evidence. The median case is included to show a typical difference. **Bold** recommendations are test hits. All original test targets remain in denominators.','']
    def name(i):
        return names.get(int(data.items[i]),f'artist {data.items[i]}').replace('|',' / ')
    rows=[]
    for u,label in zip(case_users,labels):
        e=data.edges.loc[data.edges.u==u]
        train=e.loc[part[e.index]==0].sort_values(['weight','artistID'],ascending=[False,True])
        targets=e.loc[part[e.index]==2,'i'].tolist()
        text += [f'## {label}: user {data.users[u]}','',
            'Top training artists (raw count): '+', '.join(f'{name(row.i)} ({row.weight:,})' for row in train.head(8).itertuples())+'.','',
            'Test artists: '+', '.join(name(i)+(' [outside common catalog]' if not common[i] else '') for i in targets)+'.','']
        table=[]
        for m in MODELS:
            rr=rec.query("user_index==@u and model==@m and catalog=='common' and rank<=10")
            mm=metrics.query('user_index==@u and model==@m').iloc[0]
            words=[('**'+str(names.get(row.artistID,row.artistID))+'**') if row.test_hit else str(names.get(row.artistID,row.artistID)) for row in rr.itertuples()]
            table.append([LABELS[m],f'{mm.ndcg:.4f}',f'{mm.recall:.4f}','; '.join(words)])
            for row in rr.itertuples():
                rows.append(dict(case=label,userID=int(data.users[u]),model=m,rank=row.rank,artistID=row.artistID,artist_name=names.get(row.artistID,str(row.artistID)),test_hit=row.test_hit))
        text += [markdown_table(pd.DataFrame(table,columns=['Model','NDCG@10','Recall@10','Ranked artists'])),'']
        cc=rec.query("user_index==@u and model=='content' and catalog=='common' and rank==1")
        if len(cc):
            j=int(cc.iloc[0].artist_index)
            contribution=q.getrow(u).multiply(neighbors.getcol(j).T).tocsr()
            ix=contribution.indices[np.argmax(contribution.data)] if contribution.nnz else None
            if ix is not None:
                similarity=float(neighbors[ix,j]); contribution_value=float(contribution[0,ix])
                text += [f'The first content recommendation, **{name(j)}**, receives its largest single training-history contribution from **{name(ix)}**: cosine {similarity:.4f}, weighted contribution {contribution_value:.6f}. This is the exact q-weighted top-100-neighbor score contribution; popular artists outside those neighborhoods receive zero from this source.','']
        pp=rec.query("user_index==@u and model=='ppr' and catalog=='common' and rank==1")
        if len(pp):
            j=int(pp.iloc[0].artist_index)
            contribution=pr.a*pr.H[u]*pr.R.getcol(j).toarray().ravel()
            top=np.argsort(-contribution,kind='stable')[:2]
            text += [f'The first PPR recommendation, **{name(j)}**, has {int(stats.iloc[j].degree)} training listeners. Its largest final user-to-artist probability contributions come through anonymous training users '+', '.join(f'{data.users[v]} ({contribution[v]:.6f})' for v in top)+'. These contributions summarize walks of every permitted odd length. Degree uses the same global listener count for every user; strength instead weights heavy listeners by their raw counts.','']
        text += ['The algorithms can disagree because degree counts all listeners equally, strength magnifies high raw counts, PPR reweights reachable listeners by multi-hop proximity to this user, and content uses only the tag-neighborhood overlap of the training profile. These mechanisms explain score construction; they do not establish why a user likes an artist.','']
    (out/'reports/recommendation_examples.md').write_text('\n'.join(text),encoding='utf-8')
    pd.DataFrame(rows).to_csv(out/'reports/recommendation_examples.csv',index=False)


def comparison_table(seed,catalog='common',models=MODELS):
    df=seed.query('catalog==@catalog and stage=="test" and model in @models')
    rows=[]
    for k in [5,10,20]:
        for m in models:
            g=df.query('model==@m and k==@k')
            rows.append([LABELS[m],k]+[mean_sd(g[c],1 if c=='avg_popularity' else 4) for c in ['precision','recall','hit_rate','ndcg','catalog_coverage','avg_popularity','long_tail_proportion','completion']])
    return pd.DataFrame(rows,columns=['Model','K','Precision','Recall','Hit rate','NDCG','Catalog coverage','Avg. degree','Long-tail share','Completion'])


def clean_mathematics(body,a,audits):
    # Use a visible placeholder to preserve TeX commands through transports.
    # Paragraph replacement also repairs early draft escape/control artifacts.
    paragraphs={
        'For seeds 42, 43, 44, 45, 46,':rf'''For seeds 42, 43, 44, 45, 46, sort user and artist IDs and use NumPy's default generator. For history size $n$, validation and test each receive $§max(1,§lfloor0.1n+0.5§rfloor)$ records; training receives the remainder. This is discrete approximate 80/10/10, with exact 40/5/5 for $n=50$. Every seed has {int(audits.training_interactions.iloc[0]):,} training, {int(audits.validation_interactions.iloc[0]):,} validation, and {int(audits.test_interactions.iloc[0]):,} test edges. All {a['evaluated_users']:,} users remain in every evaluation. Edges are disjoint and saved with raw counts, log counts, original IDs, and partition labels.''',
        'Define ':r'''Define $x_{ui}=§log(1+w_{ui})$, and $q_{ui}=x_{ui}/§sum_{j§in I_u^{train}}x_{uj}$. Raw counts remain the strength baseline's input. Normalize $q$ over **all training artists**, including artists without a tag representation; their contribution to content scores is zero. No validation/test refit is performed after selection, so all models share exactly the same training exclusion rule and test evaluation measures the selected training-only model.''',
        'Every graph, degree/strength statistic,':r'''Every graph, degree/strength statistic, profile, IDF, catalog, and popularity grouping is fit on training information. A tag assignment is admitted **only if its exact (tagging user, artist) pair is a training listening edge**. Unique (user, artist, tag) triples then produce $c_{it}=|§{u:u§text{ tagged }i§text{ with }t§}|$. All tags contributed on a held-out pair are removed; other users' training-linked tags on that artist are legitimate shared training information. Tag-only pairs are excluded conservatively even though some could be valid external metadata. Assignment timestamps cannot establish a listening chronology and are not used to simulate one. This policy prevents direct own-held-out tagging leakage but assumes observed metadata on training pairs is available at evaluation time.''',
        'The **primary common catalog**':r'''The **primary common catalog** is the intersection of artists with positive training degree and nonzero controlled tag vectors. The full training graph still includes artists without tags. Restrict candidates only; **do not restrict relevance targets or users**. Precision divides by K, recall by the user's entire original held-out set, and IDCG uses $§min(K,|T_u|)$, even when targets are outside the catalog. Therefore the common catalog's eligibility loss is visible in the result rather than removed by an optimistic denominator. The primary analysis averages across all users including empty content profiles and users with no eligible targets.''',
        '**Degree popularity:**':r'''**Degree popularity:** $d_i=§sum_u§mathbf{1}[(u,i)§in E_{train}]$. **Strength popularity:** $s_i=§sum_{u:(u,i)§in E_{train}}w_{ui}$. Both are global rankings filtered separately for each user's training history. Descending score and ascending actual artist ID resolve all ties deterministically.''',
        '**PPR:**':r'''**PPR:** an undirected bipartite graph has symmetric edge weight $B_{ui}=§log(1+w_{ui})$. Let $R=D_U^{-1}B$ and $C=D_A^{-1}B^§top$. The stationary equation is $§pi_u=(1-r)P^§top§pi_u+r e_u$, with NetworkX `alpha = 1-r`. In row notation, user-node mass $H=r(I-(1-r)^2RC)^{-1}$ and artist mass $F=(1-r)HR$. Because $RC=D_U^{-1/2}(ZZ^§top)D_U^{1/2}$, where $Z=D_U^{-1/2}BD_A^{-1/2}$, a symmetric positive definite Cholesky solve is exact. It uses a small dense user-by-user system and batched sparse artist scoring; no artist-by-artist dense matrix, walk cutoff, sampled users, or sampled candidates are used. This mathematically equivalent solver replaces iterative convergence with a checked stationary residual.''',
        'For each seed independently,':r'''For each seed independently, maximize common-catalog **validation NDCG@10** over $r§in§{0.10,0.15,0.20,0.30§}$, breaking ties toward smaller $r$. All primary splits selected **0.30**. Since this is the grid boundary, the experiment does not establish a global optimum. Test outcomes did not choose $r$.''',
        'The walk expansion ':r'''The walk expansion $F=r§sum_{k§ge0}(1-r)^{2k+1}(RC)^kR$ connects recommendation to odd-length paths. Direct one-edge mass lies on seen artists and is filtered. The first unseen-artist mechanism is the three-step user–artist–user–artist path; longer walks add shared-listening neighborhoods. On a connected undirected component, the nonpersonalized stationary mass is proportional to weighted degree, explaining why diffusion can still favor hubs. Higher restart discounts distant mixing more strongly; it does not remove popularity effects.''',
        '**Content:**':r'''**Content:** smooth IDF is $§mathrm{idf}_t=1+§log[(1+N)/(1+§mathrm{df}_t)]$, where $N$ counts usable training artist documents. TF is the unique-user count $c_{it}$; raw TF times IDF is L2 normalized. Similarity is $S_{ij}=v_i^§top v_j$. Retain each artist's top **100 strictly positive** cosine neighbors, excluding itself; the truncated matrix is generally directed even though original cosine is symmetric. Score $f(u,j)=§sum_{i§in I_u^{train}}q_{ui}S_{ij}$. This equals a training-profile sparse matrix times the neighbor matrix. Similarity products are computed in sparse blocks; a dense catalog squared matrix is never constructed.''',
        'For binary relevance,':r'''For binary relevance, hits are recommended artists in the original validation/test set. Compute each user's Precision@K = hits/K, Recall@K = hits/|targets|, HitRate@K = indicator(hits>0), and NDCG@K = $§sum_{j=1}^K rel_j/§log_2(j+1)$ divided by $§sum_{j=1}^{§min(K,|T|)}1/§log_2(j+1)$, then macro-average users. K is 5, 10, or 20. Short lists have missing slots scored as misses; target denominators do not change. Empty lists score zero on all accuracy metrics.''',
        'The following exploratory PPR variants':r'''The following exploratory PPR variants each tune restart on validation, with the same graph edges, catalogs, users, and test denominators. Raw counts exaggerate heavy-listener/artist edges relative to log counts. Symmetric within-user normalized weights are $B'_{ui}=§log(1+w_{ui})/§sum_j§log(1+w_{uj})$; both undirected directions use $B'$. This leaves the user-to-artist row probabilities $R$ unchanged but changes artist-to-user $C$, removing differences in total log-weight contribution across listeners. It is **not** an independently normalized directed transition chosen arbitrarily in each direction.''',
    }
    for prefix,replacement in paragraphs.items():
        start=body.index(prefix)
        end=body.index(chr(10)*2,start)
        body=body[:start]+replacement.replace('§',chr(92))+body[end:]
    assert not any(c in body for c in [chr(9),chr(13),chr(12),chr(8)])
    return body


def write_report(out,data,seed,per,tuning):
    audits=pd.DataFrame([json.loads((out/f'seed_{s}/audit/preprocessing.json').read_text(encoding='utf-8')) for s in range(42,47)])
    (out/'metrics/catalog_and_preprocessing.csv').write_text(audits.drop(columns=['tags_per_usable_artist_quantiles','positive_content_candidates_per_user_quantiles']).to_csv(index=False),encoding='utf-8')
    at10=seed.query("catalog=='common' and stage=='test' and k==10 and model in @MODELS")
    mean=at10.groupby('model').mean(numeric_only=True)
    boot=pd.read_csv(out/'metrics/paired_cluster_bootstrap.csv')
    b=boot.query("metric=='ndcg' and model=='ppr' and baseline=='degree'").iloc[0]
    table=comparison_table(seed)
    table.to_csv(out/'reports/final_comparison_table.csv',index=False)
    a=data.audit
    ppr=mean.loc['ppr']; degree=mean.loc['degree']; content=mean.loc['content']
    ci_table=boot[['metric','model','baseline','difference','relative_improvement','ci_low','ci_high','positive_splits']].copy()
    for col in ['difference','relative_improvement','ci_low','ci_high']:
        ci_table[col]=ci_table[col].map(lambda x:f'{x:.5f}')
    eligibility=audits[['seed','common_catalog_size','validation_target_eligibility','test_target_eligibility','users_with_no_eligible_test_target','eval_users_with_no_tag_profile','full_catalog_test_cold_targets']].copy()
    for c in ['validation_target_eligibility','test_target_eligibility']:
        eligibility[c]=eligibility[c].map(lambda x:f'{100*x:.2f}%')
    test_sensitivity=seed.query("catalog=='common' and stage=='test' and k==10 and model in ['ppr','ppr_raw','ppr_user_normalized']")
    sensitivity=[]
    for m,g in test_sensitivity.groupby('model',sort=False):
        sensitivity.append([LABELS[m],mean_sd(g.ndcg),mean_sd(g.recall),mean_sd(g.avg_popularity,1)])
    cv=tuning.query("family=='content' or family=='content_tag_ablation'").groupby(['family','mode','parameter']).validation_ndcg10.agg(['mean','std']).reset_index()
    cv['Validation NDCG@10']=[f'{x:.5f} ± {s:.5f}' for x,s in zip(cv['mean'],cv['std'])]
    numerical=json.loads((out/'reports/numerical_tie_audit.json').read_text())
    baseline_val=tuning.query("family=='content' and parameter==100").validation_ndcg10.mean()
    frequent_val=tuning.query("mode=='drop_top10_frequent'").validation_ndcg10.mean()
    rare_val=tuning.query("mode=='drop_single_document'").validation_ndcg10.mean()
    recovery=pd.read_csv(out/'metrics/popularity_group_recovery.csv').query("catalog=='common' and model in @MODELS")
    rtable=[]
    for m in MODELS:
        rr=recovery.query('model==@m').set_index('popularity_group')
        rtable.append([LABELS[m]]+[mean_sd(rr.loc[group,'recovery10']) for group in ['head','long tail','cold (degree 0)']])
    act=pd.read_csv(out/'metrics/activity_groups.csv').query("catalog=='common' and stage=='test' and k==10 and model in @MODELS")
    ac=[]
    for group,g in act.groupby('activity'):
        ac.append([group,int(g.users.iloc[0])]+[mean_sd(g.loc[g.model==m,'ndcg']) for m in MODELS])
    profile=audits.eval_mean_tag_profile_mass.mean()
    runtime=at10[['model','runtime_seconds']].groupby('model').runtime_seconds
    runtable=pd.DataFrame([[LABELS[m],mean_sd(runtime.get_group(m),2)] for m in MODELS],columns=['Model','Selected configuration seconds (mean ± SD)'])
    maxres=max(pd.read_csv(out/f'seed_{s}/audit/ppr_diagnostics.csv').max_stationary_residual.max() for s in range(42,47))
    maxnx=max(x['max_artist_abs_error'] for s in range(42,47) for x in json.loads((out/f'seed_{s}/audit/networkx_reference.json').read_text()))
    total=sum(json.loads((out/f'seed_{s}/complete.json').read_text())['seconds'] for s in range(42,47))
    body=rf'''# Last.fm artist recommendation: executed research report

## Research question and observed finding

To what extent do graph and tag methods recover held-out user–artist interactions, relative to non-personalized popularity, in accuracy, catalog breadth, and popularity bias?

Across five fixed random splits of **{a['evaluated_users']:,} users**, primary log-weighted PPR achieved NDCG@10 **{mean_sd(at10.query("model=='ppr'").ndcg)}**, versus **{mean_sd(at10.query("model=='degree'").ndcg)}** for degree popularity, **{mean_sd(at10.query("model=='strength'").ndcg)}** for raw strength, and **{mean_sd(at10.query("model=='content'").ndcg)}** for top-100 TF-IDF content. PPR's absolute difference from degree was **{b.difference:.5f}** ({100*b.relative_improvement:.1f}% relative), with paired user-cluster bootstrap interval **[{b.ci_low:.5f}, {b.ci_high:.5f}]**. It improved on degree in {int(b.positive_splits)}/5 splits. These are offline recovery results, not causal effects or evidence of live user satisfaction.

## Dataset audit and source availability

The actual TSVs independently contain **{a['users']:,} users, {a['listening_artists']:,} listening artists, and {a['interactions']:,} interactions**, matching the expected counts. There are {a['duplicate_listening_pairs']} duplicate listening pairs, {a['invalid_weights']} nonpositive/nonfinite weights, and {a['missing_listening_values']} missing listening fields. Data were not deduplicated or repaired because those listening problems were absent. Raw SHA-256 hashes were saved and checked unchanged.

The teammate's `analysis.ipynb` and prior analysis outputs were **not supplied in this workspace**. Thus no notebook-specific loading conventions or findings could be inspected. The available dataset README defines the TSV schemas and the underlying weighted bipartite graph. This component does not repeat the descriptive connectivity/projection project or alter original files.

The original tags cover {a['listening_artists_with_any_original_tags']:,}/{a['listening_artists']:,} listening artists and {a['original_tag_covered_listening_interactions']:,}/{a['interactions']:,} listening interactions. There are {a['tag_assignments']:,} assignments but only {a['tags_matching_any_listening_pair']:,} match a recorded listening pair. Of the tagged artist IDs, {a['tagged_artists_without_metadata']} lack artist metadata ({a['tag_assignments_without_metadata']:,} assignments); {a['missing_picture_urls']} picture URLs are absent. There are {a['duplicate_tag_triples']} duplicate tag triples and {a['unknown_tag_ids']} unknown tag IDs. The date audit finds {a['invalid_tag_dates']} invalid dates and {a['tag_dates_before_2000']} dates before 2000; these dates are not used for chronological claims. The timestamp and date files agree on assignment keys. Missing metadata/tag-only relationships remain in the audit and raw files; they cannot enter the training-linked features.

## Experimental design and preprocessing

Listening records are positive **implicit feedback**, not ratings. Absence is not evidence of dislike, and the approximately top-50 histories are censored snapshots. Users with at least ten distinct artists participate: {a['evaluated_users']:,} evaluated and {a['background_users']} background users. Background histories stay entirely in training.

For seeds 42, 43, 44, 45, 46, sort user and artist IDs and use NumPy's default generator. For history size (n), validation and test each receive (max(1,lfloor0.1n+0.5floor)) records; training receives the remainder. This is discrete approximate 80/10/10, with exact 40/5/5 for (n=50). Every seed has {int(audits.training_interactions.iloc[0]):,} training, {int(audits.validation_interactions.iloc[0]):,} validation, and {int(audits.test_interactions.iloc[0]):,} test edges. All {a['evaluated_users']:,} users remain in every evaluation. Edges are disjoint and are saved with raw counts, log counts, original IDs, and partition labels.

Define (x_{{ui}}=log(1+w_{{ui}})), and (q_{{ui}}=x_{{ui}}/sum_{{jin I_u^{{train}}}}x_{{uj}}). Raw counts remain the strength baseline's input. Normalize (q) over **all training artists**, including artists without a tag representation; their contribution to content scores is zero. No validation/test refit is performed after selection, so all models share exactly the same training exclusion rule and the test evaluation measures the selected training-only model.

## Leakage controls and catalog denominators

Every graph, degree/strength statistic, profile, IDF, catalog, and popularity grouping is fit on training information. A tag assignment is admitted **only if its exact (tagging user, artist) pair is a training listening edge**. Unique (user, artist, tag) triples then produce (c_{{it}}=|{{u:u	ext{{ tagged }}i	ext{{ with }}t}}|). All tags contributed on a held-out pair are removed; other users' training-linked tags on that artist are legitimate shared training information. Tag-only pairs are excluded conservatively even though some could be valid external metadata. Assignment timestamps cannot establish a listening chronology and are not used to simulate one. This policy prevents direct own-held-out tagging leakage but assumes observed metadata on training pairs is available at evaluation time.

The **primary common catalog** is the intersection of artists with positive training degree and nonzero controlled tag vectors. The full training graph still includes artists without tags. Restrict candidates only; **do not restrict relevance targets or users**. Precision divides by K, recall by the user's entire original held-out set, and IDCG uses (min(K,|T_u|)), even when targets are outside the catalog. Therefore the common catalog's eligibility loss is visible in the result, rather than removed by an optimistic denominator. The primary analysis averages across all users including empty content profiles and users with no eligible targets.

{markdown_table(eligibility)}

Common catalog size ranges {audits.common_catalog_size.min():,}–{audits.common_catalog_size.max():,}, averaging {audits.common_catalog_size.mean():,.1f}/{len(data.items):,} original listening artists ({100*audits.common_catalog_artist_fraction.mean():.2f}%). It covers on average {100*audits.common_training_interaction_fraction.mean():.2f}% of training edges, {100*audits.common_all_interaction_fraction.mean():.2f}% of original edges, and {100*audits.test_target_eligibility.mean():.2f}% of test targets. The corresponding **macro user test-target eligibility is {100*audits.macro_test_target_eligibility.mean():.2f}%**: this, rather than the pooled target fraction, bounds attainable unconditional macro recall before the K limit. Eligibility is not an accuracy estimate. Counts of users with at least one eligible target appear in `catalog_and_preprocessing.csv`; no user is silently excluded.

The **supplementary full catalog** is all {len(data.items):,} original listening artist IDs, including training-cold artists. All four models have the same candidate catalog and retain the same original targets and users. They rank **positive scores only**, so degree/strength/PPR cannot recover a training-cold artist, and controlled content has no training-cold representation. PPR also abstains outside its reachable component. No zero-score arbitrary ranking or popularity fallback fills missing slots.

Supplementary conditional metrics (`eligible_recall`, `eligible_ndcg`) use common-eligible targets and omit users with zero such targets **only for those explicitly conditional columns**. They must not be substituted for the primary unconditional results. Full-catalog rows retain these columns solely as a common-eligible diagnostic; they are not full-catalog conditional metrics.

## Mathematical models

**Degree popularity:** (d_i=sum_umathbf1[(u,i)in E_{{train}}]). **Strength popularity:** (s_i=sum_{{u:(u,i)in E_{{train}}}}w_{{ui}}). Both are global rankings filtered separately for each user's training history. Descending score and ascending actual artist ID resolve all ties deterministically.

**PPR:** an undirected bipartite graph has symmetric edge weight (B_{{ui}}=log(1+w_{{ui}})). Let (R=D_U^{{-1}}B) and (C=D_A^{{-1}}B^	op). The stationary equation is (pi_u=(1-r)P^	oppi_u+r e_u), with NetworkX `alpha = 1-r`. In row notation, user-node mass (H=r(I-(1-r)^2RC)^{{-1}}) and artist mass (F=(1-r)HR). Because (RC=D_U^{{-1/2}}(ZZ^	op)D_U^{{1/2}}), where (Z=D_U^{{-1/2}}BD_A^{{-1/2}}), a symmetric positive definite Cholesky solve is exact. It uses a small dense user-by-user system and batched sparse artist scoring; no artist-by-artist dense matrix, walk cutoff, sampled users, or sampled candidates are used. This mathematically equivalent solver replaces iterative convergence with a checked stationary residual.

For each seed independently, maximize common-catalog **validation NDCG@10** over (rin{{0.10,0.15,0.20,0.30}}), breaking ties toward smaller (r). All primary splits selected **0.30**. Since this is the grid boundary, the experiment does not establish a global optimum. Test outcomes did not choose (r).

The walk expansion (F=rsum_{{kge0}}(1-r)^{{2k+1}}(RC)^kR) connects recommendation to odd-length paths. Direct one-edge mass lies on seen artists and is filtered. The first unseen-artist mechanism is the three-step user–artist–user–artist path; longer walks add shared-listening neighborhoods. On a connected undirected component, the nonpersonalized stationary mass is proportional to weighted degree, explaining why diffusion can still favor hubs. Higher restart discounts distant mixing more strongly; it does not remove popularity effects.

**Content:** smooth IDF is (mathrm{{idf}}_t=1+log[(1+N)/(1+mathrm{{df}}_t)]), where (N) counts usable training artist documents. TF is the unique-user count (c_{{it}}); raw TF times IDF is L2 normalized. Similarity is (S_{{ij}}=v_i^	op v_j). Retain each artist's top **100 strictly positive** cosine neighbors, excluding itself; the truncated matrix is generally directed even though original cosine is symmetric. Score (f(u,j)=sum_{{iin I_u^{{train}}}}q_{{ui}}S_{{ij}}). This equals a training-profile sparse matrix times the neighbor matrix. Similarity products are computed in sparse blocks; a dense catalog squared matrix is never constructed.

Tag document counts are sparse: usable artists have the per-seed quantiles saved in `preprocessing.json` and individual values in `artist_training_statistics.csv`. On average {audits.rare_single_document_tags.mean():.1f} used tags occur in only one artist document and {audits.ubiquitous_tags_20pct.mean():.1f} in at least 20% of documents. Single-document tags carry {100*audits.rare_tag_feature_mass_fraction.mean():.2f}% of total squared normalized feature mass: they may consume vector norm without connecting different artists. Ubiquitous tags carry {100*audits.ubiquitous_tag_feature_mass_fraction.mean():.2f}%: their lower IDF reduces but does not eliminate broad similarities. See validation-only ablations below. Mean training-profile mass on tagged artists is {profile:.3f}; per-seed zero-profile and zero-positive-candidate counts are recorded, with no hybrid replacement. The top-100 cutoff can lose moderately similar artists even when the user has usable tags.

## Evaluation definitions

For binary relevance, hits are recommended artists in the original validation/test set. Compute each user's Precision@K = hits/K, Recall@K = hits/|targets|, HitRate@K = indicator(hits>0), and NDCG@K = (sum_{{j=1}}^K rel_j/log_2(j+1)) divided by (sum_{{j=1}}^{{min(K,|T|)}}1/log_2(j+1)), then macro-average users. K is 5, 10, or 20. Short lists have missing slots scored as misses; target denominators do not change. Empty lists score zero on all accuracy metrics.

Catalog coverage is the union of returned artists / the named shared catalog size, per model and split. Average recommendation popularity is each user's mean training artist degree over actually returned slots, then macro-averaged over nonempty lists; empty lists have missing popularity, not degree zero. Long-tail share uses the same convention. Completion is the fraction of users receiving K artists; slot fill is returned slots/K. Always inspect completion alongside conditional popularity averages. The long tail comprises positive-degree artists **below** the higher-method training 80th-percentile degree threshold; the head includes all ties at or above the threshold. Thresholds are {', '.join(str(int(x)) for x in audits.head_degree_threshold)} for seeds 42–46. Training-cold degree-zero artists are a separate group. This is an artist-count quantile, not the 80% listening-mass rule.

## Primary results: common catalog, unconditional denominators

Entries are **mean ± sample SD across the five splits**. SD describes split variation, not five independent-cohort standard error. Coverage, long-tail share, and completion are proportions. Average degree is listeners.

{markdown_table(table)}

At K=10, PPR covers {100*ppr.catalog_coverage:.2f}% of the common catalog versus {100*degree.catalog_coverage:.2f}% for degree and {100*content.catalog_coverage:.2f}% for content. Average recommended training degree is {ppr.avg_popularity:.1f}, {degree.avg_popularity:.1f}, and {content.avg_popularity:.1f}, respectively. Long-tail shares are {100*ppr.long_tail_proportion:.2f}%, {100*degree.long_tail_proportion:.2f}%, and {100*content.long_tail_proportion:.2f}%. These differences expose the breadth/popularity tradeoff rather than equating accuracy with catalog diversity.

![Model comparison](../figures/01_model_comparison.png)

![Performance by K](../figures/02_performance_by_k.png)

![Coverage and accuracy](../figures/04_coverage_accuracy.png)

![Recommendation popularity](../figures/05_recommendation_popularity.png)

## Statistical comparisons and repeated splits

NDCG@10 is the primary ranking endpoint. For each model-versus-baseline contrast, compute each user's paired difference in each seed, average those five differences **within that user**, and resample the {a['evaluated_users']:,} user clusters with replacement 5,000 times (fixed bootstrap seed 20261201). Report percentile 95% intervals; Recall@10 is a secondary endpoint. This preserves repeated-user dependence instead of pretending 9,370 user/split records or five seeds are independent samples. These are **pointwise exploratory intervals**, without multiple-comparison adjustment, conditional on the fitted models/splits. Different users share a graph, so residual between-user dependence and full model-refitting uncertainty are not captured. No p-values or population-wide significance claims are made.

{markdown_table(ci_table)}

## User activity and artist popularity robustness

Full observed history size groups were set as 10–39, 40–49, and 50 artists. This dataset's top-50 censoring makes the last group dominant; small groups should not support broad activity-gradient claims. Group entries are macro user NDCG@10 mean ± split SD. Additional training log-count-mass tertiles use training data only and are saved/figured separately; they describe listening intensity within the censored records.

{markdown_table(pd.DataFrame(ac,columns=['Observed history','Users','Degree','Strength','PPR','Content']))}

![Activity groups](../figures/06_user_activity.png)

Target recovery below uses **held-out interaction denominators**, not macro user recall. Target group membership is based on training degree only; unrecommendable and common-ineligible targets remain in their group. `macro_popularity_group_recovery.csv` supplies the alternative user-macro recall among users with at least one target in that group, with explicit user counts.

{markdown_table(pd.DataFrame(rtable,columns=['Model','Head recovery@10','Long-tail recovery@10','Cold recovery@10']))}

![Popularity group recovery](../figures/07_target_popularity_recovery.png)

## Hyperparameter and edge-weight sensitivity

![PPR validation](../figures/03_ppr_validation.png)

The following exploratory PPR variants each tune restart on validation, with the same graph edges, catalogs, users, and test denominators. Raw counts exaggerate heavy-listener/artist edges relative to log counts. Symmetric within-user normalized weights are (B'_{{ui}}=log(1+w_{{ui}})/sum_jlog(1+w_{{uj}})); both undirected directions use (B'). This leaves the user-to-artist row probabilities (R) unchanged but changes artist-to-user (C), removing differences in total log-weight contribution across listeners. It is **not** an independently normalized directed transition chosen arbitrarily in each direction.

{markdown_table(pd.DataFrame(sensitivity,columns=['Weight formulation','Test NDCG@10','Test Recall@10','Avg. degree']))}

Content neighborhood size 100 is the fixed requested primary model. The 50/100/200 comparison and tag ablations below use **validation only**; their favorable or unfavorable results do not switch the primary test model. Ablations zero single-document tag coordinates, coordinates occurring in ≥20% of training documents, or the ten most frequent tag coordinates (ties by tag ID), then renormalize vectors and rebuild top-100 neighbors; IDF and catalog are held fixed to isolate the removal policy. If no tags meet the 20% threshold, that ablation is an identity check. The top-ten ablation supplies a complementary broad-tag comparison at the observed sparsity. These are exploratory feature interventions on validation, not new tuned test results.

{markdown_table(cv[['family','mode','parameter','Validation NDCG@10']])}

Observed validation NDCG@10 is {baseline_val:.5f} for primary top-100 content, {frequent_val:.5f} after removing the ten most frequent tags, and {rare_val:.5f} after removing single-document tags. Broad tags therefore supply useful connectivity under this representation; the single-document ablation shows little average change. These are exploratory validation observations, not selected test improvements. No tag reaches the 20% document threshold in any seed, so that nominal removal is mathematically a no-op. Investigating its tiny nonzero validation differences revealed a **numerical cutoff sensitivity**: re-normalizing seed 42 vectors changed coordinates by at most {numerical['max_vector_change']:.2e}, but nearly tied neighbors at rank 100 can swap, changing a candidate's aggregate score by up to {numerical['max_candidate_score_change']:.5f}. Exact floating scores and artist-ID ties are deterministic in the pinned environment; the top-neighbor truncation is discontinuous at near-ties. The no-removal ablation must not be interpreted as a substantive tag effect. The audit is saved in `numerical_tie_audit.json`; no primary ranking or test model was changed after viewing these diagnostics.

## Supplementary full-catalog results

All {len(data.items):,} original listening artist IDs are candidates. Same users, training history exclusions, original targets, positive-score rule, and validation-selected configurations. This table must not be pooled with common-catalog scores because the ranking competition differs.

{markdown_table(comparison_table(seed,'full'))}

## Representative successes and failures

See [named case explanations](recommendation_examples.md) and [case rows](recommendation_examples.csv). Seed 42's maximum and minimum PPR-minus-degree NDCG@10 differences identify an explicit success and failure; a user closest to the median difference supplies a typical contrast. All ties use ascending user ID. The examples list actual artists, training counts, original held-out targets (including common-ineligible ones), all four recommendation lists, and exact content/PPR source contributions. The outcome-selected extremes illustrate possible behavior and are not evidence of its frequency.

![Named examples](../figures/08_named_recommendation_examples.png)

## Mathematical interpretation and limits of explanation

Degree heterogeneity gives a popularity baseline a substantial advantage on common artists, because high-degree artists have many chances to occur in held-out sets. Strength adds an unequal raw-count weighting that need not track breadth of audience. PPR combines local shared listening with many-hop diffusion, so it can improve personalized ranking while still inheriting weighted-degree attraction. Log weights damp large counts. The content model's sparse vocabulary and directed neighborhood truncation can broaden recommendations but prevent recovery when tags, profile mass, or positive cosine paths are absent. The measured ranking/popularity/coverage values above describe these tradeoffs; explanations about musical semantics are hypotheses because tags are user-generated labels and no preference interviews or intervention are observed.

The result concerns recovery of recorded positive interactions, not discovery of all relevant music. Random splits are not future prediction; unobserved items can still be liked. Tags and listening snapshots have mismatched time information. The conservative tag policy reduces coverage and potentially penalizes content relative to richer external metadata. The common-catalog comparison conditions the candidate space on training tag availability; unconditional target denominators mitigate hidden eligibility removal but do not erase that scope restriction. Full catalog contains cold targets none of these models can identify. History censoring limits activity analyses. Five random seeds quantify split sensitivity, not external replication. Bootstrap intervals condition on trained networks and ignore inter-user network dependence. Fixed restart grid and fixed content neighborhood do not establish either method's best possible tuning. Hard cosine-neighbor cutoffs are numerically sensitive at near-ties; pinned versions and exact ID tie-breaking support reproduction but not bit-identical results under other numeric libraries. All-method identical candidate/exclusion rules ensure a fair comparison of these formulations, not every possible graph/content recommender.

## Runtime, execution, and verification

Five seed experiments took **{total:.1f} seconds in sum**, excluding final aggregation/bootstrap, reporting, notebook execution, and independent verification. Four BLAS threads were used. Content feature construction is recorded separately; baseline row runtimes measure ranking from precomputed global scores. PPR row runtimes include reduced-system preparation plus one selected solve/scoring pass, **not** all four tuning solves or the NetworkX reference. Content row runtimes include training-tag aggregation/TF-IDF fitting, constructing reusable top-200 neighbor lists, and the top-100 scoring/ranking pass. Both catalogs are scored in these timings, so they are not per-user latency or pure single-catalog deployment benchmarks. Detailed per-seed tuning wall times are retained; no convergence failure was silently ignored.

{markdown_table(runtable)}

The exact PPR solver's maximum checked stationary residual across all seeds/restarts/weight modes was **{maxres:.3e}**; the maximum artist-score difference from NetworkX over three predetermined real users per split was **{maxnx:.3e}**. Transition row sums, mass conservation, nonnegative probabilities, correct personalization, component reachability, held-out-edge absence, deterministic filtering, tag membership, and metric denominators have explicit checks. Synthetic tests check known metric values, leakage controls, TF-IDF/cosine behavior, split disjointness, raw popularity statistics, normalized-edge behavior, and repeated-user bootstrap clustering. `verification.json` records the independent saved-artifact checks; `execution_record.md` records actual command outcomes. All figure PNGs have vector PDF counterparts. Package versions and raw hashes are in `environment.json` and `data_audit.json`.

## Conclusion

For this censored Last.fm snapshot and training-linked tag policy, the observed comparison is quantified by the primary table: PPR's NDCG@10 is {ppr.ndcg:.5f}, content's is {content.ndcg:.5f}, and degree popularity's is {degree.ndcg:.5f}. Catalog eligibility, long-tail recovery, and popularity concentration constrain the interpretation. This is reproducible evidence about offline interaction recovery under the specified protocol, not a causal statement about recommendation value.

## Sources and reproducibility

Local source: `../../../../readme.txt` relative to a run report (the actual project dataset README), raw relational TSVs, and preserved SHA-256 hashes. Dataset credit: Cantador, Brusilovsky, and Kuflik, *2nd Workshop on Information Heterogeneity and Fusion in Recommender Systems*, RecSys 2011; follow the local README's noncommercial dataset terms.

Implementation references checked while developing: [NetworkX PageRank documentation](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.link_analysis.pagerank_alg.pagerank.html) for personalization and alpha conventions; [scikit-learn TfidfTransformer documentation](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfTransformer.html) for smooth IDF and L2 normalization. Installed package versions, rather than online documentation version labels, govern this run. All empirical numbers above come from local execution, not those sources.

From the `recommendation` directory, execute `python -m src.experiments --output outputs/run_new`, then `python -m src.verify --output outputs/run_new`, and `python -m src.reporting --output outputs/run_new --execute-notebook`. Use a fresh output path to preserve historical runs. Exact saved-seed reuse is available through `--resume`, which checks configuration and raw hashes. See the component README for testing and artifact details.
'''
    body=clean_mathematics(body,a,audits)
    (out/'reports/scientific_report.md').write_text(body,encoding='utf-8')
    paper=rf'''# Paper-ready Methods and Results

## Methods

We evaluated artist recommendation using the HetRec 2011 Last.fm snapshot ({a['users']:,} users, {len(data.items):,} artists, {len(data.edges):,} listening interactions). Positive listening records were treated as implicit feedback. The {a['evaluated_users']:,} users with at least ten recorded artists received approximately 80/10/10 random training/validation/test partitions at seeds 42–46, while all records from the other {a['background_users']} users remained training background. Listening weights were transformed as log(1 + count) for the graph and normalized within user for content profiles. Raw counts defined the strength baseline. All methods shared training splits, users, unseen-artist exclusion, candidate catalogs, binary relevance, and deterministic tie-breaking.

We compared training listener degree, raw listening strength, weighted undirected bipartite personalized PageRank (PPR), and artist-tag TF-IDF cosine aggregation over each training artist's top 100 positive neighbors. Tags were retained only when the tagging user's corresponding artist listening pair was in training, and counts used unique tagging users. Smooth IDF was fitted on usable training artist documents. The common catalog comprised positive-degree artists with nonzero controlled tag vectors ({audits.common_catalog_size.min():,}–{audits.common_catalog_size.max():,} artists across splits). All original held-out targets, including those outside this catalog, and all evaluated users remained in metric denominators. PPR restart was selected separately per split using validation NDCG@10 over 0.10, 0.15, 0.20, and 0.30. Models were not refitted on validation records. Empty or short lists were scored with missing ranks as misses, without a popularity fallback.

We computed per-user Precision, Recall, Hit Rate, and NDCG at K = 5, 10, and 20, then macro-averaged users. NDCG@10 was the primary endpoint. Catalog coverage measured the fraction of candidate artists appearing in recommendations; popularity was mean training degree over each user's returned recommendations. The long tail comprised positive-degree artists below the training active-catalog 80th-percentile degree threshold. Five-split means and sample standard deviations describe split sensitivity. Paired 95% percentile bootstrap intervals resampled users after averaging each user's five model-minus-baseline differences (5,000 replicates), preserving within-user repeated-split dependence; intervals were exploratory and conditional on fitted graphs.

## Results

Primary NDCG@10 was {mean_sd(at10.query("model=='ppr'").ndcg)} for PPR, {mean_sd(at10.query("model=='content'").ndcg)} for content, {mean_sd(at10.query("model=='degree'").ndcg)} for degree, and {mean_sd(at10.query("model=='strength'").ndcg)} for strength. PPR exceeded degree by {b.difference:.5f} ({100*b.relative_improvement:.1f}% relative; paired user-cluster interval [{b.ci_low:.5f}, {b.ci_high:.5f}]), with positive differences in {int(b.positive_splits)}/5 splits. Recall@10 was {mean_sd(at10.query("model=='ppr'").recall)} for PPR and {mean_sd(at10.query("model=='content'").recall)} for content, versus {mean_sd(at10.query("model=='degree'").recall)} for degree. All splits selected restart 0.30, the upper tested value.

The common catalog contained on average {100*audits.test_target_eligibility.mean():.2f}% of original test targets; excluded targets were counted as misses rather than discarded. At K=10, catalog coverage was {100*ppr.catalog_coverage:.2f}% for PPR, {100*content.catalog_coverage:.2f}% for content, and {100*degree.catalog_coverage:.2f}% for degree. Mean recommendation degree was {ppr.avg_popularity:.1f}, {content.avg_popularity:.1f}, and {degree.avg_popularity:.1f}, respectively, with long-tail shares {100*ppr.long_tail_proportion:.2f}%, {100*content.long_tail_proportion:.2f}%, and {100*degree.long_tail_proportion:.2f}%. Thus ranking accuracy must be considered alongside catalog breadth and popularity concentration. These results concern offline recovery of a censored implicit-feedback snapshot; random splits and contemporary tags do not establish future recommendation utility, and bootstrap intervals omit graph-refitting and between-user dependence.

Full K=5/10/20 tables, full-catalog results, edge-weight sensitivity, target-popularity recovery, and transparent named success/failure cases accompany the scientific report.
'''
    (out/'reports/paper_ready_methods_results.md').write_text(paper,encoding='utf-8')


def notebook(out,execute):
    import nbformat as nbf
    root=Path(__file__).resolve().parents[1]
    n=nbf.v4.new_notebook()
    md=nbf.v4.new_markdown_cell; code=nbf.v4.new_code_cell
    relative_run=Path(os.path.relpath(out,root)).as_posix()
    n.cells=[md('''# Last.fm artist recommendation: executed research narrative

This notebook reads the complete, saved five-seed experiment and explains the question, leakage policy, mathematical methods, and observed results. Raw data and the teammate's files are preserved. Run the documented command to regenerate models; rerunning this notebook regenerates its displays without refitting.

**Question:** How do popularity, personalized bipartite diffusion, and sparse tag similarity compare in held-out artist recovery, catalog breadth, and popularity bias?'''),
        code(f'''from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Markdown, Image
root = Path.cwd()
if not (root / 'src').exists():
    raise RuntimeError('Run this notebook from the recommendation directory')
run = root / {relative_run!r}
seed = pd.read_csv(run / 'metrics/per_seed_all.csv')
per = pd.read_csv(run / 'metrics/per_user_all.csv.gz')
models = ['degree', 'strength', 'ppr', 'content']
audit = json.loads((run / 'data_audit.json').read_text(encoding='utf-8'))
display(pd.Series({{k: audit[k] for k in ['users','listening_artists','interactions','evaluated_users','background_users','duplicate_listening_pairs','invalid_weights']}}).to_frame('Observed'))'''),
        md(r'''## Design and leakage prevention

Each of 1,874 users has at least ten artists and is retained across five random splits. The other 18 users supply training-only background. Validation and test each receive approximately 10% per user. All graph edges and metadata assignments must come from training. A tag assignment is usable only if its **tagger–artist listening pair is in training**. Thus own held-out tags cannot reveal relevance.

The common candidate catalog requires positive training degree and nonzero controlled tag vectors. **All original targets remain in recall and IDCG denominators**; no user is dropped for poor eligibility. The supplementary full catalog has all original listening artists. Short lists get missing-slot misses and no popularity fallback.'''),
        code("coverage = pd.read_csv(run / 'metrics/catalog_and_preprocessing.csv')\ndisplay(coverage[['seed','common_catalog_size','test_target_eligibility','users_with_no_eligible_test_target','eval_users_with_no_tag_profile','training_tag_assignments']])"),
        md(r'''## Mathematical models

Degree counts distinct training listeners and strength sums raw counts. PPR uses symmetric $B_{ui}=\log(1+w_{ui})$, $R=D_U^{-1}B$, $C=D_A^{-1}B^T$, and user mass $H=r(I-(1-r)^2RC)^{-1}$; artist mass is $(1-r)HR$. The exact reduced Cholesky solver is equivalent to the bipartite stationary equation and is checked against NetworkX. Restart is selected with validation NDCG@10 only.

Content counts unique taggers, uses smooth TF-IDF/L2 artist vectors, retains each artist's top 100 positive cosine neighbors, and scores $f(u,j)=\sum_i q_{ui}S_{ij}$ with $q_{ui}=\log(1+w_{ui})/\sum_j\log(1+w_{uj})$. Truncation is directed; no positive path yields an empty recommendation rather than a fallback.'''),
        code("display(Image(filename=str(run / 'figures/03_ppr_validation.png')))\ndisplay(pd.read_csv(run / 'seed_42/metrics/validation_tuning.csv'))"),
        md('''## Primary results

Metrics are computed per user then macro-averaged. NDCG@10 is primary. The table shows mean ± sample SD across splits, which measures split variation rather than independent-cohort uncertainty. Completion, catalog coverage, recommendation degree, and long-tail share accompany accuracy.'''),
        code("display(pd.read_csv(run / 'reports/final_comparison_table.csv'))\ndisplay(Image(filename=str(run / 'figures/01_model_comparison.png')))\ndisplay(Image(filename=str(run / 'figures/02_performance_by_k.png')))"),
        md('''## Paired uncertainty and robustness

Average each user's five paired model differences, then bootstrap users as clusters (5,000 replicates). The pointwise intervals preserve within-user repeated-split dependence but are conditional on fitted graphs, omit between-user network dependence, and are not adjusted for multiple comparisons. No causal or population significance claim follows.'''),
        code("display(pd.read_csv(run / 'metrics/paired_cluster_bootstrap.csv'))\ndisplay(Image(filename=str(run / 'figures/06_user_activity.png')))\ndisplay(Image(filename=str(run / 'figures/07_target_popularity_recovery.png')))"),
        md('''## Breadth and popularity

Catalog coverage counts unique recommended artists within each seed's candidate catalog. Recommendation popularity averages training listener degree over returned slots. Long-tail artists lie below the active-artist 80th percentile; cold targets are separate. Target-popularity recovery uses target interaction denominators, distinct from macro recall.'''),
        code("display(Image(filename=str(run / 'figures/04_coverage_accuracy.png')))\ndisplay(Image(filename=str(run / 'figures/05_recommendation_popularity.png')))"),
        md('''## Transparent named cases

Use seed 42's largest PPR advantage, largest disadvantage, and closest-to-median PPR-minus-degree NDCG@10. Extremes illustrate mechanisms rather than population frequency. The case document includes all held-out targets, actual artist names, and exact content/PPR contribution explanations.'''),
        code("display(Markdown((run / 'reports/recommendation_examples.md').read_text(encoding='utf-8')))\ndisplay(Image(filename=str(run / 'figures/08_named_recommendation_examples.png')))"),
        md('''## Verification, limits, and reproduction

Random splits are not chronological forecasting. Missing interactions are not dislikes. Metadata filtering intentionally sacrifices content coverage. Five seeds are not independent datasets. Fixed restart grids and neighbor counts do not identify global algorithm optima. The detailed report separates observed outcomes from possible explanations.

To rerun from this directory:
```bash
python -m pytest tests -q --basetemp=outputs/pytest_temp
python -m src.experiments --output outputs/run_new
python -m src.verify --output outputs/run_new
python -m src.reporting --output outputs/run_new --execute-notebook
```
Use a fresh output directory for a new run; `--resume` reuses complete seeds after checking configuration and hashes.'''),
        code("display(pd.Series(json.loads((run / 'execution_complete.json').read_text())).to_frame('Execution'))\ndisplay(pd.Series(json.loads((run / 'reports/verification.json').read_text())).drop('seeds').to_frame('Independent verification'))\ndisplay(Markdown((run / 'reports/paper_ready_methods_results.md').read_text(encoding='utf-8')))"),
    ]
    n.metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3'))
    n.cells[4]=md(r'''## Mathematical models

Degree counts distinct training listeners; strength sums raw listening counts. PPR uses symmetric $B_{ui}=§log(1+w_{ui})$, $R=D_U^{-1}B$, $C=D_A^{-1}B^§top$, and user mass $H=r(I-(1-r)^2RC)^{-1}$; artist mass is $(1-r)HR$. The exact reduced Cholesky solver agrees with the bipartite stationary equation and is checked against NetworkX. Restart selection uses validation NDCG@10 only.

Content counts unique taggers, applies smooth TF-IDF/L2, retains each artist's top 100 positive cosine neighbors, and scores $f(u,j)=§sum_i q_{ui}S_{ij}$ with $q_{ui}=§log(1+w_{ui})/§sum_j§log(1+w_{uj})$. The truncated neighbor relation is directed. A missing positive path yields abstention.'''.replace('§',chr(92)))
    path=root/'recommendation.ipynb'
    if execute:
        # This Windows host's separate Jupyter launcher fails with WinError 623.
        # Execute real cells in-process using IPython, retaining MIME displays,
        # exceptions, and execution counts in the standard notebook format.
        runtime=root/'outputs'/'notebook_runtime'
        runtime.mkdir(parents=True,exist_ok=True)
        os.environ['IPYTHONDIR']=str(runtime/'ipython')
        os.environ['JUPYTER_RUNTIME_DIR']=str(runtime/'jupyter')
        from IPython.core.interactiveshell import InteractiveShell
        from IPython.utils.capture import capture_output
        shell=InteractiveShell.instance()
        previous=Path.cwd(); os.chdir(root)
        try:
            for count,cell in enumerate([c for c in n.cells if c.cell_type=='code'],1):
                with capture_output(stdout=True,stderr=True,display=True) as captured:
                    result=shell.run_cell(cell.source,store_history=False)
                if result.error_before_exec or result.error_in_exec:
                    raise RuntimeError(f'Notebook cell {count} failed') from (result.error_before_exec or result.error_in_exec)
                cell.execution_count=count
                cell.outputs=[]
                if captured.stdout:
                    cell.outputs.append(nbf.v4.new_output('stream',name='stdout',text=captured.stdout))
                if captured.stderr:
                    cell.outputs.append(nbf.v4.new_output('stream',name='stderr',text=captured.stderr))
                for output in captured.outputs:
                    cell.outputs.append(nbf.v4.new_output('display_data',data=output.data,metadata=output.metadata))
        finally:
            os.chdir(previous)
        n.metadata['execution_engine']='In-process IPython; separate Windows Jupyter launcher failed with WinError 623'
    nbf.write(n,path)
    nbf.write(n,out/'reports/recommendation.ipynb')
    return path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--execute-notebook',action='store_true')
    p.add_argument('--data-dir',type=Path,default=Path(__file__).resolve().parents[2])
    args=p.parse_args(); out=args.output.resolve()
    assert (out/'execution_complete.json').exists()
    assert (out/'reports/verification.json').exists(),'Run independent verification before report generation'
    data=load_data(args.data_dir)
    seed=pd.read_csv(out/'metrics/per_seed_all.csv')
    per=pd.read_csv(out/'metrics/per_user_all.csv.gz')
    tuning=pd.concat([pd.read_csv(out/f'seed_{s}/metrics/validation_tuning.csv') for s in range(42,47)],ignore_index=True)
    with threadpool_limits(limits=4):
        cases=figures(out,seed,per,tuning,data)
        numerical_tie_audit(out,data)
        examples(out,data,per,cases)
        write_report(out,data,seed,per,tuning)
    path=notebook(out,args.execute_notebook)
    print(f'Reports, nine PNG/PDF figure pairs, and notebook generated: {path}',flush=True)


if __name__=='__main__':
    main()
