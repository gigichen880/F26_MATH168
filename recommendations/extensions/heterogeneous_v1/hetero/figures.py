"""Scientific figures for heterogeneous source comparisons and real-network cases."""
import os
from pathlib import Path
import textwrap
import numpy as np
import pandas as pd
from .common import EXT,MAIN,COMPONENTS,GROUPS
os.environ.setdefault('MPLCONFIGDIR',str(EXT/'outputs/matplotlib_config'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

COLORS=dict(M1='#777777',M2='#a6761d',M3='#2166ac',M4='#358c64',M5='#08306b',M6='#e08214',M7='#7570b3',M8='#c43b3b',M9='#ae4d99',CF='#ca7b35',CS='#377a80',FS='#a693c4')
SHORT=dict(M1='M1 Degree',M2='M2 Strength',M3='M3 PPR',M4='M4 Cosine',M5='M5 Collaborative',M6='M6 Social',M7='M7 Semantic',M8='M8 Global hybrid',M9='M9 Adaptive hybrid')


def save(fig,out,name):
    fig.savefig(out/'figures'/f'{name}.png',dpi=300,bbox_inches='tight')
    fig.savefig(out/'figures'/f'{name}.pdf',bbox_inches='tight')
    plt.close(fig)


def draw(out,seed,per,cases,caseframe):
    (out/'figures').mkdir(exist_ok=True)
    from matplotlib import font_manager
    names={f.name for f in font_manager.fontManager.ttflist}
    families=['DejaVu Sans']+(['Microsoft YaHei'] if 'Microsoft YaHei' in names else [])
    plt.rcParams.update({'font.family':families,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.grid':True,'grid.alpha':.18,'figure.constrained_layout.use':True,'pdf.fonttype':42})
    test=seed.loc[(seed.stage=='test')&seed.model.isin(MAIN)]
    at10=test.loc[test.k==10]
    fig,axs=plt.subplots(2,2,figsize=(12,8))
    for ax,metric,title in zip(axs.flat,['precision','recall','hit_rate','ndcg'],['Precision','Recall','Hit rate','NDCG']):
        for model in MAIN:
            g=test.loc[test.model==model].groupby('k')[metric]
            ax.errorbar([5,10,20],g.mean(),yerr=g.std(),capsize=2,marker='o',ms=3,
                lw=1.3 if model not in ['M8','M9'] else 2,color=COLORS[model],label=SHORT[model],
                linestyle='--' if model in ['M1','M2','M3','M4'] else '-')
        ax.set(xlabel='K',ylabel=title,xticks=[5,10,20],ylim=(0,None))
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc='outside lower center',fontsize=8)
    fig.suptitle('Exploratory extension · identical frozen splits/catalogs · mean ± split SD')
    save(fig,out,'01_accuracy_by_k')
    for name,xcol,xlabel in [('02_accuracy_coverage','catalog_coverage','Catalog coverage@10 (%)'),
        ('08_inter_user_diversity','inter_user_jaccard_distance','Mean pairwise inter-user Jaccard distance@10')]:
        fig,ax=plt.subplots(figsize=(8,5))
        offsets=dict(M1=(6,-8),M2=(6,-8),M3=(-38,-8),M4=(-35,-6),M5=(-20,9),M6=(6,-8),M7=(6,0),M8=(7,-13),M9=(7,8))
        for model in MAIN:
            g=at10.loc[at10.model==model];scale=100 if xcol=='catalog_coverage' else 1
            ax.errorbar(scale*g[xcol].mean(),g.ndcg.mean(),xerr=scale*g[xcol].std(),yerr=g.ndcg.std(),
                fmt='o',color=COLORS[model],capsize=3)
            ax.annotate(model,(scale*g[xcol].mean(),g.ndcg.mean()),xytext=offsets[model],textcoords='offset points',fontsize=9)
        ax.set(xlabel=xlabel,ylabel='NDCG@10',title='Accuracy and exposure breadth · mean ± split SD')
        save(fig,out,name)
    landscape=pd.read_csv(out/'metrics/complete_validation_landscape.csv')
    fig,axs=plt.subplots(1,5,figsize=(15,3.6))
    vmin,vmax=landscape.validation_ndcg10.min(),landscape.validation_ndcg10.max()
    selected=pd.read_csv(out/'metrics/selected_weights.csv')
    for ax,(s,g) in zip(axs,landscape.groupby('seed')):
        x=g.beta+.5*g.gamma;y=np.sqrt(3)/2*g.gamma
        scatter=ax.scatter(x,y,c=g.validation_ndcg10,cmap='viridis',vmin=vmin,vmax=vmax,s=38)
        ax.plot([0,1,.5,0],[0,0,np.sqrt(3)/2,0],color='#333333',lw=.8)
        w=selected.loc[(selected.seed==s)&(selected.model=='M8')].iloc[0]
        ax.scatter(w.beta+.5*w.gamma,np.sqrt(3)/2*w.gamma,s=125,facecolors='none',edgecolors='red',lw=1.6)
        ax.text(-.03,-.035,'C',ha='right');ax.text(1.03,-.035,'F');ax.text(.5,.91,'S',ha='center')
        ax.set_title(f'Seed {s}\n({w.alpha:.1f}, {w.beta:.1f}, {w.gamma:.1f})',fontsize=10)
        ax.set_aspect('equal');ax.set_xlim(-.08,1.08);ax.set_ylim(-.08,.98);ax.axis('off')
    fig.colorbar(scatter,ax=axs,shrink=.7,label='Validation NDCG@10')
    fig.suptitle('Complete 66-point simplex per split · red ring: validation maximum · (C, F, S) weights')
    save(fig,out,'03_validation_weight_simplex')
    ablations=['M5','M6','M7','CF','CS','FS','M8']
    labels=['Collaborative','Social','Semantic','Collaborative + social','Collaborative + semantic','Social + semantic','All three (weights may be zero)']
    fig,ax=plt.subplots(figsize=(9,5))
    for j,model in enumerate(ablations):
        g=at10.loc[at10.model==model] if model in MAIN else seed.loc[(seed.stage=='test')&(seed.k==10)&(seed.model==model)]
        ax.barh(j,g.ndcg.mean(),xerr=g.ndcg.std(),color=COLORS[model],capsize=3)
    ax.axvline(at10.loc[at10.model=='M3','ndcg'].mean(),ls='--',color=COLORS['M3'],label='Frozen PPR mean')
    ax.set_yticks(range(7),labels);ax.invert_yaxis();ax.set(xlabel='NDCG@10',title='Validation-tuned source ablations · test mean ± split SD');ax.legend(fontsize=9)
    save(fig,out,'04_source_ablations')
    chosen=['M3','M5','M6','M7','M8','M9']
    for group,order,name,title in [('friend_group',GROUPS,'05_friendship_degree_groups','Performance by observed friendship degree'),
        ('activity',['10–39 artists','40–49 artists','50 artists'],'06_activity_groups','Performance by complete recorded artist count')]:
        table=pd.read_csv(out/f'metrics/{group}_performance.csv')
        table=table.loc[(table.stage=='test')&(table.k==10)]
        fig,ax=plt.subplots(figsize=(11,5))
        for j,model in enumerate(chosen):
            g=table.loc[table.model==model].groupby(group).ndcg
            means=g.mean().reindex(order);sd=g.std().reindex(order)
            ax.bar(np.arange(len(order))+(j-2.5)*.13,means,.13,yerr=sd,capsize=2,color=COLORS[model],label=SHORT[model])
        counts=per.loc[(per.seed==42)&(per.stage=='test')&(per.k==10)&(per.model=='M3')].groupby(group).size().reindex(order,fill_value=0)
        ax.set_xticks(range(len(order)),[f'{o}\n(n={counts[o]})' for o in order]);ax.set(ylabel='NDCG@10',title=title+' · mean ± split SD')
        ax.set_xlim(-.6,len(order)-.4)
        if group=='friend_group':ax.text(0,.015,'No observed\nzero-friend users',ha='center',fontsize=8)
        ax.legend(ncol=3,fontsize=8)
        save(fig,out,name)
    corr=pd.read_csv(out/'metrics/component_score_correlations_summary.csv')
    overlap=pd.read_csv(out/'metrics/component_list_overlap_summary.csv').query('k==10')
    fig,axs=plt.subplots(1,2,figsize=(10,4.7))
    for ax,frame,column,title,cmap,lower in [(axs[0],corr,'pearson','Eligible-score Pearson correlation','coolwarm',-1),
        (axs[1],overlap,'jaccard','Top-10 within-user list Jaccard similarity','viridis',0)]:
        matrix=np.eye(3);sd=np.zeros((3,3))
        for (a,b),g in frame.groupby(['component_a','component_b']):
            i,j=COMPONENTS.index(a),COMPONENTS.index(b);matrix[i,j]=matrix[j,i]=g[column].mean();sd[i,j]=sd[j,i]=g[column].std()
        im=ax.imshow(matrix,vmin=lower,vmax=1,cmap=cmap)
        for i in range(3):
            for j in range(3):
                color=('white' if matrix[i,j]<.45 else '#111111') if cmap=='viridis' else ('white' if abs(matrix[i,j])>.75 else '#111111')
                ax.text(j,i,f'{matrix[i,j]:.3f}\n± {sd[i,j]:.3f}',ha='center',va='center',fontsize=9,color=color)
        ax.set_xticks(range(3),['Collaborative','Social','Semantic'],rotation=20,ha='right');ax.set_yticks(range(3),['Collaborative','Social','Semantic']);ax.set_title(title,fontsize=10);ax.grid(False)
        fig.colorbar(im,ax=ax,shrink=.8)
    fig.suptitle('Macro user diagnostics, then split mean ± SD · undefined score correlations excluded')
    save(fig,out,'07_component_redundancy')
    # Relationship audit: degree distribution and fixed-pair training-only similarity.
    friendship=pd.read_csv(out/'audit/friendship_users.csv')
    summary=pd.read_csv(out/'audit/friend_nonfriend_similarity_summary.csv')
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    axs[0].hist(friendship.degree,bins=np.arange(.5,120.6,3),color='#ca7b35',edgecolor='white')
    axs[0].set(xlabel='Observed friendship degree',ylabel='Users',title='All 1,892 users; zero isolates')
    for label,color in [('friend','#2166ac'),('nonfriend','#777777')]:
        values=np.concatenate([pd.read_csv(out/f'audit/friend_nonfriend_similarity_seed_{s}.csv.gz').query('kind==@label').cosine.to_numpy() for s in range(42,47)])
        values=np.sort(values)
        axs[1].plot(values,np.arange(1,len(values)+1)/len(values),label=label,color=color)
    axs[1].set(xlabel='Training log-vector L2 cosine',ylabel='Empirical cumulative fraction',title='All friends vs fixed uniform nonfriend sample')
    axs[1].legend();fig.suptitle('Social-data audit · descriptive association, not causal influence')
    save(fig,out,'09_friendship_audit')
    # Actual heterogeneous subgraph; every edge has a preserved numeric provenance row.
    nodes=pd.read_csv(out/'reports/network_example_nodes.csv');edges=pd.read_csv(out/'reports/network_example_edges.csv')
    fig,ax=plt.subplots(figsize=(12,7))
    pos={};nodecolors=dict(User='#dce9f6',Artist='#e2eedf',Tag='#eee3f2')
    for x,kind in enumerate(['User','Artist','Tag']):
        subset=nodes.loc[nodes.kind==kind]
        for row,y in zip(subset.itertuples(),np.linspace(.06,.94,len(subset))):pos[row.node]=(x*1.35,y)
        ax.text(x*1.35,1.04,kind+' nodes',ha='center',fontweight='bold')
    edgecolors={'Friendship':'#d98d23','Training listening':'#4387b5','Training-linked TF-IDF':'#5b985f'}
    for e in edges.itertuples():
        a,b=pos[e.source],pos[e.target]
        if e.relation=='Friendship':
            ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-',connectionstyle='arc3,rad=.65',color=edgecolors[e.relation],lw=1.7,alpha=.8))
        else:ax.plot([a[0],b[0]],[a[1],b[1]],color=edgecolors[e.relation],lw=1,alpha=.55)
    for row in nodes.itertuples():
        x,y=pos[row.node];label=textwrap.fill(str(row.label),width=18)
        ax.text(x,y,label,ha='center',va='center',fontsize=8,
            bbox=dict(boxstyle='round,pad=.35',fc=nodecolors[row.kind],ec='#666666',lw=.7))
    handles=[Line2D([0],[0],color=color,label=label,lw=2) for label,color in edgecolors.items()]
    ax.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,-.12),ncol=3,fontsize=9)
    ax.set(xlim=(-.75,3.5),ylim=(-.03,1.13),title='Observed heterogeneous subgraph · actual friendships, training listens, and controlled tags')
    ax.axis('off');save(fig,out,'10_actual_heterogeneous_network')
    # Full lists are in the case report; the figure displays the first five ranks.
    fig,axs=plt.subplots(4,1,figsize=(15,12))
    order=['M5','M6','M7','M8','M9']
    for ax,(kind,u) in zip(axs,cases):
        table=caseframe.loc[(caseframe.user_index==u)&(caseframe['rank']<=5)]
        uid=int(table.userID.iloc[0]);ax.set(xlim=(.5,5.5),ylim=(-.5,4.6),xticks=range(1,6),yticks=range(5),yticklabels=order)
        for j,model in enumerate(order):
            for row in table.loc[table.model==model].itertuples():
                name=str(row.artist_name);label=textwrap.fill(name[:40]+'…' if len(name)>40 else name,width=25)
                ax.text(row.rank,j,label,ha='center',va='center',fontsize=8,color='white' if row.test_hit else '#222222',
                    bbox=dict(boxstyle='round,pad=.25',fc=COLORS[model] if row.test_hit else '#eeeeee',ec='none'))
        ax.grid(False);ax.set_title(f'{kind} · user {uid} · filled boxes: test hits',fontsize=11);ax.set_xlabel('Rank')
    save(fig,out,'11_named_recommendation_cases')
