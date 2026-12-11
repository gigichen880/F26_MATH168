"""Portable quantitative figures. Reads verified CSVs; never runs model selection."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
SCRIPT=Path(__file__).resolve()
portable=SCRIPT.parent.parent/'figure_source_data/optimization_v1'
DATA=portable if portable.exists() else SCRIPT.parent/'outputs/run_o1/figure_source_data'
OUT=SCRIPT.parent.parent/'figures/optimization_v1' if portable.exists() else SCRIPT.parent/'outputs/run_o1/figures'
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':14,'axes.labelsize':16,'axes.titlesize':18,'xtick.labelsize':12,'ytick.labelsize':12,'legend.fontsize':12,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
LABEL={'RANDOM':'Uniform random','M1':'Degree','M2':'Strength','M3':'Frozen PPR','M4':'TF-IDF','M5':'Three-step','M6':'Social','M7':'Semantic','M8':'Original M8','M9':'Adaptive M9','PPR_TUNED':'Tuned PPR','DEGREE_TUNED':'Degree-sensitive','FINAL_HYBRID':'Selected hybrid'}
COLOR={'RANDOM':'#B9C0C6','M1':'#73808C','M2':'#A87943','M3':'#2266AA','M4':'#8B58A8','M5':'#36A4BA','M8':'#008675','M9':'#4E943A','PPR_TUNED':'#5B95C8','DEGREE_TUNED':'#D18A24','FINAL_HYBRID':'#C94E42'}
MAIN=['RANDOM','M1','M2','M3','M4','M8','FINAL_HYBRID'];manifest=[]
def read(name):return pd.read_csv(DATA/name)
def save(fig,ident,title,sources,caption,caveat,stage='test'):
    fig.suptitle(title,fontsize=21,fontweight='bold');fig.tight_layout(rect=(0,0,1,.94))
    stem=OUT/ident
    for ext in ['png','svg','pdf']:fig.savefig(stem.with_suffix('.'+ext),dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    manifest.append({'id':ident,'title':title,'filename':ident,'sources':sources,'caption':caption,'caveat':caveat,'stage':stage,'kind':'empirical','formats':['png','svg','pdf']})
def profile(land,family,parameter):
    z=land[land.family==family].copy();z[parameter]=z.recipe.map(lambda t:json.loads(t)[parameter])
    # Optimize only weights inside a parameter value, separately per saved split.
    z=z.sort_values(['validation_ndcg10','validation_recall10'],ascending=False).groupby(['seed',parameter],as_index=False).first()
    return z
def main():
    seed=read('per_seed_all.csv');common=seed[seed.catalog=='common'];land=read('complete_validation_landscape.csv')
    random=read('random_analytical_and_monte_carlo.csv')
    q=common[common.k==10].copy()
    fig,axes=plt.subplots(1,2,figsize=(16,7))
    for ax,metric in zip(axes,['ndcg','recall']):
        g=q.groupby('model')[metric].agg(['mean','std'])
        chance=random[(random.stage=='test')&(random.k==10)&(random.metric==metric)].analytical_expectation
        g.loc['RANDOM']=[chance.mean(),chance.std(ddof=1)]
        z=g.reindex(MAIN);ax.bar(range(len(MAIN)),z['mean'],yerr=z['std'],color=[COLOR[m] for m in MAIN],capsize=4)
        ax.set(xticks=range(len(MAIN)),xticklabels=[LABEL[m] for m in MAIN],ylabel=metric.upper()+'@10');ax.tick_params(axis='x',rotation=35);ax.grid(axis='y',alpha=.15)
        ax.annotate(f'Exact chance\n{chance.mean():.5f}',(0,chance.mean()),xytext=(0,.025),ha='center',arrowprops={'arrowstyle':'-'},fontsize=12)
    save(fig,'O01_main_accuracy','Exact random baseline, original methods and selected hybrid',
      ['per_seed_all.csv','random_analytical_and_monte_carlo.csv'],
      'Common-catalog test NDCG@10 and Recall@10; bars show five-split mean and SD. Uniform random uses its exact analytical expectation. The final hybrid was selected solely on validation before any new test evaluation.',
      'All original users and targets remain in denominators. New comparisons are exploratory.')
    fail=read('failure_decomposition.csv').query("catalog=='common' and k==10")
    ms=['M3','M4','M5','M6','M7','M8','FINAL_HYBRID'];fig,ax=plt.subplots(figsize=(14,7));bottom=np.zeros(len(ms))
    for col,label,color in [('recovered','Recovered','#008675'),('ranking_failure','Positive score, below 10','#6B91B0'),('support_failure','Eligible, zero score','#DEAE56'),('candidate_failure','Outside catalog','#D5D9DD')]:
        v=fail.groupby('model')[col].mean().reindex(ms).to_numpy();ax.bar(range(len(ms)),v,bottom=bottom,label=label,color=color);bottom+=v
    ax.set(xticks=range(len(ms)),xticklabels=[LABEL.get(m,m) for m in ms],ylabel='Mean fraction of original targets per user');ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(bbox_to_anchor=(1.02,1),loc='upper left')
    save(fig,'O02_failure_decomposition','Distinguishing eligibility, support and ranking failures',['failure_decomposition.csv'],
      'Mutually exclusive target outcomes at K=10, computed as user-level fractions and then averaged over users and splits. Recovered share equals macro Recall@10.',
      'Score support is not ranking success; no difficult or ineligible target is removed.')
    ceil=read('oracle_ceilings_per_seed.csv').query("catalog=='common' and k==10");ms=['M3','M4','M8','FINAL_HYBRID']
    fig,axes=plt.subplots(1,2,figsize=(15,7))
    for ax,metric in zip(axes,['recall','ndcg']):
        for off,col,label,color in [(-.24,'candidate_'+metric+'_oracle','Candidate oracle','#D4DADF'),(0,'support_'+metric+'_oracle','Support oracle','#99B6CB'),(.24,metric,'Actual','#008675')]:
            data=ceil if col!=metric else q
            z=data.groupby('model')[col].agg(['mean','std']).reindex(ms)
            ax.bar(np.arange(len(ms))+off,z['mean'],yerr=z['std'],width=.23,color=color,label=label,capsize=3)
        ax.set(xticks=range(len(ms)),xticklabels=[LABEL[m] for m in ms],ylabel=metric.upper()+'@10')
    axes[-1].legend(bbox_to_anchor=(1.02,1),loc='upper left')
    save(fig,'O03_oracle_ceilings','Actual accuracy versus information-availability ceilings',['oracle_ceilings_per_seed.csv','per_seed_all.csv'],
      'Actual Recall/NDCG compared with candidate-constrained and positive-score-support oracle ceilings under identical original target denominators. Bars show split mean and SD.',
      'Oracles use held-out relevance and are not deployable model performance.')
    fig,ax=plt.subplots(figsize=(12,7));p=profile(land,'PPR_TUNED','r')
    g=p.groupby('r').validation_ndcg10.agg(['mean','std']);ax.errorbar(g.index,g['mean'],yerr=g['std'],marker='o',capsize=4,color=COLOR['M3'])
    baseline=land[(land.family=='original_reference')&land.recipe.map(lambda t:json.loads(t).get('name')=='M5')].validation_ndcg10.mean()
    ax.axhline(baseline,color=COLOR['M5'],linestyle='--',label='Three-step validation mean');ax.axvline(.3,color='#777777',linestyle=':',label='Frozen restart')
    ax.set(xlabel='Restart probability r',ylabel='Validation NDCG@10',xticks=g.index);ax.tick_params(axis='x',rotation=45);ax.legend();ax.grid(alpha=.15)
    save(fig,'O04_ppr_restart','Expanded PPR restart search uses validation only',['complete_validation_landscape.csv'],
      'Five-split validation mean and SD across all 12 preregistered restart values, using exact numerically scaled unseen PPR scores. Dashed line is the three-step validation reference.',
      'No restart is chosen from test performance; the upper boundary remains a finite searched value.',stage='validation')
    z=land[land.family=='LOCAL_TUNED'].copy();z[['w3','w5','w7']]=np.array(z.recipe.map(lambda t:json.loads(t)['weights']).tolist())
    fig,axes=plt.subplots(1,5,figsize=(21,5))
    lo,hi=z.validation_ndcg10.min(),z.validation_ndcg10.max()
    for ax,(s,d) in zip(axes,z.groupby('seed')):
        sc=ax.scatter(d.w5+.5*d.w7,np.sqrt(3)/2*d.w7,c=d.validation_ndcg10,cmap='viridis',vmin=lo,vmax=hi,s=100)
        best=d.sort_values(['validation_ndcg10','validation_recall10'],ascending=False).iloc[0]
        ax.scatter(best.w5+.5*best.w7,np.sqrt(3)/2*best.w7,s=280,facecolor='none',edgecolor='#C94E42',linewidth=2)
        ax.plot([0,1,.5,0],[0,0,np.sqrt(3)/2,0],color='#666666',linewidth=1);ax.text(0,-.08,'3-step',ha='center');ax.text(1,-.08,'5-step',ha='center');ax.text(.5,.94,'7-step',ha='center');ax.set(title=f'Seed {s}',aspect='equal',xlim=(-.12,1.12),ylim=(-.15,1.03));ax.axis('off')
    fig.subplots_adjust(left=.02,right=.88,top=.8,bottom=.1,wspace=.18);cax=fig.add_axes([.925,.25,.012,.45]);fig.colorbar(sc,cax=cax,label='Validation NDCG@10')
    # save() tight_layout is skipped for the manually placed colorbar.
    title='Finite-order diffusion: independent path-length weights';fig.suptitle(title,fontsize=21,fontweight='bold')
    ident='O05_finite_order_simplex'
    for ext in ['png','svg','pdf']:fig.savefig((OUT/ident).with_suffix('.'+ext),dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig);manifest.append({'id':ident,'title':title,'filename':ident,'sources':['complete_validation_landscape.csv'],'caption':'All 66 eligible-normalized mixtures of three-, five- and seven-step paths per split. Color is validation NDCG@10; rings identify validation-selected choices.','caveat':'Longer paths are not presumed helpful; simplex boundary solutions are retained.','stage':'validation','kind':'empirical','formats':['png','svg','pdf']})
    fig,axes=plt.subplots(1,2,figsize=(15,7));p=profile(land,'DEGREE_TUNED','lambda')
    for ax,col,title in zip(axes,['validation_ndcg10','validation_recall10'],['NDCG@10','Recall@10']):
        g=p.groupby('lambda')[col].agg(['mean','std']);ax.errorbar(g.index,g['mean'],yerr=g['std'],color=COLOR['DEGREE_TUNED'],marker='o',capsize=4);ax.set(xlabel=r'Artist-strength parameter $\lambda$',ylabel='Validation '+title,xticks=g.index);ax.grid(alpha=.15)
    save(fig,'O06_degree_sensitive','Strength-sensitive diffusion between heat and probability spreading',['complete_validation_landscape.csv'],
      'Validation accuracy across the preregistered weighted HeatS–ProbS parameter grid. Points and bars are split mean and SD; lambda=1 exactly reproduces three-step probability spreading.',
      'The log-count, row-vector implementation is an adaptation of the original binary formulation.',stage='validation')
    fig,axes=plt.subplots(1,2,figsize=(15,7))
    for ax,family,param,title in [(axes[0],'H_CALIBRATED','power','Shared score exponent'),(axes[1],'H_RRF','c','Reciprocal-rank offset')]:
        p=profile(land,family,param);g=p.groupby(param).validation_ndcg10.agg(['mean','std'])
        ax.errorbar(g.index,g['mean'],yerr=g['std'],color=COLOR['M8'],marker='o',capsize=4);ax.set(xlabel=title,ylabel='Validation NDCG@10',xticks=g.index);ax.grid(alpha=.15)
    save(fig,'O07_fusion_calibration','How score concentration and rank fusion affect validation accuracy',['complete_validation_landscape.csv'],
      'Validation NDCG@10 for shared power calibration and reciprocal-rank fusion, after separately selecting the 66-point global weight grid within each split and parameter value.',
      'Power calibration preserves each source ranking and support; its effect is on fusion. These are validation profiles, not new test selections.',stage='validation')
    ms=['H_RESELECTED_BASE','H_COLLAB_ONLY','H_SEMANTIC_ONLY','H_SOCIAL_ONLY','H_CALIBRATED','H_RRF','H_NETWORK','H_NETWORK_SOCIAL','H_SPECTRAL_BLEND','FINAL_HYBRID']
    labels=['Base','Collab only','Semantic only','Social only','Power','RRF','Collab+sem','+social','+spectral','Selected']
    fig,ax=plt.subplots(figsize=(16,7));g=q.groupby('model').ndcg.agg(['mean','std']).reindex(ms)
    ax.bar(range(len(ms)),g['mean'],yerr=g['std'],color=[COLOR['M8']]*9+[COLOR['FINAL_HYBRID']],capsize=4);ax.set(xticks=range(len(ms)),xticklabels=labels,ylabel='Test NDCG@10');ax.tick_params(axis='x',rotation=35)
    save(fig,'O08_modification_ablations','Individual and cumulative modifications on preserved test targets',['per_seed_all.csv'],
      'Test NDCG@10 for preregistered individual replacements and cumulative hybrid stages, with five-split SD. Every parameter was selected on validation before test evaluation.',
      'Increments are conditional on formulation and retuning, interact, and are not additive or causal source attributions.')
    p=land[land.family=='SPECTRAL_TUNED'].copy();p['dimension']=p.recipe.map(lambda t:json.loads(t)['dimension']);p['form']=p.recipe.map(lambda t:json.loads(t)['form'])
    fig,ax=plt.subplots(figsize=(12,7))
    for form,color in [('normalized','#2266AA'),('log','#D18A24')]:
        g=p[p['form']==form].groupby('dimension').validation_ndcg10.agg(['mean','std'])
        ax.errorbar(g.index,g['mean'],yerr=g['std'],label=form,color=color,marker='o',capsize=4)
    ax.set(xlabel='Truncated spectral dimension',ylabel='Validation NDCG@10',xscale='log',xticks=[8,16,32,64,128],xticklabels=[8,16,32,64,128]);ax.legend();ax.grid(alpha=.15)
    save(fig,'O09_spectral_dimension','Low-rank structure: validation by dimension and normalization',['complete_validation_landscape.csv'],
      'Validation NDCG@10 for normalized-network and direct log-matrix truncated SVD, at the five preregistered dimensions; error bars show split SD.',
      'Negative reconstruction scores are clipped to zero; formulation and dimension are not selected on test.',stage='validation')
    fig,ax=plt.subplots(figsize=(13,7))
    for m in ['M1','M2','M3','M4','M8','PPR_TUNED','DEGREE_TUNED','FINAL_HYBRID']:
        z=q[q.model==m];x=z.catalog_coverage.mean();y=z.ndcg.mean()
        ax.errorbar(x,y,xerr=z.catalog_coverage.std(),yerr=z.ndcg.std(),fmt='o',capsize=3,color=COLOR[m],label=LABEL[m])
    ax.set(xlabel='Catalog coverage@10',ylabel='NDCG@10');ax.xaxis.set_major_formatter(PercentFormatter(1));ax.legend(bbox_to_anchor=(1.02,1),loc='upper left');ax.grid(alpha=.15)
    save(fig,'O10_accuracy_coverage','Accuracy and catalog coverage after validation-selected optimization',['per_seed_all.csv'],
      'Common-catalog test NDCG@10 versus coverage, with five-split means and SD. Original references and selected exploratory configurations share the same users, targets and candidates.',
      'Coverage and accuracy measure different outcomes; greater accuracy may still increase popularity concentration.')
    h=read('target_rank_histogram.csv');fig,ax=plt.subplots(figsize=(12,7))
    for m in ['M3','M8','FINAL_HYBRID']:
        z=h[h.model==m].groupby('rank').targets.sum().sort_index();denom=h[h.model==m].original_targets.groupby(h[h.model==m].seed).first().sum()
        ax.step(z.index,z.cumsum()/denom,where='post',color=COLOR[m],label=LABEL[m])
    ax.set(xlabel='Exact held-out target rank',ylabel='Cumulative fraction of all original test targets',xscale='log');ax.axvline(10,color='#777777',linestyle='--');ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend();ax.grid(alpha=.15)
    save(fig,'O11_target_rank_distribution','Where do held-out targets move in the ranking?',['target_rank_histogram.csv'],
      'Pooled cumulative original-target recovery by exact rank for frozen PPR, original M8 and the validation-selected hybrid. Ineligible and unsupported targets remain in the denominator.',
      'This target-micro curve differs from user-macro Recall. The plateau need not reach one.')
    fig,axes=plt.subplots(1,3,figsize=(18,6));catalogs=['common','training_active','full_original'];ms=['M3','M8','PPR_TUNED','FINAL_HYBRID']
    for ax,col,label in zip(axes,['recall','ndcg','catalog_coverage'],['Recall@10','NDCG@10','Coverage@10']):
        for m in ms:
            g=seed[(seed.model==m)&(seed.k==10)].groupby('catalog')[col].agg(['mean','std']).reindex(catalogs)
            ax.errorbar(range(3),g['mean'],yerr=g['std'],color=COLOR[m],label=LABEL[m],marker='o',capsize=3)
        ax.set(xticks=range(3),xticklabels=['Common','Active','Original'],ylabel=label);ax.grid(alpha=.15)
    axes[-1].legend(bbox_to_anchor=(1.02,1),loc='upper left')
    save(fig,'O12_catalog_expansion','Separate catalog-expansion track with transferred parameters',['per_seed_all.csv'],
      'Test accuracy and coverage across frozen common, training-active and full-original catalogs. Parameters and weights are transferred from common-validation selection without expanded-catalog tuning.',
      'Catalog denominators differ. Full-original cold candidates can raise candidate oracles without receiving positive model scores.')
    fig,axes=plt.subplots(1,2,figsize=(15,7))
    z=land[land.family=='SEMANTIC_TUNED'].copy();z['eta']=z.recipe.map(lambda t:json.loads(t)['eta']);g=z.groupby('eta').validation_ndcg10.agg(['mean','std'])
    axes[0].errorbar(g.index,g['mean'],yerr=g['std'],marker='o',capsize=3,color=COLOR['M4']);axes[0].set(xlabel='Semantic diffusion fraction eta',ylabel='Validation NDCG@10')
    z=land[land.family=='SOCIAL_TUNED'].copy();z['delta']=z.recipe.map(lambda t:json.loads(t)['delta']);z['tau']=z.recipe.map(lambda t:json.loads(t)['tau'])
    for tau,color in [(0,'#D18A24'),(10,'#2266AA')]:
        g=z[z.tau==tau].groupby('delta').validation_ndcg10.agg(['mean','std'])
        axes[1].errorbar(g.index,g['mean'],yerr=g['std'],marker='o',capsize=3,label=f'tau={tau}',color=color)
    axes[1].set(xlabel='Friend-similarity exponent delta',ylabel='Validation NDCG@10');axes[1].legend()
    save(fig,'O13_semantic_social','Semantic combination and social reliability: validation evidence',['complete_validation_landscape.csv'],
      'Validation performance of the semantic diffusion/cosine mixture and training-similarity-weighted friendship with or without evidence shrinkage, summarized across five splits.',
      'Stronger standalone social performance does not establish incremental value in the full hybrid.',stage='validation')
    z=random[(random.stage=='test')&(random.k==10)];fig,axes=plt.subplots(1,4,figsize=(19,6))
    for ax,metric in zip(axes,['precision','recall','hit_rate','ndcg']):
        g=z[z.metric==metric].sort_values('seed');x=np.arange(len(g))
        ax.plot(x,g.analytical_expectation,'o',color='#222222',label='Exact expectation')
        ax.errorbar(x,g.monte_carlo_mean,yerr=1.96*g.analytic_monte_carlo_standard_error,fmt='s',capsize=4,color='#008675',label='100 repeats ± 1.96 MC SE')
        ax.set(xticks=x,xticklabels=g.seed,ylabel=metric+'@10',xlabel='Split seed');ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0))
    axes[-1].legend(bbox_to_anchor=(1.02,1),loc='upper left')
    save(fig,'O14_random_expectation_check','Exact chance expectations agree with uniform random simulation',['random_analytical_and_monte_carlo.csv'],
      'Per-split exact uniform-random expectations and Monte Carlo means at K=10. Error bars use the analytical standard error of 100 independent user-sampling repetitions.',
      'Monte Carlo uncertainty is different from SD across saved splits; no favorable random seed is selected.')
    hist=read('recommended_degree_histogram.csv');fig,ax=plt.subplots(figsize=(12,7))
    for model in ['M3','M8','DEGREE_TUNED','FINAL_HYBRID']:
        z=hist[hist.model==model].groupby('training_degree').slots.sum().sort_index()
        ax.step(z.index,z.cumsum()/z.sum(),where='post',color=COLOR[model],label=LABEL[model])
    ax.set(xlabel='Recommended artist training listener degree',ylabel='Cumulative returned-slot fraction',xscale='log')
    ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend();ax.grid(alpha=.15)
    save(fig,'O15_popularity_distribution','Lower mean popularity does not imply greater long-tail exposure',['recommended_degree_histogram.csv'],
      'Exact cumulative training-degree distribution of returned Top-10 slots pooled over users and five splits for frozen PPR, original M8, strength-sensitive diffusion and the selected hybrid.',
      'This pooled-slot distribution differs from macro user average popularity. Long tail is degree 1–2; the chosen accuracy objective can concentrate exposure in a smaller middle-popularity catalog.')
    pd.DataFrame(manifest).to_json(OUT/'figure_manifest.json',orient='records',indent=2,force_ascii=False)
    print('Optimization figures generated:',len(manifest),flush=True)

if __name__=='__main__':main()
