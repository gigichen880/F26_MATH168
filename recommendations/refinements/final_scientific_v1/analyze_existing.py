"""Descriptive refinement of frozen results; no model fitting or selection."""
from pathlib import Path
import json
import shutil
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
FROZEN=ROOT/'outputs/run_v2'
MODELS=['degree','strength','ppr','content']
LABELS=dict(degree='Degree popularity',strength='Strength popularity',ppr='PPR',content='TF-IDF content')


def dump(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=lambda x:x.item() if hasattr(x,'item') else str(x)),encoding='utf-8')


def md_table(frame):
    def cell(x):
        return str(x).replace('|',' / ')
    return chr(10).join(['| '+' | '.join(frame.columns)+' |','| '+' | '.join(['---']*len(frame.columns))+' |']+
        ['| '+' | '.join(cell(x) for x in row)+' |' for row in frame.itertuples(index=False,name=None)])


def mean_sd(x,digits=4,percent=False):
    x=x*(100 if percent else 1)
    return f'{x.mean():.{digits}f} ± {x.std(ddof=1):.{digits}f}'+('%' if percent else '')


def run():
    out=HERE/'existing_result_analysis'
    if out.exists():
        raise SystemExit('Existing analysis output present; preserve and version new work.')
    out.mkdir()
    metrics=pd.read_csv(FROZEN/'metrics/per_seed_all.csv')
    primary=metrics.loc[(metrics.stage=='test')&metrics.model.isin(MODELS)].copy()
    primary.to_csv(out/'frozen_test_results_all_k.csv',index=False)
    at10=primary.loc[primary.k==10]
    cols=['ndcg','recall','precision','hit_rate','catalog_coverage','unique_recommended_artists',
        'avg_popularity','long_tail_proportion','completion']
    summary=at10.groupby(['model','catalog'])[cols].agg(['mean','std'])
    summary.columns=['_'.join(c) for c in summary.columns]
    summary.reset_index().to_csv(out/'common_full_k10_summary.csv',index=False)
    rows=[]
    for model in MODELS:
        common=at10.loc[(at10.model==model)&(at10.catalog=='common')]
        full=at10.loc[(at10.model==model)&(at10.catalog=='full')]
        rows.append([LABELS[model],mean_sd(common.ndcg),mean_sd(full.ndcg),mean_sd(common.recall),mean_sd(full.recall),
            mean_sd(common.catalog_coverage,2,True),mean_sd(full.catalog_coverage,2,True),
            f'{common.unique_recommended_artists.mean():.1f}',f'{full.unique_recommended_artists.mean():.1f}'])
    table=pd.DataFrame(rows,columns=['Model','Common NDCG@10','Full NDCG@10','Common Recall@10','Full Recall@10',
        'Common coverage@10','Full coverage@10','Common unique artists','Full unique artists'])
    (out/'common_full_table.md').write_text(md_table(table)+chr(10),encoding='utf-8')
    table.to_csv(out/'common_full_table_formatted.csv',index=False)
    audit=pd.DataFrame([json.loads((FROZEN/f'seed_{seed}/audit/preprocessing.json').read_text(encoding='utf-8')) for seed in range(42,47)])
    audit['train_active_test_target_fraction']=1-audit.full_catalog_test_cold_targets/audit.test_interactions
    audit['full_catalog_formal_test_target_membership']=1.
    audit.to_csv(out/'catalog_eligibility_per_seed.csv',index=False)
    overlap=[]
    for seed in range(42,47):
        common=pd.read_csv(FROZEN/f'seed_{seed}/audit/artist_training_statistics.csv').common_catalog.to_numpy(bool)
        for model in MODELS:
            rec=np.load(FROZEN/f'seed_{seed}/recommendations/{model}.npz')
            a,b=rec['common'][:,:10],rec['full'][:,:10]
            outcount=sum(not common[i] for i in b.ravel() if i>=0)
            overlap.append(dict(seed=seed,model=model,identical_top10_lists=bool(np.array_equal(a,b)),
                users_with_changed_top10=int(np.any(a!=b,axis=1).sum()),full_top10_slots_outside_common=outcount,
                returned_full_slots=int((b>=0).sum())))
    pd.DataFrame(overlap).to_csv(out/'catalog_recommendation_overlap.csv',index=False)
    per=pd.read_csv(FROZEN/'metrics/per_user_all.csv.gz',usecols=['seed','model','catalog','stage','user_index','k','ndcg','recall','avg_popularity'])
    per=per.loc[(per.catalog=='common')&(per.stage=='test')&(per.k==10)&per.model.isin(MODELS)]
    users=per.groupby(['user_index','model'])[['ndcg','recall','avg_popularity']].mean()
    users.reset_index().to_csv(out/'user_means_over_five_splits.csv',index=False)
    acc=users.ndcg.unstack('model')
    pop=users.avg_popularity.unstack('model')
    difference=pd.DataFrame(dict(ppr_minus_content_ndcg=acc.ppr-acc.content,
        ppr_minus_content_recommendation_degree=pop.ppr-pop.content))
    difference['accuracy_direction']=np.sign(difference.ppr_minus_content_ndcg)
    difference['popularity_direction']=np.sign(difference.ppr_minus_content_recommendation_degree)
    difference.to_csv(out/'paired_ppr_content_user_differences.csv')
    difference.groupby(['accuracy_direction','popularity_direction'],dropna=False).size().reset_index(name='users').to_csv(out/'paired_tradeoff_quadrants.csv',index=False)
    corr=[]
    for model in MODELS:
        x=users.xs(model,level='model').dropna(subset=['ndcg','avg_popularity'])
        rho=float(spearmanr(x.ndcg,x.avg_popularity).statistic)
        corr.append(dict(model=model,users=len(x),spearman_ndcg_vs_mean_recommendation_degree=rho,
            interpretation='Descriptive user-level association after averaging splits; no causal or significance claim'))
    pd.DataFrame(corr).to_csv(out/'descriptive_popularity_correlations.csv',index=False)
    recovery=pd.read_csv(FROZEN/'metrics/popularity_group_recovery.csv')
    recovery.loc[recovery.model.isin(MODELS)].to_csv(out/'frozen_popularity_group_recovery.csv',index=False)
    means=at10.loc[at10.catalog=='common'].groupby('model')[cols].mean()
    paired=dict(evaluated_users=len(acc),ppr_higher_ndcg_users=int((difference.ppr_minus_content_ndcg>0).sum()),
        equal_ndcg_users=int((difference.ppr_minus_content_ndcg==0).sum()),
        content_higher_ndcg_users=int((difference.ppr_minus_content_ndcg<0).sum()),
        users_with_comparable_popularity=int(difference.ppr_minus_content_recommendation_degree.notna().sum()),
        ppr_higher_accuracy_and_higher_popularity_users=int(((difference.ppr_minus_content_ndcg>0)&(difference.ppr_minus_content_recommendation_degree>0)).sum()),
        ppr_higher_accuracy_without_higher_popularity_users=int(((difference.ppr_minus_content_ndcg>0)&(difference.ppr_minus_content_recommendation_degree<=0)).sum()))
    summary=dict(common_catalog_size_mean=float(audit.common_catalog_size.mean()),
        common_catalog_min=int(audit.common_catalog_size.min()),common_catalog_max=int(audit.common_catalog_size.max()),
        common_pooled_test_membership=float(audit.test_target_eligibility.mean()),
        common_macro_user_test_membership=float(audit.macro_test_target_eligibility.mean()),
        full_catalog_test_membership=1.,full_catalog_positive_training_degree_test_fraction=float(audit.train_active_test_target_fraction.mean()),
        common_no_eligible_target_users_by_seed=audit.users_with_no_eligible_test_target.tolist(),
        content_common_and_full_rankings_identical=all(x['identical_top10_lists'] for x in overlap if x['model']=='content'),
        baseline_common_and_full_rankings_identical=all(x['identical_top10_lists'] for x in overlap if x['model'] in ['degree','strength']),
        primary_common_k10_means=means.to_dict('index'),paired_user_summary=paired,
        ppr_vs_degree_ndcg_relative=float(means.loc['ppr','ndcg']/means.loc['degree','ndcg']-1),
        ppr_vs_degree_recommended_degree_reduction=float(1-means.loc['ppr','avg_popularity']/means.loc['degree','avg_popularity']),
        content_vs_ppr_recommended_degree_reduction=float(1-means.loc['content','avg_popularity']/means.loc['ppr','avg_popularity']),
        content_vs_ppr_coverage_ratio=float(means.loc['content','catalog_coverage']/means.loc['ppr','catalog_coverage']))
    dump(out/'analysis_summary.json',summary)
    # Exactly four existing figures, copied without editing either raster/vector.
    figures=HERE/'paper_figures'; figures.mkdir()
    chosen=['01_model_comparison','04_coverage_accuracy','05_recommendation_popularity','07_target_popularity_recovery']
    provenance=[]
    for number,stem in enumerate(chosen,1):
        for extension in ['png','pdf']:
            src=FROZEN/'figures'/f'{stem}.{extension}'
            dst=figures/f'figure_{number}_{stem[3:]}.{extension}'
            shutil.copyfile(src,dst)
            digest=hashlib.sha256(dst.read_bytes()).hexdigest()
            assert digest==hashlib.sha256(src.read_bytes()).hexdigest()
            provenance.append(dict(figure=number,source=src.relative_to(ROOT).as_posix(),copy=dst.relative_to(HERE).as_posix(),sha256=digest))
    pd.DataFrame(provenance).to_csv(figures/'provenance.csv',index=False)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    run()
