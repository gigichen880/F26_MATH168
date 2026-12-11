"""Interpret completed results; never select models from test performance."""
from core import *

def build():
    assert (O/'aggregation_complete.json').exists()
    reports=O/'reports';reports.mkdir(exist_ok=True)
    ms=pd.read_csv(O/'metrics/summary.csv',float_precision='round_trip')
    main=ms.query("catalog=='common' and k==10").set_index('model')
    boot=pd.read_csv(O/'metrics/paired_user_cluster_bootstrap.csv',float_precision='round_trip')
    chance=pd.read_csv(O/'metrics/random_analytical_and_monte_carlo.csv',float_precision='round_trip')
    cv=pd.read_csv(O/'metrics/complete_validation_landscape.csv',float_precision='round_trip')
    fail=pd.read_csv(O/'metrics/failure_decomposition.csv',float_precision='round_trip')
    ceil=pd.read_csv(O/'metrics/oracle_ceilings_per_seed.csv',float_precision='round_trip')
    recovery=pd.read_csv(O/'metrics/target_popularity_recovery.csv',float_precision='round_trip')
    rand=chance.query("stage=='test' and k==10").groupby('metric').analytical_expectation.agg(['mean','std'])
    table=[]
    labels={'M1':'Degree','M2':'Strength','M3':'Frozen PPR (r=0.30)','M4':'TF-IDF top-100','M5':'Three-step','M8':'Original M8','M9':'Adaptive M9',
       'PPR_TUNED':'New validation-tuned PPR','DEGREE_TUNED':'Degree-sensitive diffusion','FINAL_HYBRID':'Final validation-selected hybrid'}
    for model in labels:
        r=main.loc[model]
        table.append({'Model':labels[model],'NDCG@10':f'{r.ndcg_mean:.5f} ± {r.ndcg_std:.5f}',
          'Recall@10':f'{r.recall_mean:.5f} ± {r.recall_std:.5f}','Coverage':f'{100*r.catalog_coverage_mean:.2f}%',
          'Mean degree':f'{r.avg_popularity_mean:.1f}','Long-tail slots':f'{100*r.long_tail_proportion_mean:.2f}%','Inter-user distance':f'{r.inter_user_jaccard_distance_mean:.4f}'})
    tab=pd.DataFrame(table)
    comparisons=[]
    for ref in ['M3','PPR_TUNED','M5','M8','M9']:
        for metric in ['ndcg','recall']:
            r=boot.query("model=='FINAL_HYBRID' and k==10").loc[lambda d:(d.reference==ref)&(d.metric==metric)].iloc[0]
            comparisons.append({'Reference':labels[ref],'Metric':metric,'Difference':r.difference,'Relative gain (%)':100*r.relative_improvement,
               '95% lower':r.ci_low,'95% upper':r.ci_high,'Positive splits':int(r.positive_splits)})
    comparison=pd.DataFrame(comparisons)
    comparison.to_csv(reports/'final_hybrid_paired_comparisons.csv',index=False,float_format='%.17g')
    params=[];selected=[]
    for s in CONFIG['seeds']:
        record=json.loads((O/f'seed_{s}/selected_models.json').read_text());r=record['FINAL_HYBRID'];outer=r
        spectral=r.get('spectral');omega=r.get('omega',0)
        if r['type']=='late_spectral':r=r['hybrid']
        collab,social,sem=r['components']
        params.append({'seed':s,'collaborative':json.dumps(collab,sort_keys=True),'social':json.dumps(social,sort_keys=True),
            'semantic':json.dumps(sem,sort_keys=True),'fusion':r['fusion'],'power_or_offset':r.get('power',r.get('c')),
            'weights':str(r['weights']),'spectral_form':spectral.get('form') if spectral else None,
            'spectral_dimension':spectral.get('dimension') if spectral else None,'spectral_weight':omega})
        for name,recipe in record.items():
            if isinstance(recipe,dict):selected.append({'seed':s,'model':name,'recipe':json.dumps(recipe,sort_keys=True)})
    pd.DataFrame(params).to_csv(reports/'final_parameters_by_seed.csv',index=False)
    pd.DataFrame(selected).to_csv(reports/'all_selected_recipes.csv',index=False)
    val=cv.groupby(['seed','family']).apply(lambda g:g.sort_values(['validation_ndcg10','validation_recall10'],ascending=False).iloc[0],include_groups=False).reset_index()
    valtable=val.groupby('family').validation_ndcg10.agg(['mean','std']).reset_index()
    valtable.to_csv(reports/'validation_family_best_summary.csv',index=False,float_format='%.17g')
    fc=fail.query("catalog=='common' and k==10").groupby('model')[['candidate_failure','support_failure','ranking_failure','recovered']].mean()
    oc=ceil.query("catalog=='common' and k==10").groupby('model')[['candidate_recall_oracle','candidate_ndcg_oracle','support_recall_oracle','support_ndcg_oracle']].mean()
    user=pd.read_csv(O/'metrics/test_per_user_all.csv.gz',usecols=['seed','model','user_index','k','ndcg','recall'])
    p=user.query("k==10 and model in ['FINAL_HYBRID','M8']").pivot(index=['seed','user_index'],columns='model',values='ndcg')
    diff=(p.FINAL_HYBRID-p.M8).groupby('user_index').mean()
    wins=int((diff>1e-12).sum());loss=int((diff< -1e-12).sum());ties=len(diff)-wins-loss
    pd.DataFrame({'user_index':diff.index,'five_split_mean_ndcg_difference_final_minus_M8':diff.values}).to_csv(reports/'user_level_final_minus_M8.csv',index=False,float_format='%.17g')
    exposure=recovery.query("catalog=='common' and k==10 and popularity_group=='long_tail'").groupby('model').target_recovery.mean()
    variants=['H_COLLAB_ONLY','H_SEMANTIC_ONLY','H_SOCIAL_ONLY','H_CALIBRATED','H_RRF','H_NETWORK','H_NETWORK_SOCIAL','H_SPECTRAL_BLEND','FINAL_HYBRID']
    attribution=boot.query("reference=='M8' and k==10 and metric=='ndcg'").loc[lambda d:d.model.isin(variants),['model','difference','relative_improvement','ci_low','ci_high','positive_splits']]
    attribution.to_csv(reports/'conditional_modification_contrasts.csv',index=False,float_format='%.17g')
    # Compare cumulative stages with their actual validation-chosen precursors.
    stage_rows=[]
    for s in CONFIG['seeds']:
        selected_seed=json.loads((O/f'seed_{s}/selected_models.json').read_text())
        v=cv[cv.seed==s]
        original_forms=['H_CALIBRATED','H_RRF','H_RESELECTED_BASE'];form_rows=[]
        for name in original_forms:
            a=v[v.family==name];form_rows.append(a.iloc[choose(a.validation_ndcg10,a.validation_recall10)])
        chosen=choose([x.validation_ndcg10 for x in form_rows],[x.validation_recall10 for x in form_rows])
        fusion_predecessor=original_forms[chosen]
        target_recipe=selected_seed['H_SPECTRAL_BLEND']['hybrid']
        possible=['H_RESELECTED_BASE','H_CALIBRATED','H_RRF','H_COLLAB_ONLY','H_SEMANTIC_ONLY','H_SOCIAL_ONLY','H_NETWORK','H_NETWORK_SOCIAL']
        spectral_predecessor=next(name for name in possible if selected_seed[name]==target_recipe)
        for after,before in [('H_NETWORK',fusion_predecessor),('H_NETWORK_SOCIAL','H_NETWORK'),('H_SPECTRAL_BLEND',spectral_predecessor)]:
            for metric in ['ndcg','recall']:
                a=user[(user.seed==s)&(user.k==10)&user.model.isin([after,before])].pivot(index='user_index',columns='model',values=metric)
                stage_rows.append({'seed':s,'after':after,'validation_chosen_precursor':before,'metric':metric,
                    'paired_mean_difference':float((a[after]-a[before]).mean())})
    stage=pd.DataFrame(stage_rows)
    stage.to_csv(reports/'stagewise_incremental_effects_per_seed.csv',index=False,float_format='%.17g')
    stage_summary=stage.groupby(['after','metric']).paired_mean_difference.agg(['mean','std']).reset_index()
    stage_summary.to_csv(reports/'stagewise_incremental_effects_summary.csv',index=False,float_format='%.17g')
    f=main.loc['FINAL_HYBRID'];old=main.loc['M8'];ppr=main.loc['PPR_TUNED']
    g=boot.query("model=='FINAL_HYBRID' and reference=='M8' and metric=='ndcg' and k==10").iloc[0]
    lines=['# Exploratory optimization: scientific report','',
      '## Executive findings','',
      f'Uniform random expected NDCG@10 is **{rand.loc["ndcg","mean"]:.8f}** and Recall@10 **{rand.loc["recall","mean"]:.8f}** (means over the five saved splits; all original targets retained). One hundred reproducible repetitions per split verify these expectations.',
      f'The final validation-selected hybrid achieves test NDCG@10 **{f.ndcg_mean:.5f} ± {f.ndcg_std:.5f}** and Recall@10 **{f.recall_mean:.5f} ± {f.recall_std:.5f}**. Its paired NDCG difference from original M8 is **{g.difference:+.5f}** ({100*g.relative_improvement:+.2f}%; conditional exploratory 95% interval [{g.ci_low:.5f},{g.ci_high:.5f}]).',
      f'Catalog coverage is **{100*f.catalog_coverage_mean:.2f}%**, compared with M8 **{100*old.catalog_coverage_mean:.2f}%**; mean recommended listener degree is {f.avg_popularity_mean:.1f} versus {old.avg_popularity_mean:.1f}. These are observed results, not a guaranteed accuracy–diversity improvement.',
      '',
      '## Experimental integrity','',
      'All 12 existing restart candidates, 66-point simplexes, concentration/neighbor/social/spectral grids, staged selection rules and catalog-transfer rules were written before search. Every one of the five validation selections was committed and hashed before new test evaluation began. Primary selection is validation NDCG@10, secondary Recall@10; test scores never select a winner.',
      'Original experiments, raw files and prior handoff outputs are protected by a before/after hash snapshot. Original users, targets and common candidates are preserved. The entire new study is exploratory because earlier tests were already examined. Expanded catalogs are a separate, fixed-parameter transfer track.',
      '',
      '## Exact chance baseline','',
      rand.reset_index().rename(columns={'mean':'Exact expectation, mean across splits','std':'Split SD'}).to_markdown(index=False,floatfmt='.8f'),
      '',
      'The random draw is uniform without replacement from each user’s eligible unseen artists. One length-20 draw supplies all K prefixes. Hypergeometric expectations retain ineligible targets in recall and IDCG denominators. Monte Carlo standard errors and split SD are reported separately. See MATHEMATICS.md for full derivation and empty-set rules.',
      '',
      '## What limits the old models?','',
      'The next table partitions each user’s original test targets into four mutually exclusive outcomes at K=10, then averages users and splits. Thus recovered share equals macro Recall@10.',
      '',fc.reindex(['M3','M4','M5','M6','M7','M8','FINAL_HYBRID']).to_markdown(floatfmt='.5f'),'',
      'Candidate and positive-support ceilings are label-informed oracles, not deployable recommenders:',
      '',oc.reindex(['M3','M4','M5','M6','M7','M8','FINAL_HYBRID']).to_markdown(floatfmt='.5f'),'',
      f'For original M8, candidate exclusion contributes {100*fc.loc["M8","candidate_failure"]:.2f}% of the original targets per user on average, zero-score support failure {100*fc.loc["M8","support_failure"]:.2f}%, and ranking below 10 {100*fc.loc["M8","ranking_failure"]:.2f}%. This quantifies their relative importance rather than attributing all low accuracy to catalog size.',
      'Exact supported-target rank quantiles and 11–20/21–50/51–100/101+ bins are saved separately. Component-union Top-20/50/100 oracles retain the final recommendation budget K and are explicitly labeled as unattainable label-informed selectors.',
      '',
      '## Validation findings and selected formulations','',
      valtable.to_markdown(index=False,floatfmt='.6f'),'',
      'Family-best validation summaries optimize each family within each split. They are descriptive search results, not independent performance estimates. They do not replace the preregistered staged procedure with a post-test best-method choice.',
      '',
      pd.DataFrame(params).to_markdown(index=False),'',
      'The high-restart solver ranks exact rescaled unseen probabilities, avoiding subtraction of the direct seen-edge term. Its relation to three-step diffusion is algebraically and numerically checked. The finite-order mixture uses eligible-normalized path components; its pure-three-step boundary remains available.',
      'Degree-sensitive diffusion is a weighted adaptation of HeatS–ProbS, with row-vector orientation fixed by the identity at lambda=1. Shared power preserves source support and source ranking. Reciprocal-rank fusion uses positive-support ranks only. Semantic optimization retains frozen tag features. Social reliability uses training similarity and training artist counts only. Spectral scores use truncated normalized or raw-log SVD, clipping negative reconstructions.',
      'Strength-sensitive diffusion retains exactly the positive-score support of three-step diffusion: positive diagonal reweighting changes rankings, not path existence. Its gains therefore address the ranking bottleneck; broader Top-K catalog exposure does not mean broader positive-score support.',
      '',
      '## Preserved-protocol test results','',tab.to_markdown(index=False),'',
      'Mean ± sample SD refers to five saved splits. Average popularity is macro over nonempty returned lists. Full Precision/Recall/Hit Rate/NDCG at K=5,10,20, completion, diversity and runtime are in the numeric tables.',
      '',
      '## Paired uncertainty against all required references','',comparison.to_markdown(index=False,floatfmt='.6f'),'',
      'Intervals use 5,000 paired user-cluster resamples after averaging each user’s five differences. They are pointwise, conditional and exploratory, omit graph dependence between distinct users and refitting uncertainty, and are not multiplicity-adjusted.',
      '',
      '## Conditional contribution of modifications','',attribution.to_markdown(index=False,floatfmt='.6f'),'',
      'Individual collaborative, semantic and social replacements retain the other original sources and reselect global weights. Power and rank-fusion rows use original sources. Cumulative rows change upstream choices according to validation. These changes interact; differences cannot be summed or interpreted as causal source attribution.',
      'The spectral late blend is compared with its own validation-chosen precursor in the saved recipes, which can differ by split. A better social-only score does not imply improvement after collaboration and semantics are present; zero-weight boundaries and negative results are retained.',
      '',stage_summary.to_markdown(index=False,floatfmt='.6f'),'',
      'These cumulative differences use the actual validation-chosen precursor in each split, not M8 as a common substitute. Social reliability is compared directly with the preceding network hybrid; spectral blending is compared with the validation-selected pre-spectral hybrid. Means/SD are descriptive across splits.',
      '',
      '## Popularity, breadth and user-level variation','',
      f'Long-tail target recovery@10 is {100*exposure["FINAL_HYBRID"]:.3f}% for the final hybrid, {100*exposure["M8"]:.3f}% for original M8 and {100*exposure["M3"]:.3f}% for frozen PPR. Long-tail exposure and target recovery have different denominators.',
      f'After averaging five NDCG differences within each user, final versus M8 has {wins} positive users, {loss} negative users and {ties} ties (tolerance 1e-12), among 1,874 unique users. These are descriptive, outcome-based summaries, not training labels.',
      'Friendship-degree and training-preference-HHI tertile results are reported with group counts. They do not establish that friend count or taste concentration causes performance differences.',
      '',
      '## Expanded catalogs: separate supplementary track','',
      ms.query("k==10 and model in ['M3','M8','PPR_TUNED','FINAL_HYBRID']")[['catalog','model','ndcg_mean','recall_mean','catalog_coverage_mean']].to_markdown(index=False,floatfmt='.6f'),'',
      'Weights and parameters remain those selected on common validation. Only final eligibility, normalization and ranks change. The full-original catalog can make an oracle appear perfect even though training-cold artists still receive zero model score. Training-active and full-original rankings can therefore coincide while their coverage denominators differ.',
      '',
      '## Robustness, limitations and unexecuted options','',
      'The saved conditional validation user-fold check probes parameter-selection stability while holding upstream staged representations fixed. It is not fully nested pipeline refitting or independent external validation. Full nested refitting, component-specific exponent grids and optional implicit matrix factorization were deferred to bound computational scope; no required five-split primary comparison was dropped.',
      'The snapshot is censored and nonchronological, friendship timestamps are unavailable, conservative tag control limits eligibility, and no online preference benefit or causal social influence is identified. Staged optimization is not an exhaustive global optimum. No new test-selected parameter refinement is performed after these results.',
      '',
      '## Mathematical contribution for the course presentation','',
      'The strongest interpretable ideas are: exact hypergeometric chance expectations and oracle decomposition; exact user-space PPR with a high-restart path limit; and artist-strength-sensitive diffusion, whose operators are diagonal-similar to the normalized network Gram matrix. The final hybrid illustrates calibration and complementary relations. Spectral and auxiliary search details can remain supporting evidence rather than separate main methods.',
      '',
      '## Reproducibility and verification','',
      'Preregistered configuration, selection timestamps/hashes, complete validation landscapes, user metrics, test rankings, failure ranks, numerical tests, source-preservation hashes and plotting inputs/scripts are retained in this separate extension. Read verification/final_checks.json and verification/VERIFICATION_REPORT.md for the final audit.']
    (reports/'scientific_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    executive='\n'.join(lines[:8]).replace('# Exploratory optimization: scientific report','# Executive summary')+'\n\n'+tab.to_markdown(index=False)+'\n\n'+comparison.to_markdown(index=False,floatfmt='.6f')+'\n\nAll new comparisons are exploratory and conditional. See the scientific report for denominators, negative findings and limitations.\n'
    (reports/'EXECUTIVE_SUMMARY.md').write_text(executive,encoding='utf-8')
    # Plain numerical all-K tables for complete, readable handoff.
    lines=['# All completed optimization results','','Every selected configuration is evaluated at K=5,10,20; new tests are exploratory.']
    for (cat,k),part in ms.groupby(['catalog','k']):
        lines+=['','## '+cat+', K='+str(k),'']
        d=[]
        for r in part.itertuples():
            row={'Model':r.model}
            for metric in ['precision','recall','hit_rate','ndcg','catalog_coverage','avg_popularity','long_tail_proportion','inter_user_jaccard_distance','completion','runtime_seconds']:
                row[metric]=f'{getattr(r,metric+"_mean"):.5f} ± {getattr(r,metric+"_std"):.5f}'
            d.append(row)
        lines.append(pd.DataFrame(d).to_markdown(index=False))
    (reports/'all_k_comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    # Exact numeric plot inputs, preserving source precision.
    source=O/'figure_source_data';source.mkdir(exist_ok=True)
    import shutil
    for name in ['per_seed_all.csv','complete_validation_landscape.csv','random_analytical_and_monte_carlo.csv','failure_decomposition.csv','oracle_ceilings_per_seed.csv','target_popularity_recovery.csv','paired_user_cluster_bootstrap.csv','friend_group_performance.csv','preference_concentration_performance.csv']:
        shutil.copy2(O/'metrics'/name,source/name)
    hist=[]
    for s in CONFIG['seeds']:
        d=pd.read_csv(O/f'seed_{s}/test_target_ranks.csv.gz',usecols=['model','rank','artistID'])
        for model in ['M3','M8','FINAL_HYBRID']:
            z=d[d.model==model];h=z[z['rank'].notna()].groupby('rank').size().rename('targets').reset_index()
            h['seed']=s;h['model']=model;h['original_targets']=len(z);hist.append(h)
    pd.concat(hist,ignore_index=True).to_csv(source/'target_rank_histogram.csv',index=False,float_format='%.17g')
    popularity=[]
    for s in CONFIG['seeds']:
        z=np.load(O/f'seed_{s}/test_rankings.npz')
        degree=pd.read_csv(REC/f'outputs/run_v2/seed_{s}/audit/artist_training_statistics.csv').degree.to_numpy()[z['catalog_global_indices']]
        for model in ['M3','M8','DEGREE_TUNED','FINAL_HYBRID']:
            rec=z[model][:,:10];values=degree[rec[rec>=0]];dd,nn=np.unique(values,return_counts=True)
            popularity.extend({'seed':s,'model':model,'training_degree':int(d),'slots':int(n)} for d,n in zip(dd,nn))
    pd.DataFrame(popularity).to_csv(source/'recommended_degree_histogram.csv',index=False)
    print('Scientific reports and plot inputs created',flush=True)

if __name__=='__main__':build()
