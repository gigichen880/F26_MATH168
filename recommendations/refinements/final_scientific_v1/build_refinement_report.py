"""Summarize frozen results and the separately labeled validation extension."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze_existing import md_table

HERE=Path(__file__).resolve().parent


def run():
    path=HERE/'scientific_refinement_report.md'
    if path.exists():
        raise SystemExit('Refinement report exists; preserve and version subsequent work.')
    validation=HERE/'supplementary_validation'
    combined=pd.read_csv(validation/'combined_common_validation_ndcg10.csv')
    stats=combined.groupby('restart').ndcg.agg(['mean','std'])
    winners=pd.read_csv(validation/'validation_only_grid_winners.csv')
    facts=json.loads((HERE/'existing_result_analysis/analysis_summary.json').read_text())
    grid=[]
    for r,g in combined.groupby('restart'):
        grid.append([f'{r:.2f}','Frozen original validation' if r<=.3 else 'Additional validation only',
            f'{g.ndcg.mean():.5f} ± {g.ndcg.std():.5f}'])
    grid=pd.DataFrame(grid,columns=['Restart r','Source','Common-catalog validation NDCG@10'])
    (validation/'combined_grid_table.md').write_text(md_table(grid)+chr(10),encoding='utf-8')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained')
    ax.axvspan(.35,.92,color='#e7f0f9',label='Additional validation-only grid')
    for seed,g in combined.groupby('seed'):
        ax.plot(g.restart,g.ndcg,marker='o',markersize=3,alpha=.7,lw=1,label=f'Seed {seed}')
    ax.plot(stats.index,stats['mean'],color='black',lw=2.3,label='Five-split mean')
    ax.axvline(.3,color='#555555',linestyle='--',lw=1)
    ax.text(.295,ax.get_ylim()[0]+.002,'Frozen primary restart = 0.30',rotation=90,ha='right',va='bottom',fontsize=8)
    ax.set(xlabel='Restart probability r',ylabel='Validation NDCG@10 (all original validation targets)',
        title='Supplementary restart sensitivity · no additional test evaluation',xlim=(.075,.925),
        xticks=[.1,.2,.3,.4,.5,.6,.7,.8,.9])
    ax.grid(alpha=.2); ax.legend(ncol=2,fontsize=8,loc='lower right')
    fig.savefig(validation/'extended_restart_validation.png',dpi=300,bbox_inches='tight')
    fig.savefig(validation/'extended_restart_validation.pdf',bbox_inches='tight')
    plt.close(fig)
    side=(HERE/'existing_result_analysis/common_full_table.md').read_text(encoding='utf-8')
    user=facts['paired_user_summary']
    gain=float(stats.loc[.9,'mean']-stats.loc[.3,'mean'])
    report=f'''# Targeted scientific refinement of the frozen Last.fm result

## Status and evidence boundaries

**Primary result: `outputs/run_v2`, frozen.** All test numbers below are copied or aggregated from its saved results. The added experiment evaluates only symmetric log-weighted PPR at restart 0.40, 0.50, 0.60, 0.70, 0.80, and 0.90 on the existing validation partitions. It does not alter splits, tags, candidate catalogs, exclusion rules, primary hyperparameters, test metrics, or recommendation algorithms. The raw-weight and user-normalized PPR sensitivities are left unchanged. The frozen primary's original restart remains 0.30 in every split.

## 1. Additional restart values: validation only

Each of 30 added seed/restart combinations uses the saved full training graph, the same 1,874 validation users, and all original validation targets, including common-ineligible targets. Restart comparison uses common-catalog macro user NDCG@10. The same additional configurations also have separately labeled full-catalog validation metrics at K=5/10/20; none has test metrics. The original four grid points below are read from saved validation outputs rather than recomputed or relabeled as new results. Sample SD describes split variability.

{md_table(grid)}

The highest **observed validation** score is at 0.90 in all five splits. Mean validation NDCG@10 rises from {stats.loc[.3,'mean']:.5f} to {stats.loc[.9,'mean']:.5f}: an absolute difference of {gain:.5f}, or {100*gain/stats.loc[.3,'mean']:.2f}% relative. Within-split differences range {winners.validation_difference.min():.5f}–{winners.validation_difference.max():.5f}. Scores increase at every successive tested value within every split. This is a descriptive, post-primary validation sensitivity, not an independent new validation sample. No significance claim is made for the new sweep. Because 0.90 is the new upper boundary, the result identifies no interior or global optimum; setting restart exactly one would produce no artist probability mass. In particular, **0.15059 is a validation result and must never be substituted for the primary test NDCG of 0.13509**.

![Supplementary validation-only restart sweep](supplementary_validation/extended_restart_validation.png)

Supplementary figure caption: Log-weighted bipartite PPR validation NDCG@10 across restart probabilities, using the five frozen training/validation partitions and all 1,874 evaluation users per split. Thin curves show individual splits and the black curve their mean. Original grid values 0.10–0.30 are taken from frozen validation outputs; shaded values 0.40–0.90 are the added validation-only evaluations. All original validation targets remain in the ranking denominators. The dashed line marks the unchanged primary-test restart of 0.30. The maximum at the new boundary does not establish a global optimum, and no added restart was evaluated against test targets.

The exact derivation in [ppr_solver_derivation.md](ppr_solver_derivation.md) explains this trend: after filtering training artists, the shortest useful term is proportional to the three-step transition RCR, and each extra pair of steps is discounted by another factor (1−r)². Higher restart thus emphasizes local shared-listening structure. The trend is consistent with local structure being useful here; it does not experimentally isolate a causal mechanism.

## 2. Common versus full catalog: frozen test results side by side

All entries are mean ± sample SD across five splits at K=10. Accuracy uses the same original test targets and all 1,874 users in both catalogs. Unique-artist counts are mean within-split unions, not unions accumulated over the five seeds.

{side}

The **common candidate catalog** contains 5,864–5,946 artists (mean 5,901.8) with positive training degree and usable leakage-controlled tags. Formal common-catalog membership covers 75.95% of original test interactions; macro user eligibility is 75.88%. Between 30 and 42 users per split have no eligible test target and nevertheless remain in primary averages. The complete training graph is used for PPR, including artists outside this recommendation catalog.

The **full candidate catalog** contains all 17,632 original listening artists and therefore 100% of original targets by ID membership. Membership is not the same as positive-score support: only 87.57% of test interactions have an artist with a training listener, leaving 12.43% training-cold. These four formulations cannot recover those cold artists; PPR reachability and content-neighbor sparsity may further restrict support. Neither evaluation silently discards such targets.

The degree, strength, and content models have **identical top-ten lists** between the catalogs in every split. For content, moving from 29.14% to 9.75% coverage is entirely a denominator change; its mean within-split union stays at 1,720 artists. PPR's mean union instead rises from 466.8 to 509.0 artists while percentage coverage falls from 7.91% to 2.89% because the denominator grows more. PPR test NDCG changes from 0.13509 to 0.13530, an absolute increase of about 0.00021. Only 31–38 users per split have a changed PPR top-ten list; an average of 88.6 full-catalog top-ten slots lie outside the common catalog, among 18,740 returned slots per split. These small observed changes do not mean every out-of-common or cold target is recoverable. See `catalog_recommendation_overlap.csv` for the saved-list comparison.

## 3. Accuracy, popularity, and exposure breadth

There is no general law that more popular recommendations must be more accurate. In the primary common catalog, PPR improves on degree's NDCG@10 by 116.4% while lowering mean recommended degree from 353.1 to 266.4, a **24.5% reduction**. It also increases catalog coverage. Thus PPR descriptively improves accuracy and breadth simultaneously relative to this global baseline.

The relevant trade-off appears between PPR and content: NDCG@10 is 0.13509 versus 0.08352, but content covers **3.68 times** as much of the common catalog and lowers mean recommended degree from 266.4 to 71.9 (**73.0% lower**). Its long-tail slot share is 19.03%, compared with PPR's 0.28%. After averaging each user's five observations, PPR has higher NDCG for {user['ppr_higher_ndcg_users']}/{user['evaluated_users']} users (69.16%), content for {user['content_higher_ndcg_users']} (21.18%), and {user['equal_ndcg_users']} tie (9.66%). All 1,873 users with comparable nonempty popularity averages receive higher mean-degree recommendations from PPR; the remaining user has no returned content list across the splits. That user is retained in every primary accuracy average. These paired descriptions avoid counting repeated split observations as independent users.

PPR does not simply return global hubs: its three-step weights contain the source user's artist probabilities, the shared artist's weighted strength denominator, and neighboring listeners' transition probabilities. Popular candidates nevertheless collect many possible local paths, and longer diffusion terms can reflect weighted-degree concentration. Content instead scores normalized tag-vector overlap. An artist can be similar to several profile artists without having a large listener degree, and different profiles can activate disjoint regions of the sparse tag catalog. This explains broader exposure as a mechanism of the scoring rule, not proof that less-popular recommendations are preferred by users. User-generated tags can themselves contain social/popularity biases.

The popularity-group diagnostic sharpens this distinction. On the common catalog, PPR recovers **18.41% of head targets** and **0.249% of long-tail targets** at ten; content recovers **11.54% and 1.061%**, respectively. Head and tail targets are not equally eligible: common-catalog membership averages **93.85% for head targets but 28.41% for tail targets**, with zero for cold targets. The lower tail recovery therefore combines ranking difficulty and catalog restrictions; it cannot be attributed solely to the recommender's treatment of rare artists. Recovery here divides by target interactions within each group, whereas the main Recall@10 is macro-averaged over users.

Additional descriptive user-level Spearman correlations between NDCG and mean recommendation degree are −0.196 for PPR and +0.394 for content after averaging splits; no p-values or causal interpretation are attached. Taste differences, held-out target composition, and seen-item filtering confound these correlations. They reinforce that a cross-model four-point comparison is not a calibrated accuracy–popularity response curve. No model was tuned using these existing test descriptions.

## 4. Publication and presentation materials

- [Paper recommendation section](paper_recommendation_section.md): concise methods, formulations, frozen primary findings, catalog comparison, interpretation, and separately labeled supplementary validation result.
- [Exact PPR derivation](ppr_solver_derivation.md): block transitions, elimination, similarity, eigenvalue bounds, positive definiteness, Cholesky solution, mass checks, and odd-length paths.
- [Four existing figures and standalone captions](paper_figure_captions.md): accuracy comparison, coverage–accuracy, popularity exposure distribution, and target-popularity recovery. The copied PNG/PDF files are byte-identical to their frozen originals.
- [Presentation script](presentation_script.md): 626 spoken words, approximately 4:10–4:30 at 140–150 words/minute, allowing brief figure transitions within five minutes.

## Interpretation limits and provenance

All reported test findings are frozen observations, not new test experiments. Additional validation maxima are exploratory and reuse existing validation partitions; no new unbiased test estimate is claimed for a high-restart configuration. Random snapshot splits, top-50 censoring, tag availability restrictions, positive-only feedback, and conditional user-cluster uncertainty limit generalization. Content breadth does not establish novelty utility, and the PPR derivation establishes equivalence of probability equations rather than causal effects on listening.

`frozen_run_v2_before.json` records every original primary-result file hash; final verification compares both names and contents after all refinement work. `existing_sources_before.json` also protects raw data, original code, the notebook, README, and requirements. New metrics, recommendations, plots, and documents live only in this separate refinement directory. See `verification/final_checks.json` and `verification/execution_record.md` for actual checks and complete provenance.
'''
    path.write_text(report,encoding='utf-8')
    readme='''# Final scientific refinement — frozen run_v2

Start with [scientific_refinement_report.md](scientific_refinement_report.md). The primary experiment, original notebook, original sources, raw data, and all run_v2 outputs are preserved. No additional recommender or new test evaluation is introduced.

Requested deliverables:

1. Additional PPR grid: `supplementary_validation/combined_grid_table.md`, `validation_only_grid_winners.csv`, per-user/per-seed validation metrics, saved validation rankings, and the new validation-only PNG/PDF plot.
2. Exact solver: [ppr_solver_derivation.md](ppr_solver_derivation.md).
3. Side-by-side catalogs: `existing_result_analysis/common_full_table.md` and numeric CSVs, interpreted in the refinement report.
4. Accuracy/popularity: report section 3 and paired user/catalog-overlap tables under `existing_result_analysis/`.
5. Paper text: [paper_recommendation_section.md](paper_recommendation_section.md).
6. Four existing figures: `paper_figures/`, with [standalone captions](paper_figure_captions.md) and hash provenance.
7. Presentation: [presentation_script.md](presentation_script.md).

Execution scripts, run from `recommendation/` with bytecode writes disabled:

```bash
python -B refinements/final_scientific_v1/extend_validation.py
python -B refinements/final_scientific_v1/analyze_existing.py
python -B refinements/final_scientific_v1/build_refinement_report.py
python -B refinements/final_scientific_v1/verify_refinement.py
```

These scripts refuse to overwrite their completed result directories/documents. For an independent reproduction, create a new sibling refinement directory, copy the four scripts plus the three authored paper/caption/presentation Markdown documents and the solver derivation there, and run the commands with that new directory name. Their input remains the unchanged `outputs/run_v2`; directory-relative paths keep the reproduction portable. Do not rerun the primary experiment or original reporting command as part of this refinement.

The primary r=0.30 test NDCG@10 remains 0.13509. The extended r=0.90 **validation** NDCG@10 is 0.15059; these are different evaluation partitions and cannot be substituted for one another. All new selection summaries are exploratory validation summaries. The new boundary maximum is not evidence that the global optimum was found.
'''
    (HERE/'README.md').write_text(readme,encoding='utf-8')
    print('Refinement report, supplementary validation figure, and deliverable index generated.',flush=True)


if __name__=='__main__':
    run()
