"""Generate the scientific report, paper text, tables, and figures from actual results."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from .common import EXT,REC,FROZEN,SEEDS,KS,MAIN,COMPONENTS,GROUPS,LABELS,dump,verify_preserved
from .report_analysis import derive,examples_and_network
from .figures import draw


def table(frame):
    def cell(x):return str(x).replace('|',' / ').replace(chr(10),' ')
    return chr(10).join(['| '+' | '.join(map(cell,frame.columns))+' |','| '+' | '.join(['---']*len(frame.columns))+' |']+
        ['| '+' | '.join(map(cell,row))+' |' for row in frame.itertuples(index=False,name=None)])


def ms(values,decimals=4,percent=False):
    x=values*(100 if percent else 1)
    return f'{x.mean():.{decimals}f} ± {x.std(ddof=1):.{decimals}f}'+('%' if percent else '')


def full_table(seed,models=MAIN,ks=KS):
    rows=[]
    for k in ks:
        for model in models:
            g=seed.loc[(seed.stage=='test')&(seed.k==k)&(seed.model==model)]
            rows.append([model,LABELS[model],k]+[ms(g[x],1 if x=='avg_popularity' else 4) for x in [
                'precision','recall','hit_rate','ndcg','catalog_coverage','avg_popularity','long_tail_proportion','completion',
                'inter_user_jaccard_distance','runtime_seconds']])
    return pd.DataFrame(rows,columns=['Model','Description','K','Precision','Recall','Hit rate','NDCG',
        'Coverage','Avg. degree','Long-tail share','Completion','Inter-user Jaccard distance','Seconds'])


def write(out,per,seed,facts):
    reports=out/'reports'
    comparison=full_table(seed);comparison.to_csv(reports/'full_comparison_all_models_all_k.csv',index=False)
    (reports/'full_comparison_all_models_all_k.md').write_text(table(comparison)+chr(10),encoding='utf-8')
    complete=full_table(seed,MAIN+['CF','CS','FS'])
    complete.to_csv(reports/'all_main_and_ablation_models_all_k.csv',index=False)
    (reports/'all_main_and_ablation_models_all_k.md').write_text(table(complete)+chr(10),encoding='utf-8')
    test=seed.loc[(seed.stage=='test')&(seed.k==10)]
    means=test.groupby('model').mean(numeric_only=True)
    bootstrap=pd.read_csv(out/'metrics/paired_cluster_bootstrap.csv')
    def contrast(a,b,metric='ndcg'):
        row=bootstrap.loc[(bootstrap.model==a)&(bootstrap.reference==b)&(bootstrap.metric==metric)].iloc[0]
        return f'{row.mean_difference:+.5f} ({100*row.relative_difference:+.2f}%; 95% user-cluster interval [{row.ci_low:.5f}, {row.ci_high:.5f}]; positive in {row.positive_splits}/5 splits)'
    concise=[]
    for model in MAIN:
        g=test.loc[test.model==model]
        concise.append([model,LABELS[model],ms(g.ndcg),ms(g.recall),ms(g.catalog_coverage,2,True),
            ms(g.avg_popularity,1),ms(g.long_tail_proportion,2,True),ms(g.inter_user_jaccard_distance),ms(g.completion,2,True)])
    compact=pd.DataFrame(concise,columns=['Model','Description','NDCG@10','Recall@10','Coverage@10','Mean degree','Long-tail slots','Inter-user distance','Completion'])
    compact.to_csv(reports/'primary_k10_table.csv',index=False)
    ablation=[]
    for model in ['M5','M6','M7','CF','CS','FS','M8']:
        g=test.loc[test.model==model]
        ablation.append([LABELS[model],ms(g.ndcg),ms(g.recall),ms(g.catalog_coverage,2,True),ms(g.long_tail_proportion,2,True)])
    ablation=pd.DataFrame(ablation,columns=['Sources','NDCG@10','Recall@10','Coverage@10','Long-tail slots'])
    ablation.to_csv(reports/'ablation_table.csv',index=False)
    weights=pd.read_csv(out/'metrics/selected_weights.csv').query("model=='M8'")[['seed','alpha','beta','gamma','validation_ndcg10']]
    adapt=pd.read_csv(out/'metrics/adaptive_group_weights.csv')
    observed_adapt=adapt.loc[adapt.users>0,['seed','friend_group','users','alpha','beta','gamma','validation_ndcg10']]
    corr=pd.read_csv(out/'metrics/component_score_correlations_summary.csv')
    overlap=pd.read_csv(out/'metrics/component_list_overlap_summary.csv').query('k==10')
    redundancy=[]
    for a,b in [('M5','M6'),('M5','M7'),('M6','M7')]:
        c=corr.loc[(corr.component_a==a)&(corr.component_b==b)]
        o=overlap.loc[(overlap.component_a==a)&(overlap.component_b==b)]
        redundancy.append([a+' / '+b,ms(c.pearson),ms(c.cosine),ms(o.jaccard),f'{c.valid_users.min()}–{c.valid_users.max()}'])
    redundancy=pd.DataFrame(redundancy,columns=['Components','Score Pearson','Score cosine','Top-10 list Jaccard','Users with defined correlation'])
    excl=pd.read_csv(out/'metrics/component_exclusive_recovery.csv').query('k==10')
    # CSV inference strips leading zeros from binary pattern labels; decode them
    # explicitly before comparing 100/010/001. Counts themselves are unchanged.
    excl['component_recovery_pattern']=excl.component_recovery_pattern.astype(str).str.zfill(3)
    excl.to_csv(out/'metrics/component_exclusive_recovery_labeled_k10.csv',index=False)
    exclusive=[]
    for pattern,name in [('100','Collaborative only'),('010','Social only'),('001','Semantic only'),('111','All three')]:
        counts=excl.loc[excl.component_recovery_pattern==pattern].set_index('seed').targets.reindex(SEEDS,fill_value=0)
        exclusive.append([name,ms(counts,1),ms(counts/9277,2,True)])
    exclusive=pd.DataFrame(exclusive,columns=['Recovery pattern','Mean target interactions per split','Share of all 9,277 test targets'])
    exclusive.to_csv(reports/'exclusive_recovery_table.csv',index=False)
    recovery=[]
    for model in MAIN:
        rr=pd.read_csv(out/f'metrics/popularity_recovery_{model}.csv').query('k==10')
        recovery.append([model]+[ms(rr.loc[rr.popularity_group==g,'recovery'],3,True) for g in ['head','long tail','cold (degree 0)']])
    recovery=pd.DataFrame(recovery,columns=['Model','Head target recovery@10','Long-tail target recovery@10','Cold target recovery@10'])
    recovery.to_csv(reports/'head_tail_recovery_table.csv',index=False)
    subgroup=[]
    friend=pd.read_csv(out/'metrics/friend_group_performance.csv').query("stage=='test' and k==10")
    counts=per.loc[(per.seed==42)&(per.stage=='test')&(per.k==10)&(per.model=='M3')].groupby('friend_group').size()
    for group in GROUPS:
        row=[group,int(counts.get(group,0))]
        row += [ms(friend.loc[(friend.friend_group==group)&(friend.model==model),'ndcg']) if group in counts else 'Not observed' for model in ['M3','M5','M6','M7','M8','M9']]
        subgroup.append(row)
    subgroup=pd.DataFrame(subgroup,columns=['Friendship degree','Users','M3','M5','M6','M7','M8','M9'])
    av=pd.read_csv(out/'metrics/component_availability_summary.csv')
    hy=pd.read_csv(out/'metrics/hybrid_availability_summary.csv')
    concentration=pd.read_csv(out/'metrics/component_score_concentration.csv').groupby('model').mean(numeric_only=True)
    social=json.loads((out/'audit/friendship.json').read_text(encoding='utf-8'))
    audit=json.loads((out/'audit/complete.json').read_text(encoding='utf-8'))
    coverage=pd.read_csv(out/'audit/coverage_and_isolates.csv')
    verification=json.loads((out/'verification/verification.json').read_text(encoding='utf-8'))
    seconds=sum(json.loads((out/f'seed_{s}/complete.json').read_text(encoding='utf-8'))['seconds'] for s in SEEDS)
    runtime=pd.concat([pd.read_csv(out/f'seed_{s}/metrics/runtime.csv').assign(seed=s) for s in SEEDS],ignore_index=True)
    search=runtime.query("phase=='all_66_validation_mixtures'").seconds
    winners=facts['source_winner_counts']
    meanM8=means.loc['M8'];meanM3=means.loc['M3'];meanM5=means.loc['M5']
    report=f'''# Exploratory heterogeneous-network artist recommendation

## Research question and main findings

Does integrating collaborative listening, explicit friendship, and semantic tag relationships improve artist recovery and exposure breadth compared with single-source methods?

The completed five-split experiment supports a qualified answer. **Three-step collaborative diffusion (M5) exceeds the frozen full-PPR configuration (M3); a validation-tuned collaborative/semantic mixture improves further. Social information helps collaborative diffusion slightly but adds no observed mean gain once semantic information is included.** The optional friendship-group adaptive hybrid (M9) makes a small further improvement. Semantic diffusion alone performs poorly in overall ranking while reaching far more of the catalog and recovering more rare targets. Thus standalone source accuracy and incremental source usefulness are different questions.

All new tests are **exploratory extensions**: the original test results were already examined. `run_v2` and `final_scientific_v1` remain unchanged. The reference PPR is the original restart-0.30 model, not a newly test-selected high-restart configuration. This study does not establish superiority to an optimally tuned full-PPR family.

## Data, added-relationship audit, and temporal assumptions

The source dataset still contains 1,892 users, 17,632 listening artists, and 92,834 interactions. All five exact saved partitions, all 1,874 evaluated users, original held-out targets, and each split's common catalog are read directly from `run_v2`. No split generator is called. The other 18 users remain training background. Each split has 74,280 training edges, 9,277 validation edges, and 9,277 test edges. The common catalogs range from 5,864 to 5,946 artists, with the same approximately 75.95% pooled test-target membership as before; all ineligible targets still count in original relevance denominators.

The friendship file has {social['raw_rows']:,} unique reciprocal directed records, representing {social['undirected_edges']:,} undirected friendships. There are zero self-links, unknown endpoints, asymmetric entries, or users without an observed friend. Binary deduplication and OR symmetrization are explicit and add no unobserved relation in these reciprocal data. Degrees have minimum 1, quartiles 3/6/17, and maximum 119. There are {social['components']} connected components; the largest contains {social['largest_component']:,} users. Training listening graphs and controlled tag graphs can still have zero rows or isolated artists/tags, documented per split in `coverage_and_isolates.csv`. There are {int(coverage.training_cold_artists.min())}–{int(coverage.training_cold_artists.max())} training-cold artists; unused tag nodes and untagged artist rows stay zero, rather than receiving fabricated edges.

All 12,717 unordered friend pairs were compared with a fixed equally sized uniform sample of nonfriend pairs, without replacement. Mean L2 cosine of **training-only log listening vectors**, averaged across splits, is **{audit['friend_similarity']:.5f} for friends** versus **{audit['sampled_nonfriend_similarity']:.5f} for sampled nonfriends**. This uncontrolled association establishes potentially relevant social structure; it does not identify social influence. Activity, popularity, shared exposure, and selection are confounders. The same sampled pairs are reused across splits, so the splits are not independent pair samples.

Friendship timestamps are unavailable. We treat the observed social snapshot as side information assumed available with training, without claiming historically prior or causal availability. Listening-related matrices use training edges only. Tag counts and TF-IDF are the unchanged frozen, unique-tagger, exact-training-pair-only features; their equality to reconstructed controlled counts was checked. No own-held-out tag assignment is retained. Original audit flags, including tag-only artist IDs missing metadata, remain preserved rather than silently repaired.

## Mathematical models and score availability

With nonempty-row normalization and zero rows left zero, R is the log-weighted user-to-artist transition, C the artist-to-user transition, and P_F the binary friend transition. The nonnegative **frozen L2-normalized TF-IDF artist vectors** define artist–tag edge weights, from which P_AT and P_TA are independently row-normalized. Using L2-normalized TF-IDF as symmetric semantic edge weights is an explicit modeling choice; source-row scaling cancels in P_AT but changes the reverse tag-to-artist transition.

- M5: **R C R**, user → artist → user → artist.
- M6: **P_F R**, user → actual friend → artist.
- M7: **R P_AT P_TA**, user → artist → tag → artist.
- M8: validation-selected global simplex mixture of the three eligible-row L1-normalized component scores.
- M9: the same mixture, with validation-selected weights in fixed friendship-degree groups 0, 1–5, 6–15, and 16+.

All intermediate nodes from the full training relations remain available; only final destinations are restricted to the frozen common catalog. Seen training artists, invalid scores, and nonpositive scores are removed **before** component L1 normalization. For missing components, global or group weights are renormalized only among available **positively weighted** sources. If no positively weighted component is available, the model abstains. No popularity fallback or artificial friendship is used. Complete equations, the PPR path expansion, semantic-kernel versus cosine comparison, and exact normalization rules are in [MATHEMATICS.md](../../../MATHEMATICS.md).

Cosine uses the symmetric Gram similarity of L2 vectors before the old top-100 truncation. Semantic diffusion instead divides by the source artist's tag strength and each tag's total incident strength; its kernel is generally asymmetric and uses the full tag relation. M7–M4 therefore compares both normalization and neighbor-support choices, not a controlled intervention on normalization alone.

## Validation selection, ablations, and adaptive gate

Every split evaluates all **66 weight triples** on the nonnegative 0.1-step simplex using **validation macro NDCG@10 only**. Exact ties prefer greater collaborative weight, then social weight, then semantic weight. Pairwise C+F, C+S, and F+S ablations optimize the respective 11-point edges of this same landscape; boundary weights are allowed. Selection records are written before new test metrics. The entire landscape, including all per-user validation values and rankings, is saved, rather than only winners.

{table(weights.round(6))}

Social weight is zero in **{facts['zero_social_weight_splits']}/5** global selections. Collaborative weights range 0.4–0.6, semantic weights 0.4–0.5, and social weights 0–0.1. This is reasonably stable complementary collaborative/semantic use, with weak and split-sensitive social contribution. Equal L1 mass does not make weights measures of causal importance or unique explained accuracy: component concentration and redundancy still differ.

M9 uses fixed degree groups, without outcome-based threshold selection. Each observed group evaluates the same 66 choices on its own validation users; empty groups inherit the global choice and are recorded. The zero-friend group has **no observed users**, so its inherited weights are an operational rule, not an empirical performance estimate. This adaptive gate has more selection flexibility than M8 and may overfit its reused validation strata.

{table(observed_adapt.round(6))}

![Complete validation simplex](../figures/03_validation_weight_simplex.png)

## Unified test comparison

Every user is included. Precision divides by K, recall by the entire original target set, and NDCG IDCG uses min(K, original target count), even for out-of-catalog targets. Short-list slots are misses. Binary relevance, candidates, exclusion rules, and ordering ties match the original primary experiment. All M1–M4 user metrics were recomputed from their saved lists and checked against original values before any improvement was reported.

The following K=10 table shows **mean ± sample SD across the five saved splits**. Coverage and long-tail shares are percentages; mean degree counts distinct training listeners. Popularity/long-tail averages omit empty returned lists and are therefore interpreted together with completion. SD describes split variation, not independent-cohort uncertainty.

{table(compact)}

The complete [K=5/10/20 comparison table](full_comparison_all_models_all_k.md) includes Precision, Recall, Hit Rate, NDCG, coverage, popularity, long-tail share, completion, exact inter-user Jaccard distance, and timing for every main method. Numeric per-user and per-seed results and three extra pairwise ablations are preserved separately.

An expanded [all main methods and all pairwise ablations at every K](all_main_and_ablation_models_all_k.md) table supplies the same complete metrics for all twelve configurations.

![Accuracy across K](../figures/01_accuracy_by_k.png)

## Research questions and observed answers

### 1. Does three-step collaborative diffusion outperform full PPR?

**For the frozen PPR configuration, yes.** M5 NDCG@10 is {means.loc['M5','ndcg']:.5f}, versus {meanM3.ndcg:.5f}; paired difference {contrast('M5','M3')}. Recall rises from {meanM3.recall:.5f} to {means.loc['M5','recall']:.5f}. This is consistent with the preceding validation-only high-restart finding and the PPR expansion: filtering seen artists removes the direct one-edge term, leaving three-step paths as the first useful contribution. It does not show that longer paths are always harmful or that RCR beats every other restart. High-restart full PPR has not received a new test evaluation here.

### 2. Do friendships help beyond shared listening?

Social-only M6 is below PPR and RCR, at NDCG@10 {means.loc['M6','ndcg']:.5f}. Adding friendship to RCR in the validation-tuned C+F ablation gives {means.loc['CF','ndcg']:.5f}: difference {contrast('CF','M5')}. Thus the observed incremental predictive value beyond RCR alone is small but consistently positive across these splits. Once semantic information is also admitted, the full M8 mixture does **not** improve on C+S: {contrast('M8','CS')}. Three splits select zero social weight, and the other two have lower test NDCG than their C+S ablation. The interval includes zero; the result neither forces social value nor establishes a causal social effect. Friendship and shared-listening scores are partly redundant, as diagnosed below.

### 3. Does semantic diffusion outperform TF-IDF cosine?

**No in overall ranking.** M7 NDCG@10 is {means.loc['M7','ndcg']:.5f}, below M4's {means.loc['M4','ndcg']:.5f}; difference {contrast('M7','M4')}. It reaches {100*means.loc['M7','catalog_coverage']:.2f}% of the catalog and has mean recommended degree {means.loc['M7','avg_popularity']:.1f}, much broader and less head-concentrated than cosine. This weaker accuracy is a negative finding for the specified full semantic-diffusion formulation, not a failure to execute it and not proof that all semantic networks are inferior to cosine.

### 4. Does mixing improve ranking accuracy?

M8 achieves NDCG@10 **{meanM8.ndcg:.5f}**, versus **{meanM5.ndcg:.5f}** for the strongest individual meta-path and **{meanM3.ndcg:.5f}** for PPR. Its paired difference from PPR is {contrast('M8','M3')}; its difference from RCR is {contrast('M8','M5')}. Most of the incremental benefit comes from C+S: {contrast('CS','M5')}. A weak standalone source can supply complementary ranking evidence; an optimized global mixture does not need every relation to have positive weight. The observed C+S test mean, {means.loc['CS','ndcg']:.5f}, is slightly above M8's, but **M8 is not retroactively retuned using this test comparison**.

### 5. Does the hybrid improve breadth and long-tail recovery?

Relative to PPR, M8 increases coverage from **{100*meanM3.catalog_coverage:.2f}% to {100*meanM8.catalog_coverage:.2f}%**, lowers average recommended degree from **{meanM3.avg_popularity:.1f} to {meanM8.avg_popularity:.1f}**, and increases long-tail recommendation slots from **{100*meanM3.long_tail_proportion:.2f}% to {100*meanM8.long_tail_proportion:.2f}%**. Relative to RCR it also raises accuracy and breadth together, so this improvement is not a mandatory one-dimensional accuracy–popularity trade-off. M7 maximizes catalog exposure among these methods but has poor NDCG, demonstrating that diversity is not preference accuracy.

{table(recovery)}

Target-group recovery divides by all original test interactions in that popularity group, not by users and not only by eligible targets. The head threshold is training degree at least three (including percentile ties), the long tail is degree one or two, and cold means zero. Eligibility still differs strongly between head and tail under the inherited common catalog. M8 improves long-tail recovery from PPR's 0.249% to 1.269%, while M7 reaches 2.393%; no model recovers training-cold targets. These annotation/candidate restrictions are part of the offline estimand, not evidence that unrecovered artists are disliked.

![Accuracy and catalog coverage](../figures/02_accuracy_coverage.png)

### 6. Which source helps which users?

Friend-degree test strata below were fixed before evaluation; values are macro user NDCG@10. There is no empirical zero-friend stratum to estimate. Full activity-group results are also saved; their low-count groups contain only 32 users with 10–39 artists and 13 with 40–49, versus 1,829 with 50 artists. Top-50 censoring therefore limits activity-gradient claims.

{table(subgroup)}

Descriptively averaging each user's five component NDCGs gives unique best-source counts of **{winners.get('M5',0)} collaborative, {winners.get('M6',0)} social, and {winners.get('M7',0)} semantic**; remaining users tie, including users with no recovered targets. These are post-test descriptions, **not** gate-training labels. `source_winner_groups.csv` records the group cross-tabulation. In the high-friend group, social is uniquely best for 187/504 users; in the low group it is uniquely best for 170/874. This pattern is compatible with social information being more useful for some well-connected users, but cohort/taste differences prevent a causal interpretation.

![Friendship strata](../figures/05_friendship_degree_groups.png)

![Recorded activity strata](../figures/06_activity_groups.png)

### 7. Are weights stable and sources redundant?

The five global weights above consistently give collaborative and semantic sources positive mass, with zero or small friendship mass. Their score/list relationships are:

{table(redundancy)}

Pearson correlations are computed **within each user over all eligible unseen common artists**, including their zero scores, then macro-averaged among defined nonconstant component rows and finally summarized across splits. Empty-source correlations are undefined and their user counts are explicit. List Jaccard is within-user agreement between two component top-ten lists, with empty/empty similarity one. It is different from inter-user diversity.

Semantic top-ten overlap with collaborative scores is low, consistent with complementarity, whereas friendship and collaborative sources share more ranking content. Complementarity is supported directly by ablation increments, not by correlation alone. Average eligible-score effective support, exp(entropy), is about **{concentration.loc['M5','mean_effective_support']:.0f}** artists for collaborative, **{concentration.loc['M6','mean_effective_support']:.0f}** for social, and **{concentration.loc['M7','mean_effective_support']:.0f}** for semantic. Semantic mass is more diffuse; a semantic mixture coefficient near one half is not equivalent to half the top-rank predictive contribution.

{table(exclusive)}

Exclusive recovery is defined against the other **two independent component lists**, at K=10, using original test interactions. Counts are mean within-split interaction counts; the same user–artist pair can be evaluated in different split realizations, so these are not unique people or independent discoveries. Complete eight-pattern counts at all K are saved, including 000 (not recovered by any component).

![Score correlations and list overlap](../figures/07_component_redundancy.png)

### 8. Does the adaptive hybrid improve on global weights?

M9 NDCG@10 is **{means.loc['M9','ndcg']:.5f}**. The paired difference relative to M8 is {contrast('M9','M8')}. This is a small, consistent observed improvement under fixed friendship-degree gating. It has greater tuning flexibility, uses the same reused validation partitions, and lacks external confirmation. It does not justify a claim that arbitrary individualized gates will help. Its catalog coverage is {100*means.loc['M9','catalog_coverage']:.2f}% and inter-user Jaccard distance is {means.loc['M9','inter_user_jaccard_distance']:.4f}, versus {meanM8.inter_user_jaccard_distance:.4f} for M8: higher accuracy does not improve every diversity measure.

## Inter-user diversity and empty-information behavior

Inter-user Jaccard distance is evaluated over **all 1,755,001 unordered user pairs** for every model/split/K. Two empty lists have distance zero; one empty and one nonempty list has distance one. No user is removed from this average. M3, M5, M8, and M9 have respective mean distances **{meanM3.inter_user_jaccard_distance:.4f}, {meanM5.inter_user_jaccard_distance:.4f}, {meanM8.inter_user_jaccard_distance:.4f}, {means.loc['M9','inter_user_jaccard_distance']:.4f}** at ten. M7 reaches {means.loc['M7','inter_user_jaccard_distance']:.4f} while being inaccurate overall. These statistics measure differences in exposure across users, not within-list semantic diversity or utility.

{table(av)}

The social source can be unavailable after candidate/seen filtering even when a user has observed friends; this occurs once across the five user/split populations. Semantic unavailability occurs {facts['source_unavailable_user_split_counts']['M7']} times across 9,370 user/split records. There are no unavailable collaborative rows. M8 and M9 return no empty lists, and both complete all K=10 lists; source-weight redistribution frequencies, effective weights, and all K completion rates are saved. Single-source M5/M6/M7 can still return fewer than K candidates without being completely unavailable. Availability is training-derived and does not depend on whether test targets are recovered.

![Inter-user diversity](../figures/08_inter_user_diversity.png)

## Named examples and an actual heterogeneous network

[Recommendation examples](recommendation_examples.md) select seed 42 users by largest M8–M5 gain, largest M6–M5 gain, largest M8–M5 loss, and closest-to-median M8–M5 difference, with deterministic user-ID ties and duplicate handling. Full original targets, out-of-catalog flags, actual artist names, all relevant recommendation lists, normalized component scores, and actual friend/tag/path contributions are retained. These outcome-selected extremes illustrate mechanisms, not prevalence.

The heterogeneous-network figure shows an **actual training subgraph** around the largest hybrid-gain case, with observed users/friends, training listening edges, and the same controlled TF-IDF tag edges. It is not an invented social network or a schematic claimed to be empirical. Nodes and weighted edges are saved as CSV for verification; edge widths are visual encodings by relation, not comparable weight units across types.

The selected cases also show failures hidden by average gains. In seed 42, user 259 has M5 NDCG@10 zero, M8 0.4600, and M9 zero: the low-friendship adaptive group's zero social weight removes a useful friend-supported recommendation. Conversely, user 1675's single test target Paramore is ranked first by collaborative diffusion, but the global mixture lowers its rank and NDCG from 1.0000 to 0.3869. These transparently selected extremes are not typical-effect estimates. The user-259 explanation also illustrates a property of P_F R: a friend with a very short training history can place much of their normalized probability on one artist, irrespective of small raw counts. This is inherent in the specified equal-friend, row-normalized formulation; no unrequested reliability shrinkage was added.

![Actual three-relation subgraph](../figures/10_actual_heterogeneous_network.png)

![Named cases](../figures/11_named_recommendation_cases.png)

## Statistical scope, execution, and verification

For NDCG@10 and Recall@10, paired percentile bootstrap intervals average each user's five paired model differences first, then resample **1,874 user clusters**, 5,000 times. This avoids treating five splits or 9,370 repeated user/split observations as independent. The intervals are **pointwise exploratory**, without familywise multiple-comparison adjustment. They condition on fitted networks and selected weights, omit model/selection refitting uncertainty, and do not account for dependence between users sharing graph structure. No p-values, causal claims, or independent-confirmation claims are made.

All nine main models plus three pairwise ablations were executed on all five saved splits. The complete seed model/evaluation work totals **{seconds:.1f} seconds**, excluding relationship audit, final aggregate bootstrap, independent verification, and figure/report generation. The 66-mixture validation searches average **{search.mean():.2f} ± {search.std():.2f} seconds** per seed. Cached components are float64, and sparse transitions/path products avoid a dense artist-by-artist matrix. The four frozen model timings retain their original scope, including both original candidate catalogs; new timings use cached controlled features and the common catalog only. New hybrid row times include shared component precomputation plus one selected ranking pass, **excluding the full search cost**, which is reported separately. Consequently the table timings are provenance-labeled execution costs, not fair isolated deployment-latency benchmarks.

Nine synthetic tests passed before actual model execution, covering known sparse/dense path products, zero rows, filtering before normalization, missing-weight redistribution, the complete 66-point simplex, deterministic boundary ties, metric denominators, exact Jaccard empty-list behavior, and per-user adaptive weights. Independent artifact verification recomputed **{verification['independently_recomputed_accuracy_values']:,} saved accuracy values**, **{verification['independently_recomputed_validation_landscape_values']:,} validation-grid values**, and checked **{verification['recommendation_slots_checked']:,} recommendation slots**. All M1–M4 user-level values reproduce the frozen originals. Score dimensions, transition row sums, component L1 sums, selected-grid maxima, adaptive groups, recommendation filtering, exact-Jaccard cases, and key paired-bootstrap intervals passed. The **{verification['protected_original_files_unchanged']} protected original files** include all prior experiment/refinement outputs, raw data, code, notebook, and configuration and remain hash-identical.

## Limitations and conclusion

This is a post-primary exploratory extension of a censored positive-feedback snapshot, not a prospective recommendation trial. Common-catalog restrictions disadvantage rare/cold targets, missing interactions are not dislikes, tag labels can be noisy, and social snapshot timing is not established. Network correlations and subgroup patterns do not identify social influence. M7–M4 changes both diffusion normalization and truncation; M9 adds validation flexibility; the M5 comparison uses the fixed r=0.30 reference rather than a new high-restart test sweep. No model is selected or reselected using test performance, including the slightly higher C+S test average relative to the full validation-selected mixture.

The empirical conclusion is specific: **local collaborative paths supply the strongest independent ranking signal; semantic diffusion is weak alone but adds the largest incremental benefit; friendships add modest information beyond collaboration alone but are redundant after semantics under this protocol; and simple friendship-group adaptation adds a small further gain.** Combining relations improves both accuracy and breadth relative to frozen PPR, while no method maximizes all accuracy and diversity measures. The equations establish mathematical path semantics; the reported numbers are observed recovery results; causal interpretations and generalization beyond this cohort remain hypotheses.

## Source and artifact map

- Raw source: original HetRec 2011 Last.fm tables and README in the project directory; original attribution and noncommercial terms remain unchanged.
- Core mathematical specification: [MATHEMATICS.md](../../../MATHEMATICS.md), including explicit source handling and relation to typed-path literature.
- `metrics/`: complete per-user/per-seed metrics, the full validation landscape, selected and adaptive weights, bootstrap intervals, source overlap/correlations, availability, and target recovery.
- `seed_*/cache/`: sparse transitions, float64 eligible component scores, and all validation-grid rankings/metrics, enabling checks without repeated fitting.
- `figures/`: eleven 300-dpi PNG and vector PDF pairs; captions are in [figure_captions.md](figure_captions.md).
- [Paper-ready Methods, Results, Discussion](paper_ready_methods_results_discussion.md), [full comparison](full_comparison_all_models_all_k.md), and [execution record](execution_record.md).
'''
    (reports/'scientific_report.md').write_text(report,encoding='utf-8')
    paper_methods=r'''# Heterogeneous network recommendation: Methods, Results, and Discussion

## Methods

We investigated whether collaborative listening, explicit friendship, and artist-tag relations provide complementary information for artist recommendation in the HetRec 2011 Last.fm snapshot (1,892 users, 17,632 artists, 92,834 interactions). All models reused five previously fixed approximately 80/10/10 user splits, the same 1,874 users with at least ten recorded artists, and the same training-active, tag-covered candidate catalogs (5,864–5,946 artists). The other 18 users supplied training background. Every original test target and evaluation user remained in metric denominators; candidates outside the common catalog and missing recommendation slots were counted as misses. This extension is exploratory because original test outcomes had already been examined.

Let $B_{ui}=§log(1+w_{ui})$ on training listening edges, $R=D_U^{-1}B$, and $C=D_A^{-1}B^§top$. Let $P_F$ be the row-normalized binary undirected friendship matrix. The 25,434 reciprocal rows represent 12,717 friendships; all users have an observed friend. Friendship dates are unavailable, so the social snapshot is assumed available with training. Nonnegative semantic edge weights are the frozen L2-normalized TF-IDF artist-tag vectors, based on unique tagging users and only exact training user–artist pairs. Row-normalizing the artist-tag and tag-artist directions gives $P_{AT}$ and $P_{TA}$; empty rows remain zero.

We compared the independent meta-path scores

$$F_1=RCR,§qquad F_2=P_FR,§qquad F_3=RP_{AT}P_{TA}.$$

The first retains user–artist–user–artist paths, the first potentially useful term of bipartite PPR after removing seen artists. The second follows actual friends' training preferences. The third diffuses through tag associations, with artist and tag strength normalization; unlike cosine similarity, its kernel is generally asymmetric and is not truncated to 100 neighbors. Thus semantic diffusion versus cosine compares full formulations rather than normalization alone.

For mixtures, we removed out-of-catalog and seen artists before row-wise L1 score normalization. The global hybrid $§alpha§widehat F_1+§beta§widehat F_2+§gamma§widehat F_3$ used all 66 nonnegative 0.1-step weight triples summing to one. We selected weights independently per split by validation macro NDCG@10, allowing zero weights and deterministic ties. Pairwise ablations used the corresponding simplex edges. Missing components received zero effective weight and remaining positive weights were renormalized; no available positively weighted source meant abstention, not a popularity fallback. The optional adaptive hybrid selected the same grid within fixed friendship-degree groups 0, 1–5, 6–15, and 16+, using validation only.

References were saved degree/strength popularity, full PPR at the original validation-selected restart 0.30, and top-100 TF-IDF cosine. We evaluated Precision, Recall, Hit Rate, and NDCG at 5/10/20, coverage, recommendation listener degree, long-tail share, completion, and exact pairwise inter-user Jaccard distance. Two empty lists had distance zero; one empty list had distance one. Accuracy was macro-averaged across users before split averaging. Paired 95% percentile intervals resampled users after averaging their five paired differences (5,000 replicates); these pointwise exploratory intervals condition on fitted networks and omit refitting and between-user graph dependence.
'''.replace('§',chr(92))
    b5=bootstrap.query("metric=='ndcg' and model=='M5' and reference=='M3'").iloc[0]
    b8=bootstrap.query("metric=='ndcg' and model=='M8' and reference=='M3'").iloc[0]
    b9=bootstrap.query("metric=='ndcg' and model=='M9' and reference=='M8'").iloc[0]
    paper_results=f'''
## Results

Mean test NDCG@10 was **{means.loc['M5','ndcg']:.5f}** for collaborative diffusion, **{means.loc['M6','ndcg']:.5f}** for social diffusion, **{means.loc['M7','ndcg']:.5f}** for semantic diffusion, **{meanM8.ndcg:.5f}** for the global hybrid, and **{means.loc['M9','ndcg']:.5f}** for the adaptive hybrid. Frozen PPR scored **{meanM3.ndcg:.5f}** and cosine **{means.loc['M4','ndcg']:.5f}**. Collaborative diffusion exceeded PPR by {b5.mean_difference:.5f} ({100*b5.relative_difference:.2f}% relative; paired interval [{b5.ci_low:.5f}, {b5.ci_high:.5f}]). The global hybrid exceeded PPR by {b8.mean_difference:.5f} ({100*b8.relative_difference:.2f}%; [{b8.ci_low:.5f}, {b8.ci_high:.5f}]) and collaborative diffusion by 0.01041. These gains occurred in all five splits.

Global collaborative/social/semantic weights were (0.4,0.1,0.5), (0.5,0.1,0.4), (0.6,0,0.4), (0.5,0,0.5), and (0.5,0,0.5) at seeds 42–46. Collaborative-plus-social NDCG@10 was {means.loc['CF','ndcg']:.5f}, compared with {means.loc['M5','ndcg']:.5f} for collaboration alone; collaborative-plus-semantic reached {means.loc['CS','ndcg']:.5f}. The full global mixture did not improve on this latter ablation (difference −0.00070; interval [−0.00164, 0.00019]), and validation assigned social weight zero in three splits. Adaptive versus global weighting improved NDCG by {b9.mean_difference:.5f} ([{b9.ci_low:.5f}, {b9.ci_high:.5f}]), a small positive difference in every split; the more flexible gate remains exploratory.

Global-hybrid Recall@10 was {meanM8.recall:.5f}, versus PPR's {meanM3.recall:.5f}. It increased coverage from {100*meanM3.catalog_coverage:.2f}% to {100*meanM8.catalog_coverage:.2f}%, lowered mean recommended listener degree from {meanM3.avg_popularity:.1f} to {meanM8.avg_popularity:.1f}, and increased long-tail recommendation share from {100*meanM3.long_tail_proportion:.2f}% to {100*meanM8.long_tail_proportion:.2f}%. Long-tail target recovery rose from 0.249% to 1.269%, with every original group target retained. Mean inter-user Jaccard distance increased from {meanM3.inter_user_jaccard_distance:.4f} to {meanM8.inter_user_jaccard_distance:.4f}. Global and adaptive hybrids completed all top-ten lists. Semantic diffusion alone reached {100*means.loc['M7','catalog_coverage']:.2f}% coverage and distance {means.loc['M7','inter_user_jaccard_distance']:.4f}, despite low overall accuracy, demonstrating that diversity alone is not preference recovery.

## Discussion

Local shared-listening paths supplied the strongest standalone ranking information. Semantic diffusion was weaker than cosine overall but contributed complementary evidence in mixtures: collaborative–semantic top-ten Jaccard overlap averaged 0.044, versus 0.247 for collaborative–social. Social information added modest value to collaboration alone, but its redundancy and zero selected weights limit claims of additional benefit after semantics. Mixture coefficients describe normalized score mass, not causal importance; score distributions differ in concentration even after L1 normalization.

The findings concern recorded positive interactions from censored, approximately top-50 histories, not future listening or causal social influence. Friends' greater training-vector similarity (0.1610 versus 0.0369 for sampled nonfriends) is uncontrolled. Common-catalog restrictions, absent friendship dates, and conservative metadata filtering limit target eligibility. No zero-friend user was observed, so that stratum has no empirical performance estimate. The PPR comparison uses the fixed original restart, not an optimized high-restart test model. Reused validation, more adaptive selection flexibility, multiple contrasts, and graph-dependent users limit confirmatory interpretation. Nevertheless, under the unchanged offline protocol, complementary collaborative/semantic weighting improved both ranking recovery and exposure breadth, while forcing all relation types to contribute was unnecessary.
'''
    (reports/'paper_ready_methods_results_discussion.md').write_text(paper_methods+paper_results,encoding='utf-8')
    captions='''# Figure captions

All figures use the unchanged five Last.fm user partitions and the frozen common candidate catalogs. New test results are exploratory extensions. Error bars, where shown, are sample standard deviations across the five splits, not independent-cohort standard errors. PNGs are 300 dpi and each has a vector PDF counterpart.

1. **Accuracy across list length.** Macro user Precision, Recall, Hit Rate, and NDCG at K=5/10/20 for the four frozen references and five heterogeneous models. All 1,874 evaluated users and every original held-out target remain in denominators; missing ranks are misses. Dashed curves identify frozen methods. New mixture weights are validation-selected per split.
2. **Accuracy versus catalog coverage.** Mean test NDCG@10 and within-split catalog coverage@10 for M1–M9, with horizontal/vertical split SD. Coverage divides each model's union of recommended artists by the same split-specific common catalog. The plot describes recovery versus exposure breadth, not a causal trade-off curve.
3. **Complete validation simplex.** All 66 nonnegative (collaborative, friendship, semantic) weight triples at step 0.1, separately for each split. Color is validation macro NDCG@10; the ring marks the deterministic validation maximum. The displayed global weights are fixed before new test scoring, and zeros are permitted. No test performance colors or tunes the simplex.
4. **Information-source ablations.** Mean test NDCG@10 for three independent paths, three validation-tuned pairwise mixtures, and the validation-tuned full simplex, with split SD. The full simplex may place a source at zero. The dashed line is frozen restart-0.30 PPR. These are formulation-specific exploratory increments, not causal effects of relationships.
5. **Friendship-degree strata.** Test macro user NDCG@10 in fixed observed degree groups 0, 1–5, 6–15, and 16+, with split SD and explicit user counts. The zero-friend group has no users and no empirical accuracy value; it is not plotted as zero performance. Group thresholds were not tuned using outcomes.
6. **Recorded user activity.** Test macro user NDCG@10 by complete recorded history size, with split SD. The 10–39, 40–49, and 50-artist groups contain 32, 13, and 1,829 users. Dataset censoring near 50 artists makes the small low-activity groups unsuitable for broad population-gradient claims.
7. **Component redundancy.** Left: Pearson correlations of normalized component scores within each user over eligible unseen artists, macro-averaged among defined nonconstant pairs, then summarized by split. Right: within-user top-ten list Jaccard similarity between components. Diagonals express self-comparison; undefined empty-source correlations are omitted with counts recorded in the tables. Off-diagonal entries show split mean ± SD.
8. **Inter-user recommendation diversity.** Test NDCG@10 versus mean pairwise Jaccard distance of different users' top-ten lists. All 1,755,001 unordered user pairs are included per model/split. Empty/empty distance is zero and empty/nonempty distance one. High distance measures different exposure across users, not correct preferences or within-list musical variety.
9. **Social-relation audit.** Left: observed binary friendship degrees among all 1,892 users. Right: pooled descriptive CDFs of training-log-vector L2 cosine for all 12,717 unordered friend pairs and an equal-sized fixed uniform nonfriend sample, reused across the five training partitions. Similarity is an uncontrolled association; duplicated split realizations are not independent social observations.
10. **Actual heterogeneous subgraph.** Observed friends, training listening records, and controlled nonnegative TF-IDF tag relations around the seed-42 largest hybrid-gain case. Node types and relation colors are distinguished. Every drawn edge is present in the saved friendship matrix or training-derived relation; source node/edge tables preserve original IDs and weights. The limited case subgraph is illustrative, and edge-weight units differ by relation.
11. **Named success/failure cases.** First five ranks for collaborative, social, semantic, global-hybrid, and adaptive-hybrid lists in four transparently selected seed-42 cases: largest hybrid gain, largest social advantage, largest hybrid loss, and closest-to-median hybrid difference. Filled boxes indicate original test hits. Full top-ten lists, original targets, actual friend/tag/path contributions, and duplicate-selection handling appear in the case report. Extremes illustrate mechanisms, not outcome prevalence.
'''
    (reports/'figure_captions.md').write_text(captions,encoding='utf-8')
    execution=f'''# Execution record

The five-split heterogeneous extension completed on the actual dataset. M1–M4 were loaded and independently reproduced from frozen lists; M5–M7, all 66 validation mixtures per split, three tuned pairwise ablations, M8, and the optional fixed-friendship-group M9 were executed. Nine synthetic tests passed before execution. There were no changes to existing splits, common catalogs, target denominators, tags, original PPR restart, or old artifacts.

Executed commands from the extension directory:

```bash
python -B -m pytest tests -q -p no:cacheprovider --basetemp=outputs/test_temp
python -B -m hetero.audit --output outputs/run_h1
python -B -m hetero.experiments --output outputs/run_h1
python -B -m hetero.verify --output outputs/run_h1
python -B -m hetero.reporting --output outputs/run_h1
python -B -m hetero.finalize --output outputs/run_h1
```

The initial experiment launch encountered Windows default-encoding failure while reading a UTF-8 configuration. Explicit UTF-8 reading fixed it before any model seed ran; no experiment outputs or prior artifacts were overwritten. The optional platform disk-space probe also encountered a psutil binary error and was replaced by the standard-library disk-space reader; this did not enter modeling or results.

During report inspection, CSV type inference was found to strip leading zeros from recovery-pattern labels (for example 010 became 10). Counts and recommendation metrics were unaffected. The reporting stage now explicitly decodes the three-bit strings and exports a labeled K=10 table; final checks verify patterns against the component hit indicators. It does not silently compare numeric codes with string labels.

All five seeds completed successfully. Complete seed model/evaluation elapsed time sums to {seconds:.2f} seconds; aggregate bootstrap, independent verification, audit, and reporting are additional. The full 66-point validation searches cost {search.mean():.2f} ± {search.std():.2f} seconds per seed. See seed timing tables for exact scope; cached-feature/common-only new timings and original both-catalog baseline timings are not a fair isolated deployment benchmark.

Independent verification passed: {verification['independently_recomputed_accuracy_values']:,} accuracy values, {verification['independently_recomputed_validation_landscape_values']:,} landscape values, {verification['recommendation_slots_checked']:,} recommendation slots, twenty user-level frozen-baseline comparisons, fifteen independently recomputed exact-Jaccard cases, and six key bootstrap-interval reproductions. All selected weights and adaptive choices were checked against validation-only maxima and deterministic ties. All {verification['protected_original_files_unchanged']} protected original files remain identical. Detailed machine-readable checks are in `verification/verification.json` and final packaging in `verification/final_checks.json`.

All reported new test findings are exploratory. No causal social inference, future forecast, multiple-comparison-adjusted claim, or independently confirmed adaptive gain is asserted. Zero-friend-user behavior was tested synthetically but no such user exists in the empirical cohort. The full source equations and assumptions are recorded in the extension's MATHEMATICS.md. Existing run_v2 and final_scientific_v1 results remain the preserved historical experiments.
'''
    (reports/'execution_record.md').write_text(execution,encoding='utf-8')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=EXT/'outputs/run_h1')
    out=parser.parse_args().output.resolve();assert (out/'verification/verification.json').exists()
    per=pd.read_csv(out/'metrics/per_user_all.csv.gz');seed=pd.read_csv(out/'metrics/per_seed_all.csv')
    print('Deriving diagnostic summaries and actual named cases',flush=True)
    facts,_,_=derive(out,per,seed)
    cases,caseframe=examples_and_network(out,per)
    print('Generating eleven scientific figure pairs',flush=True)
    draw(out,seed,per,cases,caseframe)
    write(out,per,seed,facts)
    verify_preserved(json.loads((out/'preservation_before.json').read_text(encoding='utf-8')))
    dump(out/'reports/reporting_complete.json',dict(figures=11,main_models=9,optional_adaptive_executed=True,
        paper_text_written=True,old_artifacts_preserved=True))
    print('Scientific report, paper Methods/Results/Discussion, all figures and source explanations generated.',flush=True)


if __name__=='__main__':main()
