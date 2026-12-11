# Four figures selected for the recommendation section

All four are **existing frozen `run_v2` figures**, copied without changing their contents. PNG and vector PDF copies are in `paper_figures/`; `paper_figures/provenance.csv` records source paths and matching SHA-256 hashes. Use the PDFs for typeset publication. The new extended-restart plot is supplementary and is not substituted for one of these primary-result figures.

## Figure 1. Ranking accuracy of the four recommendation methods

Files: [PDF](paper_figures/figure_1_model_comparison.pdf), [PNG](paper_figures/figure_1_model_comparison.png). Original: `01_model_comparison`.

**Caption.** Held-out artist-recovery accuracy for degree popularity, raw listening-strength popularity, log-weighted bipartite personalized PageRank (PPR), and top-100 TF-IDF cosine recommendation in the HetRec 2011 Last.fm dataset. Bars show macro user Precision@10, Recall@10, Hit Rate@10, and NDCG@10, averaged across five random approximately 80/10/10 splits of 1,874 users with at least ten recorded artists; error bars indicate the sample standard deviation across splits. All methods share training-history exclusion and the training-active, tag-covered common candidate catalog. All original test targets, including targets outside that catalog, remain in metric denominators. PPR restart was validation-selected from 0.10, 0.15, 0.20, and 0.30, selecting 0.30 in every split. These are frozen primary test results; error bars do not represent independent-cohort uncertainty.

**Selection rationale.** Establishes the central recovery comparison using four complementary accuracy metrics, without assuming personalization must outperform popularity.

## Figure 2. Ranking accuracy and catalog breadth

Files: [PDF](paper_figures/figure_2_coverage_accuracy.pdf), [PNG](paper_figures/figure_2_coverage_accuracy.png). Original: `04_coverage_accuracy`.

**Caption.** Accuracy–coverage comparison of four artist recommenders on the frozen primary common-catalog test evaluation. Each point shows mean macro user NDCG@10 against mean catalog coverage@10 across five random splits of 1,874 eligible Last.fm users; horizontal and vertical error bars show sample split standard deviations. Coverage is the number of distinct artists recommended in any user's top ten divided by that split's common catalog of 5,864–5,946 training-active artists with usable leakage-controlled tag vectors. Accuracy retains every original held-out target and every evaluated user. PPR achieves higher NDCG, while TF-IDF content reaches a broader catalog. Coverage uses the common-catalog denominator and must not be compared directly with a full-catalog percentage without accounting for catalog size. PPR uses the original validation-selected restart of 0.30.

**Selection rationale.** Makes the accuracy–breadth trade-off visible and supplies the correct denominator for the paper's coverage claims.

## Figure 3. Popularity concentration in recommended artists

Files: [PDF](paper_figures/figure_3_recommendation_popularity.pdf), [PNG](paper_figures/figure_3_recommendation_popularity.png). Original: `05_recommendation_popularity`.

**Caption.** Empirical cumulative distributions of training listener degree among returned top-ten recommendation slots for degree popularity, raw strength popularity, log-weighted PPR, and TF-IDF content. The horizontal axis gives the artist's number of distinct training listeners on a logarithmic scale; the vertical axis gives the fraction of returned slots at or below that degree. Slots are pooled across the same 1,874 evaluated users and five frozen primary random splits, using identical common candidate catalogs and training-history exclusions. Repeated recommendations count repeatedly, so the curves describe exposure concentration rather than a distribution over distinct catalog artists. Content places substantially more exposure on low-degree artists. PPR uses restart 0.30, selected under the original validation grid. The pooled curves are descriptive and do not imply independent slot observations or user preference for less-popular music.

**Selection rationale.** Shows the full exposure distribution rather than reducing popularity bias to a single mean.

## Figure 4. Recovery of head, long-tail, and cold targets

Files: [PDF](paper_figures/figure_4_target_popularity_recovery.pdf), [PNG](paper_figures/figure_4_target_popularity_recovery.png). Original: `07_target_popularity_recovery`.

**Caption.** Fraction of original held-out user–artist interactions recovered in top-ten lists, grouped by artist popularity measured exclusively on training interactions. Head artists have listener degree at or above the higher-method 80th percentile among training-active artists; this threshold equals three in all five splits, with all degree-three ties assigned to the head. Long-tail artists have degree one or two; cold artists have no training listener. Bars are mean target-level recovery across five frozen primary splits, with sample split standard deviations. This interaction-denominated statistic differs from macro user Recall@10. All four methods use the common candidate catalog, and out-of-catalog targets remain in their popularity-group denominators. Mean target eligibility is approximately 93.85% for head artists, 28.41% for long-tail artists, and zero for cold artists, so group differences reflect both candidate eligibility and ranking. Content recovers more long-tail targets, while PPR recovers more head targets. PPR retains its original restart of 0.30.

**Selection rationale.** Reveals where recovery gains occur and explicitly separates ranking performance from unequal target eligibility.

## Why the other existing figures are supplementary

The K-dependence figure supports the complete numerical K=5/10/20 table but is less central than the head/tail diagnostic in a four-figure limit. The old restart plot stops at 0.30 and should not represent the extended analysis. Recorded artist-count activity groups are highly imbalanced because 1,829 of 1,874 evaluated users have exactly 50 recorded artists. Named recommendation cases illustrate mechanisms but are outcome-selected examples, not population summaries. None of these original figures is altered or deleted.
