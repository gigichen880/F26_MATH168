# Targeted scientific refinement of the frozen Last.fm result

## Status and evidence boundaries

**Primary result: `outputs/run_v2`, frozen.** All test numbers below are copied or aggregated from its saved results. The added experiment evaluates only symmetric log-weighted PPR at restart 0.40, 0.50, 0.60, 0.70, 0.80, and 0.90 on the existing validation partitions. It does not alter splits, tags, candidate catalogs, exclusion rules, primary hyperparameters, test metrics, or recommendation algorithms. The raw-weight and user-normalized PPR sensitivities are left unchanged. The frozen primary's original restart remains 0.30 in every split.

## 1. Additional restart values: validation only

Each of 30 added seed/restart combinations uses the saved full training graph, the same 1,874 validation users, and all original validation targets, including common-ineligible targets. Restart comparison uses common-catalog macro user NDCG@10. The same additional configurations also have separately labeled full-catalog validation metrics at K=5/10/20; none has test metrics. The original four grid points below are read from saved validation outputs rather than recomputed or relabeled as new results. Sample SD describes split variability.

| Restart r | Source | Common-catalog validation NDCG@10 |
| --- | --- | --- |
| 0.10 | Frozen original validation | 0.10371 ± 0.00189 |
| 0.15 | Frozen original validation | 0.11570 ± 0.00197 |
| 0.20 | Frozen original validation | 0.12378 ± 0.00244 |
| 0.30 | Frozen original validation | 0.13357 ± 0.00349 |
| 0.40 | Additional validation only | 0.13967 ± 0.00402 |
| 0.50 | Additional validation only | 0.14405 ± 0.00373 |
| 0.60 | Additional validation only | 0.14702 ± 0.00383 |
| 0.70 | Additional validation only | 0.14871 ± 0.00366 |
| 0.80 | Additional validation only | 0.14971 ± 0.00365 |
| 0.90 | Additional validation only | 0.15059 ± 0.00362 |

The highest **observed validation** score is at 0.90 in all five splits. Mean validation NDCG@10 rises from 0.13357 to 0.15059: an absolute difference of 0.01702, or 12.74% relative. Within-split differences range 0.01576–0.01814. Scores increase at every successive tested value within every split. This is a descriptive, post-primary validation sensitivity, not an independent new validation sample. No significance claim is made for the new sweep. Because 0.90 is the new upper boundary, the result identifies no interior or global optimum; setting restart exactly one would produce no artist probability mass. In particular, **0.15059 is a validation result and must never be substituted for the primary test NDCG of 0.13509**.

![Supplementary validation-only restart sweep](supplementary_validation/extended_restart_validation.png)

Supplementary figure caption: Log-weighted bipartite PPR validation NDCG@10 across restart probabilities, using the five frozen training/validation partitions and all 1,874 evaluation users per split. Thin curves show individual splits and the black curve their mean. Original grid values 0.10–0.30 are taken from frozen validation outputs; shaded values 0.40–0.90 are the added validation-only evaluations. All original validation targets remain in the ranking denominators. The dashed line marks the unchanged primary-test restart of 0.30. The maximum at the new boundary does not establish a global optimum, and no added restart was evaluated against test targets.

The exact derivation in [ppr_solver_derivation.md](ppr_solver_derivation.md) explains this trend: after filtering training artists, the shortest useful term is proportional to the three-step transition RCR, and each extra pair of steps is discounted by another factor (1−r)². Higher restart thus emphasizes local shared-listening structure. The trend is consistent with local structure being useful here; it does not experimentally isolate a causal mechanism.

## 2. Common versus full catalog: frozen test results side by side

All entries are mean ± sample SD across five splits at K=10. Accuracy uses the same original test targets and all 1,874 users in both catalogs. Unique-artist counts are mean within-split unions, not unions accumulated over the five seeds.

| Model | Common NDCG@10 | Full NDCG@10 | Common Recall@10 | Full Recall@10 | Common coverage@10 | Full coverage@10 | Common unique artists | Full unique artists |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Degree popularity | 0.0624 ± 0.0015 | 0.0624 ± 0.0015 | 0.0700 ± 0.0015 | 0.0700 ± 0.0015 | 0.44 ± 0.01% | 0.15 ± 0.00% | 26.0 | 26.0 |
| Strength popularity | 0.0521 ± 0.0044 | 0.0521 ± 0.0044 | 0.0619 ± 0.0061 | 0.0619 ± 0.0061 | 0.42 ± 0.03% | 0.14 ± 0.01% | 25.0 | 25.0 |
| PPR | 0.1351 ± 0.0035 | 0.1353 ± 0.0035 | 0.1445 ± 0.0020 | 0.1447 ± 0.0021 | 7.91 ± 0.29% | 2.89 ± 0.10% | 466.8 | 509.0 |
| TF-IDF content | 0.0835 ± 0.0024 | 0.0835 ± 0.0024 | 0.0918 ± 0.0025 | 0.0918 ± 0.0025 | 29.14 ± 0.29% | 9.75 ± 0.12% | 1720.0 | 1720.0 |


The **common candidate catalog** contains 5,864–5,946 artists (mean 5,901.8) with positive training degree and usable leakage-controlled tags. Formal common-catalog membership covers 75.95% of original test interactions; macro user eligibility is 75.88%. Between 30 and 42 users per split have no eligible test target and nevertheless remain in primary averages. The complete training graph is used for PPR, including artists outside this recommendation catalog.

The **full candidate catalog** contains all 17,632 original listening artists and therefore 100% of original targets by ID membership. Membership is not the same as positive-score support: only 87.57% of test interactions have an artist with a training listener, leaving 12.43% training-cold. These four formulations cannot recover those cold artists; PPR reachability and content-neighbor sparsity may further restrict support. Neither evaluation silently discards such targets.

The degree, strength, and content models have **identical top-ten lists** between the catalogs in every split. For content, moving from 29.14% to 9.75% coverage is entirely a denominator change; its mean within-split union stays at 1,720 artists. PPR's mean union instead rises from 466.8 to 509.0 artists while percentage coverage falls from 7.91% to 2.89% because the denominator grows more. PPR test NDCG changes from 0.13509 to 0.13530, an absolute increase of about 0.00021. Only 31–38 users per split have a changed PPR top-ten list; an average of 88.6 full-catalog top-ten slots lie outside the common catalog, among 18,740 returned slots per split. These small observed changes do not mean every out-of-common or cold target is recoverable. See `catalog_recommendation_overlap.csv` for the saved-list comparison.

## 3. Accuracy, popularity, and exposure breadth

There is no general law that more popular recommendations must be more accurate. In the primary common catalog, PPR improves on degree's NDCG@10 by 116.4% while lowering mean recommended degree from 353.1 to 266.4, a **24.5% reduction**. It also increases catalog coverage. Thus PPR descriptively improves accuracy and breadth simultaneously relative to this global baseline.

The relevant trade-off appears between PPR and content: NDCG@10 is 0.13509 versus 0.08352, but content covers **3.68 times** as much of the common catalog and lowers mean recommended degree from 266.4 to 71.9 (**73.0% lower**). Its long-tail slot share is 19.03%, compared with PPR's 0.28%. After averaging each user's five observations, PPR has higher NDCG for 1296/1874 users (69.16%), content for 397 (21.18%), and 181 tie (9.66%). All 1,873 users with comparable nonempty popularity averages receive higher mean-degree recommendations from PPR; the remaining user has no returned content list across the splits. That user is retained in every primary accuracy average. These paired descriptions avoid counting repeated split observations as independent users.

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
