# Execution and preservation record

All seven requested refinements are complete. The authoritative primary experiment remains **`outputs/run_v2`**. No original output, original source module, dataset, notebook, README, or requirement file was changed.

## Executed analyses

- Added six restart probabilities (0.40–0.90) to the same log-weighted PPR model for all five saved splits: **30** additional model evaluations, **1,874 users per split**, both existing candidate catalogs, K=5/10/20, and **validation targets only**.
- Loaded the original four restart-grid validation points without rerunning or replacing them. Chose descriptive grid maxima using common-catalog validation NDCG@10 with smaller-restart ties. All five maxima are 0.90; frozen primary-test restart remains 0.30.
- Compared existing common/full test metrics, recommendation-list identity, head/tail recovery, mean popularity, catalog unions, and paired user differences by reading frozen saved outputs. These retrospective descriptions are not new test evaluations of a high-restart model.
- Prepared the exact mathematical derivation, paper section, four unchanged existing figure pairs/captions, and a **626-word** presentation script. The new extended-grid plot is separately labeled supplementary validation.

## Successful verification

- **186 frozen run_v2 files** retain exactly their original names and SHA-256 content hashes, including original reports, figures, splits, test metrics, recommendations, and the primary artifact manifest.
- **19 original source/data files** also match the before snapshot; imports used `python -B` to avoid modifying existing bytecode caches.
- **1,349,280 additional validation metric values** were independently recomputed from saved validation rankings and original validation relevance sets. Per-seed means, candidate filtering, absence of training-history recommendations, distinctness, user counts, and coverage unions passed. There are **zero new high-restart test evaluations**.
- Full stationary residuals and mass checks passed across all added configurations (maximum residual 1.221e-15; maximum mass error 8.882e-15). Ten real-data endpoint comparisons against NetworkX passed, with maximum artist-score difference 2.009e-14.
- **30 synthetic source/restart checks** independently verified block-matrix solutions against the reduced solver, similarity transforms, positive-definite eigenvalue bounds, Cholesky factorization, user/artist mass formulas, and the odd-path series. Maximum full-block/reduced discrepancy was 2.776e-16.
- All four chosen raster/vector figure pairs are byte-identical to their frozen originals. Markdown links, equation-command preservation, control characters, key numerical claims, and script length were checked. The 626-word script takes approximately 4:10–4:30 at 140–150 words/minute before brief transitions.

## Execution issue resolved

All additional model scores and metric files completed on the first sweep. Its first independent-verification loop repeatedly decompressed an artist-ID array from NPZ files and was interrupted because of avoidable overhead. Verification was rewritten to cache ID mappings and recompute metrics in batches, then completed successfully through `extend_validation.py --verify-only` using the **already saved** model outputs. No model was rerun, no result was fabricated, and no frozen file was changed. A fresh reproduction uses the corrected verification automatically.

## Reproduce additively

See the local README. In a fresh sibling refinement directory, the order is `extend_validation.py`, `analyze_existing.py`, `build_refinement_report.py`, then `verify_refinement.py`, all run with `python -B`. Existing result directories are protected against accidental overwriting. Use the saved validation stage labels; never interpret the 0.15059 validation score at restart 0.90 as a replacement for the original 0.13509 test score at restart 0.30.

## Scientific limits

The added sweep reuses validation data after the primary analysis and is exploratory. A maximum at 0.90 is again a grid-boundary observation, not a global optimum or a demonstrated test gain. Catalog membership differs from positive-score support; coverage percentages have different denominators in the two catalogs. Popularity correlations are descriptive, user tastes and exclusions are confounders, and the repeated-user bootstrap from the frozen analysis is conditional on fitted graphs. No new algorithm, causal claim, or adjusted significance claim is introduced.
