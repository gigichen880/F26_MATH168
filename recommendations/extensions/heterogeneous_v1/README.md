# Exploratory heterogeneous-network recommendation extension

This is a separate implementation and experiment. **`run_v2`, `final_scientific_v1`, all pre-existing code/notebook outputs, and raw data remain unchanged.** The exact saved five splits, all 1,874 evaluation users, common candidate catalogs, target denominators, and exclusions are reused. No split is regenerated. The extension is exploratory because previous test outcomes were already examined.

## Read the results

- [Scientific report](outputs/run_h1/reports/scientific_report.md), answering all eight research questions with observed data.
- [Paper-ready Methods, Results, Discussion](outputs/run_h1/reports/paper_ready_methods_results_discussion.md).
- [Full M1–M9 comparison at K=5/10/20](outputs/run_h1/reports/full_comparison_all_models_all_k.md) and [numeric table](outputs/run_h1/reports/full_comparison_all_models_all_k.csv).
- [Expanded table including all pairwise ablations](outputs/run_h1/reports/all_main_and_ablation_models_all_k.md).
- [Exact mathematical specification](MATHEMATICS.md), including semantic diffusion versus cosine, missing sources, mixture normalization, and adaptive gating.
- [Named success and failure cases with actual friend/tag/path explanations](outputs/run_h1/reports/recommendation_examples.md).
- [Figure captions](outputs/run_h1/reports/figure_captions.md), [execution record](outputs/run_h1/reports/execution_record.md), and [independent verification](outputs/run_h1/verification/verification.json).

At K=10, mean test NDCG is **0.15068** for collaborative RCR, **0.11489** for social diffusion, **0.05725** for semantic diffusion, **0.16109** for the global hybrid, and **0.16275** for the optional adaptive hybrid, compared with frozen PPR **0.13509**. The global hybrid improves on PPR by **19.25%**, with paired user-cluster difference interval **[0.02380, 0.02818]**, and expands coverage from **7.91% to 30.89%**. These are pointwise exploratory intervals conditional on fitted networks and selection.

Global collaborative/social/semantic weights, validation-selected at seeds 42–46, are `(0.4,0.1,0.5)`, `(0.5,0.1,0.4)`, `(0.6,0,0.4)`, `(0.5,0,0.5)`, and `(0.5,0,0.5)`. Collaborative+semantic's test average is slightly above the full simplex's result; the full model is **not** retuned from this test comparison. Social information adds a small gain to collaboration alone but no demonstrated extra gain after semantics. Semantic diffusion is inaccurate alone but broad and complementary. M9 improves on M8 by about 1.03%, with more validation-selection flexibility and no independent confirmation.

## Reproduce without touching historical runs

Run from this extension directory. The installed packages are the original pinned environment (`../../requirements.txt`); the actual versions for this run are saved in `outputs/run_h1/environment.json`. No dependency installation was needed.

```bash
python -B -m pytest tests -q -p no:cacheprovider --basetemp=outputs/test_temp
python -B -m hetero.audit --output outputs/run_h2
python -B -m hetero.experiments --output outputs/run_h2
python -B -m hetero.verify --output outputs/run_h2
python -B -m hetero.reporting --output outputs/run_h2
python -B -m hetero.finalize --output outputs/run_h2
```

Use a fresh output name, as shown, to preserve the delivered `run_h1`. The audit refuses an existing output directory; completed experimental runs are not silently overwritten. Source/configuration fingerprints protect reuse. `-B` prevents bytecode writes to imported historical modules. Paths resolve from source locations, not machine-specific absolute paths. Do not run the original experiment or reporting scripts to reproduce this extension.

The cached final eligible component arrays are float64 user-by-candidate matrices, about 1.3 GB across all five splits. They support all 66 mixtures without recomputing paths and permit independent ranking checks. Path transitions and multiplications are sparse; no dense artist-by-artist matrix is constructed. Four BLAS threads are used. Timing fields distinguish original both-catalog baseline scope from new cached-feature, common-catalog scope; do not read them as controlled deployment-latency comparisons.

## Design decisions

1. **Friendships:** binary undirected OR after auditing directed rows. All 25,434 rows are unique and reciprocal, giving 12,717 undirected edges. No user has zero observed friends; synthetic tests cover that case. Friendship dates are absent, so snapshot availability with training is assumed, not established chronologically. No edge or popularity fallback is invented.
2. **Semantic weights:** reuse the frozen nonnegative L2-normalized artist TF-IDF vectors as symmetric artist–tag edge weights. Unique tagging users are counted only on exact training listening pairs. Independent row normalization gives P_AT and P_TA; zero rows remain zero. This preserves the conservative tag policy and makes the edge scaling choice explicit.
3. **Independent paths:** M5=RCR, M6=P_F R, M7=R P_AT P_TA. Intermediate graph nodes are unrestricted within training. Only destination artists are restricted to the existing common catalog and unseen history.
4. **Mixtures:** filter first, then normalize eligible component rows to L1. Redistribute weights only over available positively weighted components; return an empty list if none exist. All 66 0.1-simplex points are validation-evaluated. Exact ties prefer larger collaborative, then social, then semantic weight. Pairwise ablations use the matching 11-point edges.
5. **Adaptive M9:** validation-select the same grid within fixed friendship-degree groups 0, 1–5, 6–15, and 16+. Empty groups inherit global weights and are recorded. Zero-friend performance is not estimated because that empirical group is empty. Test source-winner labels are descriptive only and never train the gate.
6. **Metrics:** all original targets/users remain. Missing ranks are misses. Popularity and long-tail shares average returned lists, with empties reported separately. Head is training degree at least three (the percentile threshold including ties), tail degree one or two, cold degree zero. Exact inter-user Jaccard uses every unordered user pair; empty/empty distance0, empty/nonempty1. This is exposure diversity, not preference accuracy.
7. **Inference:** user-cluster bootstrap first averages a user's five paired differences, then resamples users 5,000 times. Intervals are pointwise, exploratory, conditional on fitted networks/selected weights, and omit between-user graph dependence and model/selection refitting uncertainty.

## Structure and provenance

```text
PLAN.md, MATHEMATICS.md
hetero/
  common.py             # paths, immutable inputs, preservation, saved-split loader
  audit.py              # social and controlled-tag audits
  models.py             # transitions, meta-paths, normalized mixtures, ranking
  evaluation.py         # metrics, exact inter-user diversity, bootstrap
  experiments.py        # five splits, 66-point search, ablations, adaptive model
  verify.py             # independent baseline/metric/selection checks
  report_analysis.py    # source redundancy, examples, actual-network provenance
  figures.py, reporting.py, finalize.py
tests/test_meta_paths.py # nine synthetic tests
outputs/run_h1/
  preservation_before.json, configuration.json, environment.json
  audit/                # graph degree/connectivity, fixed nonfriend sample,
                        # training similarities, tags/isolates, zero-source audits
  seed_42/ ... seed_46/
    selected_weights.csv, adaptive_group_weights.csv
    cache/              # sparse transitions, eligible_l1_components.npy,
                        # every validation ranking and per-user grid metric
    recommendations/    # exact top-20 local-index NPZ + actual-ID CSV
    diagnostics/        # transition sums, availability, effective weights,
                        # score correlations, overlap, frozen-baseline checks
    metrics/            # per-user/per-seed, target recovery, runtime, landscape
  metrics/              # all-split metrics, 330-point landscape, paired bootstrap,
                        # source/group analyses and recovery patterns
  figures/              # eleven PNG/PDF pairs
  reports/              # report, paper text, complete tables, captions,
                        # actual artist examples, node/edge provenance
  verification/         # independent checks, final artifact checks
  artifact_manifest.json
```

`user_index`, `artist_index`, and local candidate positions are different coordinates. Recommendation NPZ files explicitly store user IDs, original artist IDs, and global catalog indices. CSVs use original anonymous user/artist IDs alongside coordinates. Source recovery patterns encode `(collaborative,social,semantic)` hits; CSV inference can strip leading zeros, so decode with three-digit zero padding or use `component_exclusive_recovery_labeled_k10.csv` and the paper's formatted table. No counts are changed by that label decoding.

No assumption that every relation helps is enforced. In particular, full-simplex weights can be zero, social-only results can underperform collaboration, semantic diffusion can increase breadth while reducing accuracy, and an adaptive gate can fail individual users despite a higher average. Representative cases disclose outcome-based selection. See the report for all negative results, eligibility limits, and temporal assumptions.
