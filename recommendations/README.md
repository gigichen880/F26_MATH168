# Last.fm artist recommendation

Executed recommendation component for the HetRec 2011 Last.fm 2K data in the parent directory. Original datasets and teammate files are preserved. The referenced `analysis.ipynb` was absent from the supplied workspace.

## Start here

The authoritative completed experiment is **`outputs/run_v2`**. See its [scientific report](outputs/run_v2/reports/scientific_report.md), [paper-ready Methods and Results](outputs/run_v2/reports/paper_ready_methods_results.md), [full comparison table](outputs/run_v2/reports/final_comparison_table.csv), [execution record](outputs/run_v2/reports/execution_record.md), and [named recommendation cases](outputs/run_v2/reports/recommendation_examples.md). The [executed narrative notebook](recommendation.ipynb) displays all major findings, figures, and verification outcomes.

`run_v1` is preserved as a preliminary run. V2 fixes the diagnostic count of **unseen** positive content candidates, adds a macro user eligibility ceiling, records content feature-fitting time, and adds a validation-only frequent-tag ablation. The primary splits, models, recommendation rankings, and accuracy results are unchanged. Its partial reporting attempt is superseded by v2.

At K=10, common-catalog test NDCG is **0.13509 PPR**, **0.08352 content**, **0.06244 degree**, and **0.05208 strength**. All five seeds use all 1,874 eligible users. The conservative training-linked tag policy leaves 5,864–5,946 common-catalog artists and about 76% test-target eligibility; all original held-out targets remain in primary denominators.

## Reproduce

Use Python 3.13 and the pinned versions in `requirements.txt` (exact executed environment also saved in each run). Run these commands from this directory:

```bash
python -m pip install -r requirements.txt
python -m pytest tests -q --basetemp=outputs/pytest_temp
python -m src.experiments --output outputs/run_new
python -m src.verify --output outputs/run_new
python -m src.reporting --output outputs/run_new --execute-notebook
python -m src.finalize --output outputs/run_new
```

The existing environment already has the dependencies; installation was not needed for the delivered run. To inspect the completed study, open `recommendation.ipynb`; rerunning it reads saved results and does not retrain models. An executed notebook copy is also preserved in the run's report directory. Because the host's separate Jupyter launcher failed with Windows DLL error 623, `--execute-notebook` uses in-process IPython to actually run all cells and capture their MIME displays. The output remains a standard notebook that can be run normally in a working Jupyter environment.

Use a **fresh output name** to preserve runs. `--resume` reuses completed seeds after checking configuration and raw-data hashes; use it only with the same implementation. `--data-dir` accepts an alternate raw-data directory on experiment, verification, and reporting commands. Defaults resolve from source locations rather than machine-specific paths. Four BLAS threads bound CPU use. The first run completed all five model/sensitivity experiments in a few minutes on the supplied machine; saved-artifact verification and notebook rendering take additional time. Timing values are machine-dependent.

## Protocol

- Evaluate users with at least ten distinct artists; retain the 18 lower-activity users as training background. Split each evaluated history at seeds 42–46, holding out `max(1, floor(0.1*n + 0.5))` artists each for validation and test and training on the remainder. There are no chronological listening timestamps.
- Preserve raw counts; use `log1p` edges for primary PPR and normalized `log1p` training weights for content profiles.
- Retain a tag only if its exact `(tagger, artist)` pair is a training listening interaction; count unique tagging users. Thus own held-out tags and tag-only pairs do not enter features. Fit smooth TF-IDF/L2 on usable training artist documents.
- Fit the graph on **all training interactions**, including untagged artists. Primary candidates are positive-degree artists with usable controlled tags. Supplementary full candidates are all 17,632 original listening artists.
- Keep **every evaluated user and every original held-out target** in primary Precision/Recall/Hit Rate/NDCG denominators. No target becomes irrelevant merely because its artist is absent from the common catalog.
- All four models use identical candidate and seen-history exclusions. Rank positive scores only, descending then ascending artist ID. Missing lists/slots are accuracy misses; no popularity fallback.
- Select PPR restart independently per seed using common-catalog validation NDCG@10 over 0.10/0.15/0.20/0.30; tie to smaller restart. Never select by test results and do not refit on validation.
- Top-100 content is fixed. Top-50/200 neighborhoods and tag ablations use validation only. Raw-weight and symmetric within-user-normalized PPR are separately validation-tuned exploratory variants.
- Head artists have training listener degree at or above the active-artist higher-method 80th percentile, including ties. Positive degree below that threshold defines the long tail; degree-zero targets are cold.
- Macro user metrics precede split averaging. Split SD is descriptive. Bootstrap paired differences average five observations **within each user** and resample user clusters, not seeds or pooled user/split rows.

## Implementation and checks

`src/preprocessing.py` audits sources and produces splits and controlled tags. `popularity.py` implements degree/strength and deterministic filtering. `personalized_pagerank.py` solves the exact bipartite stationary equation through a symmetric user-system Cholesky solve, with artist scoring in sparse batches. `content_based.py` builds TF-IDF and sparse cosine neighbors, using block products rather than a dense artist-squared matrix. `evaluation.py` implements metrics and paired bootstrap. `experiments.py` orchestrates all five seeds. `verify.py` independently recomputes saved metric values and checks leakage/filtering/provenance. `reporting.py` builds figures, reports, examples, and the executed notebook.

Ten synthetic tests cover known metric results, short/empty lists, candidate/seen filtering, deterministic ties, split disjointness/background users, unique taggers and leakage, raw degree/strength, exact PPR versus NetworkX, symmetric normalized-edge transitions, TF-IDF/neighbors/profile scoring, and user-cluster resampling. The real-data pipeline also checks transition sums, full stationary residuals, mass conservation, nonnegative probabilities, held-out-edge absence, and three predetermined NetworkX reference users in every split. Independent verification checks every saved accuracy value, all recommendation slots, aggregate means, raw hashes, and selection from validation only.

## Output map

```text
recommendation.ipynb
src/                         # executable modules
tests/test_core.py
outputs/run_v2/
  configuration.json         # seeds, catalogs, selection rules
  environment.json           # actual Python/package versions
  source_sha256.json         # source/test hashes at experiment start
  data_audit.json            # actual counts, quality flags, raw hashes
  execution_complete.json
  seed_42/ ... seed_46/
    splits/interactions.csv.gz  # every original edge + partition/raw/log counts
    splits/index.npz           # partition and exact ID mappings
    cache/                     # raw train matrix, counts, TF-IDF, top-200 cosine
    audit/                     # eligibility, tags, profiles, PPR/NX diagnostics
    metrics/                   # per-user/per-seed, tuning, runtime, recovery
    recommendations/           # six models, both catalogs, top-20 lists
  metrics/
    per_user_all.csv.gz
    per_seed_all.csv
    summary.csv
    paired_cluster_bootstrap.csv
    catalog_and_preprocessing.csv
    activity_groups.csv
    training_mass_groups.csv
    popularity_group_recovery.csv
    macro_popularity_group_recovery.csv
    user_popularity_group_recovery.csv.gz
  figures/                    # nine 300-dpi PNG + vector PDF pairs
  reports/                    # scientific report, paper text, table, examples,
                              # executed notebook, verification/execution record
```

`user_index` / `artist_index` are zero-based sorted matrix coordinates, **not original IDs**; original IDs are explicitly mapped in every split NPZ and recommendation CSV. All metrics labeled `eligible_*` are supplementary common-eligible-target diagnostics; `NaN` means no eligible target and affects only those explicitly conditional columns. Primary accuracy always uses original targets and all users. Popularity averages omit empty lists (and report completion separately). Target-level recovery and user-macro group recall have different denominators and separate filenames. Runtime for a selected configuration excludes the other validation candidates; complete seed elapsed times include tuning and reference checks.

## Limits

Results measure offline recovery of a censored snapshot, not causal benefit, true dislikes, or chronological forecasting. Training-linked metadata intentionally sacrifices coverage. The restart optimum lies on the tested boundary, so a global optimum is not established. Bootstrap intervals are pointwise exploratory, condition on fitted models, and do not incorporate between-user graph dependence or full refitting uncertainty. Five random splits are not five independent datasets. See the scientific report for quantitative eligibility, completion, long-tail, and cold-target limits.

Dataset attribution and noncommercial terms are in the original `../readme.txt`. Implementation references: [NetworkX PageRank](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.link_analysis.pagerank_alg.pagerank.html), [scikit-learn TF-IDF](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfTransformer.html).
