# MATH 168 Music-Listener Network: Implementation Plan

## 1. Project goal

Use the HetRec 2011 Last.fm dataset to answer three connected questions:

1. **Artist communities:** Do artist communities inferred from listening behavior agree with communities inferred from user-generated tags?
2. **Friendship homophily:** Are friends more similar in musical taste than comparable non-friends?
3. **Artist recommendation:** Does Personalized PageRank recover held-out user-artist interactions better than popularity and tag-based baselines?

The first two questions are the **core project**. Recommendation is an extension to complete after the core analysis is correct and reproducible.

This plan operationalizes the methods in [the proposal](Math168_Proposal_Team1.pdf) and uses [the written-project rubric](ProjectRubric.pdf) as a completion checklist.

## 2. Scope and main decisions

- The unit being recommended is an **artist**, not a song; the dataset has artist-level listening counts.
- Play counts will be transformed with `log1p(weight)` so extreme counts do not dominate similarity.
- Friendship will be treated as an undirected network after reciprocal rows are collapsed.
- Tag processing will be conservative and reproducible. The main analysis will not rely on manually merging thousands of purported synonyms.
- Artist similarities will be sparsified with a mutual k-nearest-neighbor rule rather than stored as a dense all-pairs matrix.
- All thresholds will receive a sensitivity analysis.
- Homophily results will be described as associations, not causal effects.
- Recommendation will use user-level held-out interactions and will prevent test interactions from entering training features.

## 3. Proposed repository structure

```text
F26_MATH168/
├── hetrec2011-lastfm-2k/       # original, read-only data
├── src/
│   ├── config.py               # paths, seeds, and analysis constants
│   ├── load_validate.py        # schema and integrity validation
│   ├── preprocess.py           # cleaned tables and sparse matrices
│   ├── communities.py          # artist similarities and Louvain
│   ├── homophily.py            # friend/non-friend comparisons
│   ├── recommend.py            # baselines, PPR, and evaluation
│   └── plotting.py             # shared publication-style plotting
├── tests/                      # small tests for transformations and leakage
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_artist_communities.ipynb
│   ├── 03_friendship_homophily.ipynb
│   └── 04_recommendation.ipynb
├── data/processed/             # generated tables and sparse matrices
├── results/
│   ├── tables/
│   ├── figures/
│   └── models/
└── report/
```

Reusable logic belongs in `src/`; notebooks should call those functions and present results rather than contain the only copy of the analysis.

## 4. Data preprocessing plan

### 4.1 Input tables

| File | Role | Main fields |
|---|---|---|
| `artists.dat` | Artist lookup | `id`, `name`, URLs |
| `tags.dat` | Tag lookup | `tagID`, `tagValue` |
| `user_artists.dat` | Weighted user-artist edges | `userID`, `artistID`, `weight` |
| `user_friends.dat` | Friendship edges | `userID`, `friendID` |
| `user_taggedartists.dat` | User-artist-tag assignments | IDs and calendar date |
| `user_taggedartists-timestamps.dat` | Alternative representation of the same assignments | IDs and timestamp |

Use `user_taggedartists.dat` for the main pipeline. Do not concatenate it with the timestamp file because they describe the same 186,479 assignments.

### 4.2 Stage A: load and validate raw data

Load every `.dat` file as tab-separated data with explicit dtypes. Before transformation, check:

- Required columns are present.
- ID and count columns are numeric and nonmissing.
- `weight > 0` for every user-artist edge.
- Artist IDs referenced by listening/tagging tables exist in `artists.dat`.
- Tag IDs referenced by tag assignments exist in `tags.dat`.
- Artist and tag lookup IDs are unique.
- There are no self-friendship edges.
- The two tag-assignment files have the same row count and the same ID triples.
- Raw row counts agree with the distributed documentation:
  - 17,632 artists
  - 11,946 tags
  - 92,834 user-artist rows
  - 25,434 directed friendship rows
  - 186,479 tag-assignment rows

These checks should raise an informative error, not silently drop bad rows.

### 4.3 Stage B: clean lookup tables

For artist names:

1. Preserve the original string.
2. Decode safely and normalize Unicode for display.
3. Do not merge artists solely because their names match; IDs remain authoritative.

For tags, create `tagValue_clean` using:

1. Unicode NFKC normalization.
2. Lowercasing.
3. Leading/trailing whitespace removal.
4. Internal whitespace collapse.
5. Empty-string removal.

Do not stem words or manually merge broad concepts in the main analysis. For example, `indie`, `indie rock`, and `indie pop` may convey different information. If a small synonym map is later tested, keep it in a version-controlled file and report it as a sensitivity analysis.

### 4.4 Stage C: construct the listening table and matrix

For `user_artists.dat`:

1. If duplicate `(userID, artistID)` rows exist, sum their weights and record the duplicate count.
2. Keep both raw `weight` and transformed

   ```math
   w_{ua} = \log(1 + \text{weight}_{ua}).
   ```

3. Construct sparse user-by-artist matrix `W_raw` from raw counts.
4. Construct sparse user-by-artist matrix `W_log` from transformed counts.
5. Create an L2 row-normalized copy `W_user_norm` for user cosine similarity.
6. Create an L2 column-normalized/transposed artist-by-user representation for listening-based artist similarity.

Never materialize a dense 1,892-by-17,632 array unless a small filtered subset is explicitly required.

### 4.5 Stage D: construct the friendship graph

The raw file represents each bidirectional friendship twice. Convert every row to the canonical ordered pair

```text
(min(userID, friendID), max(userID, friendID))
```

Then:

1. Remove exact duplicates.
2. Verify the result contains 12,717 unique undirected edges.
3. Verify all endpoints have listening records; record any exceptions.
4. Compute degree for matching and descriptive analysis.
5. Save an undirected edge list and a sparse symmetric adjacency matrix `F`.

### 4.6 Stage E: construct the artist-tag matrix

Use the dated tag file and deduplicate exact `(userID, artistID, tagID)` triples. This prevents one user repeatedly applying the same tag from dominating an artist profile.

For each artist-tag pair, define the raw value as the number of distinct users who assigned that tag:

```math
c_{at} = \left|\{u: u \text{ assigned tag } t \text{ to artist } a\}\right|.
```

Filter tags using a documented artist-frequency rule. Initial values to test are:

- tag occurs for at least 5 distinct artists; and
- tag occurs for no more than 50% of retained artists.

Then compute artist-level TF-IDF:

```math
\operatorname{tfidf}_{at} = \log(1+c_{at})
\log\left(\frac{1+N_A}{1+\operatorname{df}_t}\right),
```

where `N_A` is the number of retained artists and `df_t` is the number of artists receiving tag `t`. L2-normalize each artist row to obtain sparse matrix `T`.

The primary analysis should not remove subjective tags such as `favorites` or `seen live` through an undocumented judgment call. If these appear to dominate results, define a small, published blocklist and compare results with and without it.

### 4.7 Stage F: choose a common artist universe

Partition comparison requires the listening- and tag-based networks to contain the same artists. Start with artists having:

- at least 5 distinct listeners; and
- at least 3 distinct users assigning retained tags.

Before freezing these cutoffs, report:

- number and percentage of artists retained;
- percentage of listening weight retained;
- number of users still represented;
- network isolation rate after k-nearest-neighbor construction.

Perform sensitivity analyses for listener cutoffs `{3, 5, 10}` and tagger cutoffs `{2, 3, 5}`. Select the primary cutoff based on coverage and network stability, not based on which value gives the most favorable hypothesis result.

### 4.8 Stage G: construct user taste profiles

Create two user representations.

**Community profile**

After artist communities are estimated, aggregate each user's transformed listening weight by community:

```math
p_{uc} =
\frac{\sum_{a \in c} w_{ua}}
     {\sum_a w_{ua}}.
```

This produces an interpretable user-by-community matrix `P`.

**Semantic tag profile**

Combine listening and artist-tag features:

```math
X = W_{\log}T.
```

L2-normalize rows of `X` before cosine similarity. Use this as a robustness check for the community-based homophily result.

### 4.9 Stage H: prepare leakage-safe recommendation splits

Listening data have no interaction timestamps, so this is a missing-link evaluation rather than a claim about future behavior.

1. Keep users with at least 10 distinct artists.
2. For each eligible user, split their observed artist edges into approximately 70% training, 10% validation, and 20% test, with at least one validation edge and two test edges when possible.
3. Use fixed, recorded seeds. Recommended repeated seeds: `168`, `1168`, `2168`, `3168`, and `4168`.
4. Construct the PPR graph using training edges only.
5. Tune hyperparameters such as PPR restart probability and neighborhood size on validation edges only.
6. Evaluate once on the test edges for that split.
7. Exclude already-seen training artists from each user's recommendation list.

Tag-based leakage needs special care because a user's tag assignment to a held-out artist reveals that the user knows the artist. For each evaluation split, exclude the target user's tag assignments to validation/test artists from any personalized features. Population-level artist tag profiles may use assignments from other users. The implementation should include a test confirming that no validation/test user-artist edge enters a training-derived profile.

### 4.10 Preprocessing outputs

Save generated data under `data/processed/`; do not alter the original `.dat` files.

| Output | Suggested format | Purpose |
|---|---|---|
| Clean lookup/edge tables | Parquet or CSV | Auditable joins and summaries |
| ID-to-index mappings | JSON/CSV | Reproducible sparse matrix indexing |
| `W_raw`, `W_log`, `W_user_norm` | SciPy `.npz` | Listening analysis |
| `F` | SciPy `.npz` | Friendship analysis |
| `T` | SciPy `.npz` | Tag/content analysis |
| Train/validation/test edges | Parquet or CSV | Reproducible recommendation evaluation |
| Preprocessing manifest | JSON | Parameters, seeds, counts, checksums, and versions |

Each run should write a short manifest containing the raw row counts, retained counts, filtering thresholds, random seed, and code version/commit when available.

### 4.11 Preprocessing acceptance criteria

Preprocessing is complete when:

- all raw validation checks pass;
- friendship edges are unique, symmetric in the matrix, and free of self-loops;
- sparse matrix index mappings reproduce the original IDs;
- no processed matrix contains NaN or infinite values;
- normalized nonzero rows have norm approximately 1;
- tag filtering and artist filtering counts are reported;
- running the pipeline twice with the same configuration produces identical outputs;
- train, validation, and test edge sets are disjoint;
- leakage tests pass;
- an EDA notebook displays the principal distributions and documents any surprising data quality issue.

## 5. Artist-community implementation

### 5.1 Network construction

For the common artist set, construct:

- a listening-based artist feature matrix from columns of `W_log`; and
- a tag-based artist feature matrix from rows of `T`.

Use cosine similarity and retain mutual k-nearest-neighbor edges. Begin with `k = 10` and test `k ∈ {5, 10, 20}`. Do not store a dense 17,632-by-17,632 similarity matrix.

### 5.2 Community detection and comparison

For both networks:

1. Run Louvain with multiple random seeds.
2. Record modularity, community count, sizes, and isolated nodes.
3. Select a representative run using a predeclared rule, such as median modularity.
4. Compare listening and tag partitions using adjusted Rand index and normalized mutual information.
5. Measure stability across k values and Louvain seeds.
6. Inspect representative communities using top artists and top tags.

Primary outputs:

- table of network and partition statistics;
- community-size distribution;
- partition-agreement table/heatmap;
- interpretable examples of agreement and disagreement.

## 6. Friendship-homophily implementation

### 6.1 Main comparison

Compute cosine similarity of community profiles for each unique friendship edge. Compare this with non-friend pairs matched approximately on:

- both users' friendship degree;
- both users' number of listened artists; and
- total transformed listening activity.

Sample more than one matched control set to quantify sampling variability.

### 6.2 Statistical inference

Report:

- friend and non-friend means/medians;
- mean or median difference;
- bootstrap confidence interval;
- standardized effect size;
- a permutation-test p-value.

As a robustness check, repeat the comparison using semantic tag profiles `X`. If feasible, compare observed results with degree-preserving randomized friendship graphs.

The written conclusion must distinguish evidence, interpretation, and assumptions. A significant result supports taste homophily but does not establish whether friendship caused taste similarity.

## 7. Recommendation implementation

Compare three methods on identical train/validation/test splits:

1. **Popularity:** rank artists by training-set listener count or transformed strength.
2. **Tag/content baseline:** aggregate similarity from a user's training artists to candidate artists using `T`.
3. **Personalized PageRank:** perform random walk with restart on the training user-artist graph, centered on the target user.

Evaluate at predeclared cutoffs such as `K ∈ {5, 10, 20}` using:

- Precision@K;
- Recall@K;
- NDCG@K;
- catalog coverage; and
- optional novelty based on inverse artist popularity.

Report uncertainty across users and repeated splits. Do not describe a method as better based on a single example user.

## 8. Figures and tables for the final report

Minimum target set:

1. Data/network schematic showing users, artists, tags, and friendships.
2. User activity, artist popularity, friendship degree, and tag-frequency distributions.
3. Listening- and tag-based artist-community comparison.
4. Friend versus matched-nonfriend taste-similarity distribution.
5. Sensitivity/robustness summary.
6. Recommendation metric comparison with uncertainty, if the extension is completed.

Every figure needs labeled axes, units where applicable, sample size, a descriptive caption, and enough methodological detail to interpret it without reading the code.

## 9. Work phases and completion gates

### Phase 1: preprocessing and EDA

- Implement loading, validation, mappings, cleaned tables, and sparse matrices.
- Produce summary tables and distributions.
- **Gate:** all preprocessing acceptance criteria pass.

### Phase 2: artist communities

- Build both artist networks.
- Run Louvain, stability checks, and partition comparison.
- **Gate:** results are stable enough to interpret across reasonable parameter choices.

### Phase 3: friendship homophily

- Build user profiles, matched controls, inference, and robustness analysis.
- **Gate:** effect estimate, uncertainty, and limitations are ready for the paper.

### Phase 4: recommendation extension

- Build leakage-safe splits, baselines, PPR, and evaluation.
- **Gate:** every method uses identical splits and no test interaction enters training.

### Phase 5: report and reproducibility

- Organize the paper as Introduction, Data, Methods, Results, Discussion, and Conclusion.
- Add mathematical definitions, captions, PNAS-style citations, bibliography, and code instructions.
- Run the rubric checklist and reproduce all figures from a clean start.

## 10. Suggested team responsibilities

- **Muyun:** validation, EDA, threshold/percolation sensitivity, and pipeline review.
- **Tianpei:** artist similarity networks, Louvain, and partition comparison.
- **Xiangting:** recommendation splits, baselines, PPR, and evaluation.
- **Zhiyi:** taste profiles, matched controls, statistical inference, and result integration.

These are ownership areas rather than silos. All members should review the shared preprocessing rules, mathematical definitions, final claims, and reproducibility instructions.

## 11. Immediate next actions

1. Create the repository structure and dependency file.
2. Implement `load_validate.py` with the raw-data assertions.
3. Implement `preprocess.py` through the `W`, `F`, and `T` matrices.
4. Create `01_eda.ipynb` and inspect retention under the candidate filters.
5. Freeze primary cutoffs in `config.py` before testing the substantive hypotheses.
6. Commit the preprocessing manifest and EDA results so every team member uses identical data products.

