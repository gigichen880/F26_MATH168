# Friendship–Taste Homophily Analysis (Zhiyi Chen)

## Research question

Are Last.fm users who are friends more similar in musical taste than comparable users who are not friends?

The analysis supports this hypothesis. Friends had substantially higher taste similarity than degree- and activity-matched non-friends under the primary tag-semantic measure and under three direct-listening robustness measures. Because the data are observational, the result is an association and does not establish whether friendship causes taste convergence or similar users become friends.

## Method

### Taste profiles

The primary analysis represents taste semantically using both listening and tag data.

1. Exact `(userID, artistID, tagID)` triples were deduplicated so that one user could contribute at most once to an artist–tag cell.
2. Tags used for at least 5 artists and no more than 50% of tagged artists were retained. This left 2,216 tags and 97,702 nonzero artist–tag cells.
3. Each artist–tag value was the number of distinct users applying the tag, transformed with TF–IDF:

   \[
   T_{at}=\log(1+c_{at})\log\left(\frac{1+N_A}{1+df_t}\right).
   \]

4. Listening counts were transformed as \(W_{ua}=\log(1+\text{plays}_{ua})\).
5. The user taste matrix was constructed as \(X=WT\), and every user row was L2-normalized.
6. Taste similarity between two users was the cosine similarity of their normalized rows.

As robustness checks, cosine similarity was also calculated directly from user–artist vectors using log-transformed, binary, and raw listening weights.

### Matched comparison group

The 25,434 directed friendship records were collapsed into 12,717 unique undirected friendship pairs. Each friendship was matched without replacement to one non-friend pair. Users were stratified jointly by friendship degree and total listening activity (quantile strata), and the unordered pair of endpoint strata had to agree between each friendship and its matched non-friend pair.

The matched sample was well balanced. The largest absolute standardized mean difference was 0.049, below the conventional 0.10 threshold:

| Matching variable | Friends | Matched non-friends | Standardized difference |
|---|---:|---:|---:|
| log(1 + friendship degree) | 3.269 | 3.225 | 0.049 |
| log(1 + total plays) | 10.114 | 10.112 | 0.001 |
| Number of recorded artists | 49.235 | 49.300 | -0.013 |

### Uncertainty and hypothesis test

The mean paired difference was defined as

\[
\Delta=\frac{1}{m}\sum_{i=1}^{m}
\left(s_{i,\text{friend}}-s_{i,\text{matched non-friend}}\right).
\]

Paired bootstrap resampling with 2,000 repetitions produced a descriptive 95% confidence interval. Statistical significance was evaluated with 1,000 node-label permutations: taste profiles were randomly reassigned to user nodes while the friendship and matched-pair structures were held fixed. This permutation design retains the repeated-user structure of the network. With 1,000 permutations, the smallest reportable Monte Carlo p-value is \(1/(1000+1)=0.000999\), reported as \(p<0.001\).

## Results

| Taste representation | Friend mean | Matched non-friend mean | Difference | 95% bootstrap interval | Standardized effect | Permutation p-value |
|---|---:|---:|---:|---:|---:|---:|
| Tag-semantic, log weights (primary) | 0.682 | 0.498 | 0.184 | [0.178, 0.189] | 0.596 | <0.001 |
| Direct listening, log weights | 0.200 | 0.104 | 0.096 | [0.093, 0.099] | 0.546 | <0.001 |
| Direct listening, binary | 0.177 | 0.095 | 0.083 | [0.080, 0.085] | 0.529 | <0.001 |
| Direct listening, raw weights | 0.212 | 0.071 | 0.141 | [0.137, 0.146] | 0.543 | <0.001 |

Under the primary measure, friends' mean similarity was 0.682 compared with 0.498 for matched non-friends. The difference was 0.184, meaning that friend similarity was about 36.9% higher relative to the matched non-friend mean. The paired standardized effect was 0.596. Every robustness specification produced a positive difference and a permutation p-value below 0.001.

![Estimated friendship-homophily effects](figures/08_homophily_effects.png)

**Figure 1.** Mean cosine-similarity differences between friends and degree/activity-matched non-friends. Error bars are paired bootstrap 95% intervals.

![Tag-semantic similarity distributions](figures/09_semantic_similarity_distributions.png)

**Figure 2.** Distribution of tag-semantic cosine similarity for friends and matched non-friends. Dashed lines mark group means.

## Report-ready paragraph

We tested friendship–taste homophily by comparing all 12,717 unique friendship pairs with an equal number of non-friend pairs matched on friendship degree and total listening activity. For the primary measure, we constructed TF–IDF artist-tag profiles, multiplied them by log-transformed user listening weights, and calculated cosine similarity between the resulting user taste vectors. Friends had a mean similarity of 0.682, compared with 0.498 among matched non-friends, a difference of 0.184 (paired bootstrap 95% CI [0.178, 0.189]). A node-label permutation test showed that this difference was unlikely under random assignment of taste profiles to network positions (\(p<0.001\)). The pattern was robust when taste was instead measured directly from log-weighted, binary, or raw user–artist listening vectors. These findings support friendship–taste homophily in the Last.fm sample, but they do not distinguish social influence from selection into friendships based on pre-existing similarity.

## Interpretation and limitations

- The result is associational, not causal. Cross-sectional data cannot separate **selection** (similar people become friends) from **influence** (friends' tastes converge).
- Matching reduces confounding by network degree and listening activity, but unobserved factors such as age, location, language, and platform behavior may affect both friendship and music taste.
- The dataset largely records each user's top 50 artists. A missing user–artist edge therefore should not be interpreted as proof that the user never listened to that artist.
- Tags are user-generated and may describe genre, mood, era, personal reactions, or listening context. The semantic measure is consequently a folksonomic measure of taste rather than an objective genre taxonomy.
- Artist-tag profiles use the full dataset, including tags supplied by users in the analysis. A leave-one-user-out construction would be a useful additional sensitivity analysis if time permits.
- Bootstrap intervals resample matched dyads and are descriptive; dyads share users and are not fully independent. The node-label permutation test is the primary inferential result because it preserves the network dyad structure.

## Short presentation script

> My part asks whether friends have more similar music taste than comparable non-friends. I created a semantic taste profile for each user by combining their log-transformed listening counts with TF–IDF profiles of the tags attached to each artist. I then measured cosine similarity. To avoid comparing socially active users with completely different users, I matched every one of the 12,717 friendship pairs to a non-friend pair with similar friendship degree and listening activity. The match was well balanced: all standardized differences were below 0.05. Friends' mean semantic similarity was 0.682, versus 0.498 for matched non-friends, a difference of 0.184. A network-aware node-label permutation test gave p less than 0.001. The result stayed positive with binary, log-weighted, and raw listening vectors. So we find strong evidence of friendship–taste homophily, but because these are cross-sectional observational data, we cannot tell whether friends influence one another or whether people with similar tastes become friends.

## Reproducibility

Run from the repository root:

```bash
Rscript friendship_homophily/friendship_homophily.R
```

An equivalent full Python implementation is also available:

```bash
python3 -m pip install -r friendship_homophily/requirements.txt
python3 friendship_homophily/friendship_homophily.py
```

The Python implementation writes files with a `_python` suffix so that its
random matched sample can be audited alongside, rather than overwrite, the R
outputs. Small numerical differences are expected because R and NumPy use
different random-number generators for selecting matched non-friend dyads.

The script writes:

- `friendship_homophily/results/tables/homophily_summary.csv`
- `friendship_homophily/results/tables/homophily_matching_balance.csv`
- `friendship_homophily/results/tables/homophily_profile_summary.csv`
- `friendship_homophily/results/tables/homophily_pair_similarities.csv`
- `friendship_homophily/results/figures/08_homophily_effects.png`
- `friendship_homophily/results/figures/09_semantic_similarity_distributions.png`
