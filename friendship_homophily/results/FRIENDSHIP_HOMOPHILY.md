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

   ```math
   T_{at}=\log(1+c_{at})\log\left(\frac{1+N_A}{1+df_t}\right).
   ```

4. Listening counts were transformed as $W_{ua}=\log(1+\text{plays}_{ua})$.
5. Artist tag rows were L2-normalized before constructing the user taste matrix $X=WT$. Each user row was then L2-normalized.
6. Taste similarity between two users was the cosine similarity of their normalized rows.

As robustness checks, cosine similarity was also calculated directly from user–artist vectors using log-transformed, binary, and raw listening weights.

### Matched comparison group

The 25,434 directed friendship records were collapsed into 12,717 unique undirected friendship pairs. Each friendship was matched without replacement to one non-friend pair. Users were stratified jointly by friendship degree and total listening activity (quantile strata), and the unordered pair of endpoint strata had to agree between each friendship and its matched non-friend pair.

The largest absolute standardized mean difference was 0.052.

| Matching variable | Friends | Matched non-friends | Standardized difference |
|---|---:|---:|---:|
| log(1 + friendship degree) | 3.269 | 3.222 | 0.052 |
| log(1 + total plays) | 10.114 | 10.110 | 0.002 |
| Number of recorded artists | 49.235 | 49.278 | -0.008 |

### Uncertainty and hypothesis test

The mean paired difference was defined as

```math
\Delta=\frac{1}{m}\sum_{i=1}^{m}
\left(s_{i,\text{friend}}-s_{i,\text{matched non-friend}}\right).
```

Paired bootstrap resampling with 2,000 repetitions produced a descriptive 95% interval. The permutation test randomly reassigned whole taste profiles across all users 1,000 times while holding both pair lists fixed. A user kept the same reassigned profile in every pair within a shuffle, preserving the repeated-user structure of the network. With 1,000 permutations, the smallest reportable Monte Carlo p-value is $1/(1000+1)\approx0.000999$, reported as $p<0.001$.

## Results

| Taste representation | Friend mean | Matched non-friend mean | Difference | 95% bootstrap interval | Standardized effect | Permutation p-value |
|---|---:|---:|---:|---:|---:|---:|
| Tag-semantic, log weights (primary) | 0.682 | 0.502 | 0.180 | [0.175, 0.185] | 0.584 | <0.001 |
| Direct listening, log weights | 0.200 | 0.105 | 0.095 | [0.092, 0.098] | 0.538 | <0.001 |
| Direct listening, binary | 0.177 | 0.096 | 0.081 | [0.078, 0.084] | 0.519 | <0.001 |
| Direct listening, raw weights | 0.212 | 0.072 | 0.141 | [0.136, 0.145] | 0.539 | <0.001 |

Under the primary measure, friends' mean similarity was 0.682 compared with 0.502 for matched non-friends. The difference was 0.180, about 35.8% of the matched non-friend mean. Every robustness check produced a positive difference and a permutation p-value below 0.001.

![Estimated friendship-homophily effects](figures/homophily_effects.png)

**Figure 1.** Mean cosine-similarity differences between 12,717 friendship pairs and 12,717 degree- and activity-matched non-friend pairs. Error bars show descriptive paired bootstrap 95% intervals. The right column gives the one-sided global node-label permutation p-value for each profile. For all four profiles, zero of 1,000 shuffled gaps reached the observed gap, so the reported value is the Monte Carlo minimum of $1/1001\approx0.000999$.

![Tag-semantic similarity distributions](figures/semantic_similarity_distributions.png)

**Figure 2.** Distribution of cosine similarity for the log-weighted tag-semantic profiles of 12,717 unique friend pairs and 12,717 matched non-friend pairs. Dashed lines mark the observed group means.

![Permutation test for the log-weighted tag-semantic profiles](figures/semantic_permutation_test.png)

**Figure 3.** Each shuffle gives one mean similarity gap across the two sets of 12,717 pairs. The left panel zooms in on the 1,000 gaps obtained by reassigning profiles across users. The right panel shows the same draws alongside the observed gap of 0.180. Zero draws reached or exceeded it, giving a one-sided Monte Carlo $p=1/1001\approx0.000999$.

## Report-ready paragraph

We tested friendship–taste homophily by comparing all 12,717 unique friendship pairs with an equal number of non-friend pairs matched on friendship degree and total listening activity. We constructed TF–IDF artist-tag profiles, multiplied them by log-transformed listening weights, and calculated cosine similarity between the resulting user profiles. Friends had a mean similarity of 0.682, compared with 0.502 among matched non-friends, a difference of 0.180 (descriptive 95% bootstrap interval [0.175, 0.185]). The node-label permutation test yielded $p<0.001$. The pattern also held for log-weighted, binary, and raw user–artist listening vectors. The observational data leave open whether the association reflects social influence, selection into friendships based on pre-existing similarity, or both.

## Interpretation and limitations

- The result is associational, not causal. Cross-sectional data cannot separate **selection** (similar people become friends) from **influence** (friends' tastes converge).
- Matching reduces confounding by network degree and listening activity, but unobserved factors such as age, location, language, and platform behavior may affect both friendship and music taste.
- The dataset largely records each user's top 50 artists. A missing user–artist edge therefore should not be interpreted as proof that the user never listened to that artist.
- Tags are user-generated and may describe genre, mood, era, personal reactions, or listening context. The semantic measure is consequently a folksonomic measure of taste rather than an objective genre taxonomy.
- Artist-tag profiles use the full dataset, including tags supplied by users in the analysis. A leave-one-user-out construction would be a useful additional sensitivity analysis if time permits.
- Bootstrap intervals resample matched dyads and are descriptive; dyads share users and are not fully independent. The node-label permutation test is the primary inferential result because it preserves the network dyad structure.

## Short presentation script

> I asked whether Last.fm friends have more similar music taste than comparable non-friends. I combined log-transformed play counts with artist-tag profiles and measured cosine similarity. I matched each of the 12,717 friendships to a non-friend pair on friendship degree and listening activity. Average similarity was 0.682 for friends and 0.502 for matched non-friends, a gap of 0.180. The node-label permutation test gave a p-value below 0.001, and the gap stayed positive with three alternative listening profiles. The data show an association and leave open whether friends influence each other or people with similar tastes become friends.

## Reproducibility

Run from the repository root:

```bash
python3 -m pip install -r friendship_homophily/requirements.txt
python3 friendship_homophily/friendship_homophily.py
```

The script writes the [summary](tables/homophily_summary.csv), [matching balance](tables/homophily_matching_balance.csv), [profile counts](tables/homophily_profile_summary.csv), [pair-level similarities](tables/homophily_pair_similarities.csv), and the three figures above.
