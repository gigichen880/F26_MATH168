# Preliminary Analysis

We loaded the six HetRec 2011 Last.fm data tables and computed descriptive statistics for the listening, friendship, and tagging networks. The analysis is reproducible by running:

```bash
Rscript scripts/preliminary_eda.R
```

## Data validation and overview

The data contain 1,892 users, 17,632 artists, 92,834 user-artist listening relationships, 12,717 unique undirected friendships, and 186,479 tag assignments. The listening relationships contain 69,183,975 total recorded plays. All 1,892 users occur in both the listening and friendship data. The friendship file has no self-loops, and its 25,434 directed rows form reciprocal pairs that collapse to 12,717 undirected edges.

| Quantity | Value |
|---|---:|
| Users | 1,892 |
| Artists | 17,632 |
| Available tags | 11,946 |
| User-artist interactions | 92,834 |
| Total recorded plays | 69,183,975 |
| Unique undirected friendships | 12,717 |
| Tag assignments | 186,479 |
| Artists receiving tags | 12,523 |
| Tags used | 9,749 |

The complete machine-readable summary is in [dataset_summary.csv](tables/dataset_summary.csv), and distribution summaries are in [descriptive_statistics.csv](tables/descriptive_statistics.csv).

## Friendship degree distribution

The mean friendship degree is 13.44, while the median is only 6 and the maximum is 119. The difference between the mean and median and the long right tail show that a relatively small number of users have many more friends than a typical user. Therefore, random non-friends may differ systematically from friend pairs in degree. The later homophily analysis should match or adjust comparison pairs for friendship degree.

![Friendship degree distribution](figures/01_degree_distribution.png)

The friendship network is sparse: only about 0.711% of all possible user-user edges are present. It is mildly degree-assortative, with a degree assortativity coefficient of 0.111, meaning that users with many friends have a weak tendency to connect to other relatively well-connected users.

## Listening-weight distribution

The weights on the 92,834 user-artist edges are strongly right-skewed. The median edge represents 260 plays, the mean is 745.24, and the maximum is 352,698. Raw weights would therefore allow a small number of exceptionally large counts to dominate cosine similarities and weighted network projections. We plan to use $\log(1+\text{weight})$ as the primary transformation and compare it with binary and raw-weight alternatives in a sensitivity analysis.

![User-artist listening-weight distribution](figures/02_listening_weight_distribution.png)

Listening intensity also varies widely at the user level. The median user has 21,573 total recorded plays, compared with a mean of 36,566.58 and a maximum of 480,039.

![Total listening activity per user](figures/05b_total_plays_per_user.png)

## Connected components and network structure

The friendship network contains 20 connected components. The largest contains 1,843 users, or 97.4% of the sample. The remaining 49 users form one component of size 7, one of size 4, four of size 3, and thirteen of size 2. Because nearly all users belong to one giant component, analyses based on paths or diffusion can focus on the giant component while reporting how excluded users are handled.

![Connected-component sizes](figures/03_connected_components.png)

The network contains 19,690 triangles. Its global transitivity is 0.134, and the mean local clustering coefficient among users with degree at least two is 0.209. These values indicate a meaningful amount of local friend-of-a-friend clustering, although formal comparison with an appropriate random-network null model remains future work.

## Whole-network visualization

The complete network visualization includes all 1,892 users and all 12,717 unique undirected friendships. Node size represents degree. Teal nodes belong to the giant component, while orange nodes belong to the other 19 components. The visualization uses a deterministic component-aware radial layout and is intended to show connectivity and component structure rather than exact community membership.

![Complete friendship network](figures/04_whole_friendship_network.png)

The full graph is visually dense, so subsequent result figures should use distributions, community summaries, or carefully selected subnetworks rather than relying on the whole-network view alone.

## Additional listening and artist statistics

Users have a median of 50 recorded artists and a mean of 49.07. Most users have exactly 50 artists because this dataset records a limited set of each user's top artists. This truncation is important: absence of an artist from a user's record does not necessarily mean that the user never listened to that artist.

![Recorded artists per user](figures/05a_artists_per_user.png)

Artist popularity is even more uneven. The median artist has only one observed listener, the mean is 5.27, and the most widely observed artist has 611 listeners. Lady Gaga, Britney Spears, Rihanna, The Beatles, and Katy Perry have the largest listener counts in this sample. The long tail means that artist-similarity networks will require a minimum-listener filter and that recommendation accuracy should be considered alongside catalog coverage or novelty.

![Artist popularity distribution](figures/06_artist_popularity.png)

The most-listened artist table is available in [top_artists_by_listeners.csv](tables/top_artists_by_listeners.csv).

## Tagging activity

The tag data include all 1,892 users, 12,523 artists, and 9,749 distinct tags used at least once. Tagging is highly concentrated: the median user made 20 assignments, the mean is 98.56, and the maximum is 2,609. Among tagged artists, the median artist received 6 assignments and 5 distinct tags, while the maxima are 931 assignments and 329 distinct tags. The most frequently assigned tags include `rock`, `pop`, `alternative`, `electronic`, and `indie`.

![Tagging-activity distributions](figures/07_tagging_activity.png)

These long-tailed distributions motivate minimum-frequency filtering and TF-IDF weighting when constructing artist-tag profiles. The most frequent tags are listed in [top_tags_by_assignments.csv](tables/top_tags_by_assignments.csv).

## Preliminary conclusions and implications

The EDA supports several decisions for the next analysis stage:

1. Collapse reciprocal friendship records into unique undirected edges.
2. Use sparse matrices because the user-artist network is sparse and artist popularity is strongly long-tailed.
3. Transform listening counts with $\log(1+\text{weight})$, then test binary and raw-weight alternatives.
4. Match non-friend pairs on friendship degree and listening activity before testing taste homophily.
5. Apply documented minimum-listener and minimum-tag-frequency filters before constructing artist networks.
6. Treat missing user-artist edges cautiously because the data largely contain each user's top 50 artists.
7. Interpret friendship-taste similarity as association rather than evidence that friendship causes similar taste.

The next preliminary step is to build normalized user listening vectors and compare cosine similarity for friend pairs, random non-friend pairs, and degree/activity-matched non-friend pairs. Community- and tag-based taste profiles can then be substituted into the same comparison framework.
