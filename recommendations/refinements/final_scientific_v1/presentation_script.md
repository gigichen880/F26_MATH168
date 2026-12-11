# Artist recommendation: presentation script

**Target length:** 626 spoken words, approximately 4 minutes 10 seconds to 4 minutes 30 seconds at 140–150 words per minute, leaving time for brief figure transitions within five minutes. Stage directions and timing labels are not spoken. All test findings refer to frozen `run_v2`; the restart extension is explicitly validation-only.

## 0:00–0:35 — Research question

Our question is whether network structure and artist tags can recover a user's held-out listening history better than simply recommending globally popular artists. We also ask what that accuracy costs in catalog breadth and popularity concentration.

We use the Last.fm dataset, with about nineteen hundred users, seventeen thousand six hundred artists, and ninety-three thousand listening interactions. Listening counts are implicit positive feedback. An artist missing from a user's recorded history is not necessarily an artist they dislike.

## 0:35–1:25 — Mathematical methods

We compare four methods. Degree popularity counts an artist's distinct training listeners, while strength popularity adds raw listening counts.

Personalized PageRank takes random walks on a weighted user–artist bipartite graph. We use the logarithm of one plus the listening count as the symmetric edge weight. A walk restarts at the target user with probability r.

Because the graph alternates users and artists, unseen recommendations first arise through three-step paths: my artist, another listener, and that listener's artist. Longer odd-length paths add more distant evidence. We solve the full stationary equation exactly by reducing it to a positive definite user-space system.

Content recommendation instead represents artists with TF-IDF tag vectors and cosine similarity, then combines the top one hundred neighbors of each artist in the user's training history.

## 1:25–2:10 — Experimental validity

We evaluate eighteen hundred seventy-four users with at least ten artists, using the same approximately eighty-ten-ten partitions across all methods and five random seeds. Every recommendation excludes the user's training artists.

We build graphs, popularity statistics, and profiles from training data only. To control tag leakage, a tagging record is allowed only when that tagging user's corresponding listening interaction is in training.

The common candidate catalog has about fifty-nine hundred artists. Importantly, all original held-out targets remain in the denominators, including targets outside that catalog. We choose restart using validation NDCG at ten, and keep the original test experiment frozen.

## 2:10–3:00 — Primary findings

[Show Figure 1, then Figure 2.]

Personalized PageRank has the highest test NDCG at ten: about point one three five, compared with point zero eight four for content, point zero six two for degree popularity, and point zero five two for strength popularity.

PPR improves on degree in all five splits. Its average gain is about one hundred sixteen percent, and the paired user-cluster interval for the absolute difference runs from point zero six nine to point zero seven six. That interval accounts for repeated users across splits, but remains conditional on the fitted networks.

Content reaches twenty-nine percent of the common catalog, versus eight percent for PPR. Thus the most accurate method does not also provide the broadest coverage.

## 3:00–3:50 — Interpretation and supplementary finding

[Show Figures 3 and 4.]

PPR emphasizes local shared listening, but popular artists can still accumulate many paths through nearby users. Content scores tag similarity rather than listener count, so less-popular artists can rise when their representations match a user's history. Its mean recommended listener degree is seventy-three percent lower than PPR's, and it recovers more long-tail targets.

Expanding to the full catalog barely changes PPR accuracy. Content's coverage percentage falls because the denominator grows, even though its recommendation lists are identical.

Separately, additional restart values improve validation scores up to point nine, the largest value tested. This suggests stronger locality may help here, but it establishes neither a global optimum nor a test improvement. We did not replace the frozen primary result.

## 3:50–4:30 — Limitations and conclusion

Our histories are censored snapshots, mostly limited to fifty artists, and random splitting is not forecasting. The controlled common catalog contains only about seventy-six percent of test targets. Training-cold artists remain unrecoverable, and user-cluster intervals do not capture dependence between users sharing the same graph.

Our conclusion is that PPR best recovers the recorded held-out interactions under this protocol, while tag similarity provides a broader and less popularity-concentrated catalog. Both accuracy and exposure breadth matter, and these offline results do not establish causal benefit or future listening satisfaction.
