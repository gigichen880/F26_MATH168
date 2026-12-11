# Artist recommendation on the user–artist network

## Methods and mathematical formulation

We asked whether network and tag similarity recover held-out listening interactions more accurately than global artist popularity, and how accuracy relates to catalog breadth and popularity concentration. The HetRec 2011 Last.fm snapshot contains 1,892 users, 17,632 listening artists, and 92,834 weighted interactions. Listening records were treated as positive implicit feedback. For each of five random seeds, the 1,874 users with at least ten recorded artists received approximately 80% training, 10% validation, and 10% test partitions; all records from the other 18 users remained training background. These are random snapshot partitions, not chronological forecasts.

Two baselines ranked artists by training listener degree, $d_i=\sum_u\mathbf1[(u,i)\in E_{\mathrm{train}}]$, or raw listening strength, $s_i=\sum_{u:(u,i)\in E_{\mathrm{train}}}w_{ui}$. Personalized PageRank (PPR) used the undirected bipartite graph with symmetric edge weights $B_{ui}=\log(1+w_{ui})$. On the training-active graph, let $D_U,D_A$ contain user and artist strengths and define

$$
R=D_U^{-1}B,\qquad C=D_A^{-1}B^\top,\qquad
P=\begin{pmatrix}0&R\\C&0\end{pmatrix}.
$$

For restart $r$ and $a=1-r$, the stationary user and artist probability rows satisfy $h_u=r e_u^\top+a f_uC$ and $f_u=a h_uR$. Eliminating artists gives

$$
h_u=r e_u^\top(I-a^2RC)^{-1},\qquad f_u=a h_uR.
$$

This is an exact reduction of the bipartite stationary equation. With $Z=D_U^{-1/2}BD_A^{-1/2}$, $RC$ is similar to $ZZ^\top$, whose eigenvalues lie in $[0,1]$. Consequently $I-a^2ZZ^\top$ is positive definite and admits a Cholesky solution. Moreover,

$$
f_u=r\sum_{k\ge0}a^{2k+1}e_u^\top(RC)^kR.
$$

Removing already-seen artists eliminates the one-edge term; the first unseen-artist evidence comes from three-edge user–artist–user–artist paths. Longer odd-length paths incorporate more distant shared-listening structure.

The content model counted unique tagging users for each artist–tag pair, applied smooth TF-IDF and L2 normalization, and retained each artist's 100 largest positive cosine similarities. It ranked candidates by $f(u,j)=\sum_{i\in I_u^{\mathrm{train}}}q_{ui}S_{ij}$, where $q_{ui}=\log(1+w_{ui})/\sum_{l\in I_u^{\mathrm{train}}}\log(1+w_{ul})$. A tag assignment was usable only when its tagging user's corresponding artist interaction was in training, preventing direct disclosure through own held-out tags.

All methods shared users, splits, training-history exclusions, and candidate catalogs. The primary common catalog contained 5,864–5,946 training-active artists with usable controlled tags. **Every original held-out target remained in recall and NDCG denominators**, including targets outside this catalog, and every evaluated user was retained. Short lists were scored with missing slots as misses; no popularity fallback was used. PPR restart was chosen independently per split using validation NDCG@10 over $\{0.10,0.15,0.20,0.30\}$; all selected 0.30. Neither validation refitting nor test-based selection was performed.

## Frozen primary results

User-level metrics were macro-averaged, then summarized across the five splits. NDCG@10 was the primary endpoint; reported standard deviations describe split variability, not five independent populations.

| Model | Test NDCG@10, mean ± SD | Recall@10 | Catalog coverage@10 | Mean recommended degree | Long-tail share |
| --- | --- | --- | --- | --- | --- |
| Degree popularity | 0.0624 ± 0.0015 | 0.0700 | 0.44% | 353.1 | 0.00% |
| Strength popularity | 0.0521 ± 0.0044 | 0.0619 | 0.42% | 309.9 | 0.00% |
| PPR | **0.1351 ± 0.0035** | **0.1445** | 7.91% | 266.4 | 0.28% |
| TF-IDF content | 0.0835 ± 0.0024 | 0.0918 | **29.14%** | **71.9** | **19.03%** |

The long tail comprised positive-degree artists below the training active-artist 80th percentile, which was degree three in every split; ties at degree three belonged to the head. PPR exceeded degree in every split, with an absolute NDCG@10 difference of 0.07265 (116.4% relative). A pointwise paired user-cluster bootstrap interval was [0.06915, 0.07613]: each user's five paired differences were averaged before resampling users, preserving repeated-user dependence. These exploratory intervals condition on fitted graphs and omit between-user network dependence and refitting uncertainty.

Common-catalog membership covered 75.95% of test interactions, or 75.88% when eligibility was macro-averaged across users; ineligible targets were retained as misses. In the saved supplementary full-catalog evaluation, all 17,632 artist IDs were candidates, and PPR NDCG@10 was 0.13530 versus 0.13509 in the common catalog. Degree, strength, and content returned identical top-ten lists across catalogs. Content coverage nevertheless fell from 29.14% to 9.75% solely because the denominator expanded: it still recommended an average of 1,720 distinct artists per split. Full-catalog membership was 100%, but 12.43% of test interactions concerned artists without a training listener and were unrecoverable by these formulations.

## Interpretation and supplementary restart analysis

The results reveal a trade-off between personalized ranking and catalog breadth, rather than a universal accuracy–popularity law. Relative to degree popularity, PPR improved accuracy while reducing mean recommended listener degree by 24.5%. Relative to PPR, content reached 3.68 times as much of the common catalog and reduced mean recommendation degree by 73.0%, while recovering fewer targets overall. PPR combines weighted local shared-listening paths with broader diffusion; popular candidates can accumulate many local paths. TF-IDF scores tag overlap rather than listener count, enabling less-popular artists to rank highly when their sparse representations align with a user's training history. Content is nevertheless limited by incomplete tags, vocabulary quality, and positive-neighbor support; lower popularity does not establish better user utility.

**Separate exploratory validation analysis:** extending restart to 0.40–0.90 increased mean validation NDCG@10 from 0.13357 at 0.30 to 0.15059 at 0.90; each split's highest observed value was at 0.90. Higher restart attenuates longer paths and emphasizes local three-step evidence, consistent with this trend. This new boundary maximum is not a demonstrated global optimum. No new restart was evaluated on test targets, and all primary test results above remain the frozen 0.30 results.

These findings concern recovery of recorded positive interactions from censored, approximately top-50 histories. Missing interactions are not dislikes, contemporary tags do not establish temporal availability, and five random splits do not constitute independent external replications. The experiment supports a reproducible offline comparison of the specified methods, without causal claims about listening behavior or future recommendation benefit.
