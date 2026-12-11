# Heterogeneous meta-path recommendation: mathematical specification

All new results are exploratory extensions of the frozen `run_v2` experiment. The same users, training graphs, conservative tags, candidate catalogs, relevance sets, and missing-slot metric denominators are retained. M3 is the **original restart-0.30 PPR**; the previous validation-only high-restart sweep is not substituted for it.

## Typed relations and transition probabilities

There are users $U$, artists $A$, and tags $T$. Let $B_{ui}=\log(1+w_{ui})$ for saved training listening edges and zero otherwise. With row strengths on the relevant relation,

$$R=D_U^{-1}B,\qquad C=D_A^{-1}B^\top.$$

Every nonempty row is normalized to sum to one; an empty row remains zero. The graph paths are allowed to traverse **all** saved training artists, including artists outside the common recommendation catalog. Only final destinations are restricted.

The observed friendship table has reciprocal entries. It is converted into the binary undirected matrix $G$ by deduplicating each directed entry and taking $G\lor G^\top$. Because reciprocity holds in these data, this does not add an unobserved relationship. Define

$$P_F=D_F^{-1}G.$$

For a user without friends, the corresponding row is zero; no edge or popularity preference is fabricated. Friendship timestamps are unavailable, so the analysis assumes the observed social snapshot could have been supplied with training data. That is a side-information assumption, not verified chronological precedence.

Start semantic weights with $c_{it}$, the number of **unique tagging users** on artist–tag pair $(i,t)$ whose exact user–artist listening pair is in training. Every own-held-out tagging record and every tag-only relationship is excluded under the inherited conservative policy. Smooth IDF uses the saved usable training artist documents:

$$\operatorname{idf}_t=1+\log\frac{1+N}{1+\operatorname{df}_t},\qquad
V_{it}=\frac{c_{it}\operatorname{idf}_t}{\sqrt{\sum_s(c_{is}\operatorname{idf}_s)^2}}.$$

Zero-feature artists receive a zero row. The **nonnegative L2-normalized TF-IDF matrix $V$** is the primary symmetric artist–tag edge-weight matrix, exactly reusing the frozen feature representation. This explicit choice matters: scaling an artist's edge row would cancel in its artist-to-tag transition but would generally change the reverse tag-to-artist transition. Define

$$P_{AT}=D_{AT}^{-1}V,\qquad P_{TA}=D_{TA}^{-1}V^\top.$$

Here $D_{AT}$ contains artist row strengths of $V$, while $D_{TA}$ contains tag column strengths of $V$. Every nonempty transition row sums to one, and unused tags or untagged artists stay zero. No global artist-similarity matrix is needed.

## Independent meta-path scores

For a source user, multiplying transition probabilities sums the probabilities of all paths having the specified node types:

$$\boxed{F_1=RCR}\quad(U\to A\to U\to A),$$
$$\boxed{F_2=P_FR}\quad(U\to U\to A),$$
$$\boxed{F_3=RP_{AT}P_{TA}}\quad(U\to A\to T\to A).$$

For example,

$$F_{1,uj}=\sum_i\sum_v
\frac{B_{ui}}{\sum_l B_{ul}}
\frac{B_{vi}}{\sum_z B_{zi}}
\frac{B_{vj}}{\sum_l B_{vl}},$$

which follows shared training artists to other listeners and then their artists. The middle normalization discounts mass through widely listened-to intermediate artists; candidates can still benefit from many converging local paths. This is a probability product, not an unweighted path count.

For the social path,

$$F_{2,uj}=\frac{1}{d_F(u)}\sum_{v:G_{uv}=1}R_{vj}$$

when $d_F(u)>0$. Every actual friend receives the same initial transition probability; each friend's artist weights then follow their normalized log counts. Zero-friend users have $F_{2,u}=0$. All friends' **training** histories are used, including training-only background users; held-out edges are never used.

For the semantic path,

$$F_{3,uj}=\sum_i R_{ui}\sum_t
\frac{V_{it}}{\sum_sV_{is}}
\frac{V_{jt}}{\sum_lV_{lt}}.$$

Semantic mass can be lost when the user's training artist has no tag representation. The output may also lose mass when restricting candidates or removing seen artists. This is handled explicitly before mixtures, rather than interpreted as poor probability conservation of the nonempty transition rows.

## Relation to full PPR and cosine similarity

With continuation $a=1-r$, full bipartite PPR artist probabilities have the exact path expansion

$$f_u=r\sum_{k\ge0}a^{2k+1}e_u^\top(RC)^kR.$$

The one-step term ranks only seen training artists and is removed. M5 retains the first potentially useful, three-step term $RCR$, while full PPR also uses five-, seven-, and longer-step terms. For unseen artists reachable in three steps, the high-restart limiting ranking approaches $RCR$ after ignoring the shared factor $r(1-r)^3$. This motivates M5 but does not guarantee that it beats PPR on new data. The earlier validation trend supports a hypothesis of useful locality, not a confirmatory test result for this extension.

For L2-normalized vectors, cosine similarity is

$$S_{ij}=\sum_tV_{it}V_{jt}.$$

The old content model keeps each source artist's top 100 positive $S_{ij}$ values and aggregates with the user's $R$ row. Semantic diffusion instead uses

$$K_{ij}=(P_{AT}P_{TA})_{ij}
=\frac{1}{\sum_tV_{it}}\sum_t\frac{V_{it}V_{jt}}{\sum_lV_{lt}}.$$

This kernel divides by the source artist's total tag strength and each tag's total incident strength. Cosine is symmetric before truncation; this diffusion kernel is generally asymmetric. If $V$ were normalized differently by artist, the reverse transition and thus $K$ would change. M7 uses the complete nonzero tag relation, whereas M4 retains a top-100 neighborhood. Therefore M7–M4 is a comparison of these full formulations, not an isolated test of one normalization constant or of truncation alone. IDF already downweights widespread tags in $V$; the reverse transition adds a further tag-strength normalization. Neither construction guarantees semantic accuracy or freedom from popularity bias.

## Eligible-score normalization and global hybrid

For user $u$, let $J_u$ be the saved common candidate catalog minus their saved training artists. Remove nonfinite and nonpositive scores. For component $c$ define

$$z_{cu}=\sum_{j\in J_u}\max(F_{c,uj},0),\qquad
\widehat F_{c,uj}=\begin{cases}
F_{c,uj}/z_{cu},&j\in J_u,\ F_{c,uj}>0,\ z_{cu}>0,\\
0,&\text{otherwise}.
\end{cases}$$

Each available component sums to one **over eligible unseen destinations**. Let $a_{cu}=\mathbf1[z_{cu}>0]$. Given simplex weights $w=(\alpha,\beta,\gamma)$, use

$$\widetilde w_{cu}=\frac{w_ca_{cu}}{\sum_lw_la_{lu}},\qquad
F^{\mathrm{hybrid}}_{uj}=\sum_c\widetilde w_{cu}\widehat F_{c,uj}$$

if the denominator is positive. If no **positively weighted** component is available, return an empty list, even if a zero-weight source happens to be available. The score row otherwise sums to one. This is missing-component weight redistribution, not a popularity fallback.

Search all 66 nonnegative integer triples $(a,b,c)$ with $a+b+c=10$, using $w=(a,b,c)/10$. Independently per split, maximize **validation macro NDCG@10**; exact ties prefer larger collaborative weight, then larger social weight, then larger semantic weight. Pairwise ablations use the corresponding 11-point edges of the same simplex. Boundary optima, including zero weights, are allowed. Restricting an ablation means a source is excluded from its mixture, not that its relation is deleted from unrelated components' path definitions.

## Interpretable adaptive weights

M9 uses the same 66 choices independently within fixed observed friendship-degree groups: zero, 1–5, 6–15, and 16+. These thresholds are specified before test scoring. Each group's chosen weights maximize its own validation-user mean NDCG@10. An empty validation group inherits the globally selected weights and the event is recorded; it supplies no empirical estimate of group-specific performance. The same availability redistribution is applied within each user.

This gate is a simple piecewise-constant function of an observable network feature, not a test-outcome predictor. It can overfit small validation strata, so it must be compared with M8 rather than presumed superior. Group-specific winners on **test** data are analyzed descriptively and are never used to train the gate.

## Evaluation and uncertainty

Only unseen common-catalog artists with positive scores can be recommended. Every evaluated user and every original held-out target remains in the accuracy denominator. Short-list slots are misses. Precision divides by K; recall divides by all original targets; NDCG uses ideal length $\min(K,|T_u|)$ even when some targets are ineligible. Catalog coverage is the within-split union of recommendations divided by that split's frozen common catalog. Popularity and long-tail shares are macro means over returned lists, with empty-list frequency reported separately. The head threshold is the frozen training-degree 80th percentile, including ties; degree-zero targets remain separate.

Inter-user diversity is the exact mean of $1-|L_u\cap L_v|/|L_u\cup L_v|$ across **all unordered evaluated-user pairs**. Two empty lists have distance zero; one empty and one nonempty list have distance one. Every user remains in this average. This measures differences in exposure across users, not preference correctness or within-list musical variety.

Paired bootstrap intervals first average each user's five model differences, then resample users as clusters. They preserve repeated-user dependence but are pointwise, conditional on fitted networks, and omit refitting uncertainty and graph dependence between users. Because the original test results were already examined, all new test comparisons are exploratory rather than independent confirmatory evidence. Network-path equations, observed results, and causal/speculative interpretations must remain distinct.

Conceptual context: [Sun et al. (2011), PathSim](https://web.cs.ucla.edu/~yzsun/papers/vldb11_topKSim.pdf) formalizes typed meta-path semantics in heterogeneous networks. The present models are the specified transition-probability products, **not** the PathSim similarity measure, embeddings, or a claimed reproduction of that paper's algorithm.
