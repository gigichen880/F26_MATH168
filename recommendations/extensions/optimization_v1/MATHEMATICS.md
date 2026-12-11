# Mathematical specification of the exploratory optimization

The prior experiment is unchanged. Every primary comparison uses the saved five training/validation/test partitions, original user population and relevance denominators, and common candidate catalogs. Selection is validation NDCG@10, then validation Recall@10, then the registered enumeration order (numerical equality tolerance 1e-12). All subsequent tests are exploratory.

## Common notation and admissible scores

Let B be the log-weighted training user–artist matrix, \(B_{ui}=\log(1+w_{ui})\), and let \(D_U,D_A\) contain its user and artist strengths. Set \(R=D_U^{-1}B\), \(C=D_A^{-1}B^\top\), and \(T=RC\). Nonempty rows of R and C sum to one; inverse strengths at isolated artists are zero. All training artists remain possible intermediate nodes.

For a user u, \(J_u\) is the declared catalog minus training artists. All finite positive scores on \(J_u\) are eligible. Rank descending, with original artist IDs ascending for exact ties. No popularity fallback is used.

For any source F, define

$$
\mathcal N_u(F)_j=
\frac{\mathbf1[j\in J_u]\max(F_{uj},0)}
{\sum_{i\in J_u}\max(F_{ui},0)}
$$

when the denominator is positive, and the zero row otherwise; nonfinite values are removed. Missing components receive zero weight and remaining positive weights are renormalized. Applying one final positive row scaling does not change any ranking, so validation searches may omit this final scalar while retaining the exact same empty-source behavior.

## A. Uniform random baseline

Let \(n_u=|J_u|\), \(m_u=|\mathcal T_u|\) be the number of original held-out targets, \(t_u=|\mathcal T_u\cap J_u|\), and \(k_u=\min(K,n_u)\). Uniform sampling without replacement gives

$$X_u\sim\operatorname{Hypergeometric}(n_u,t_u,k_u),\qquad
E[X_u]=k_ut_u/n_u.$$

For \(n_u>0\),

$$
E[P_u@K]=\frac{k_ut_u}{Kn_u},\quad
E[R_u@K]=\frac{k_ut_u}{m_un_u},\quad
E[HR_u@K]=1-\frac{\binom{n_u-t_u}{k_u}}{\binom{n_u}{k_u}}.
$$

Let \(d_j=1/\log_2(j+1)\) and \(I_u=\sum_{j=1}^{\min(K,m_u)}d_j\). Each sampled position has relevance probability \(p_u=t_u/n_u\), hence

$$
E[NDCG_u@K]=
\frac{p_u\sum_{j=1}^{k_u}d_j}{I_u}.
$$

An empty candidate set returns an empty list and zero accuracy. An empty relevance set gives zero recall, hit rate and NDCG, following the existing generic metric implementation. All actual evaluated users have nonempty targets. Short-list precision always divides by K.

Useful Monte Carlo variance checks are

$$
\operatorname{Var}(X_u)=k_up_u(1-p_u)\frac{n_u-k_u}{n_u-1},
$$
$$
\operatorname{Var}(DCG_u)=p_u(1-p_u)
\left[\sum_{j=1}^{k_u}d_j^2-
\frac{(\sum_{j=1}^{k_u}d_j)^2-\sum_{j=1}^{k_u}d_j^2}{n_u-1}\right].
$$

For n=1 use zero sampling variance. Divide by \(K^2,m_u^2,I_u^2\) for precision, recall and NDCG variances. Hit-rate variance is q(1−q), where q is its exact expectation. For independent user sampling, the variance of an R-repetition macro mean is \(\sum_u\operatorname{Var}(M_u)/(N^2R)\).

Use 100 independent reproducible seed streams per split. One length-20 random ranking per user/repetition supplies prefixes for K=5,10,20. Reuse these exact rankings for validation/test scoring without using outcomes to draw them. Separate across-repetition Monte Carlo variation from across-split SD.

## B. Eligibility, positive-support and ranking ceilings

The candidate-constrained ideal is

$$
R^{cand}_u@K=\frac{\min(K,t_u)}{m_u},\qquad
NDCG^{cand}_u@K=
\frac{\sum_{j=1}^{\min(K,t_u)}d_j}{I_u}.
$$

Let \(s_u=|\{i\in\mathcal T_u\cap J_u:F_{ui}>0\}|\). Replace \(t_u\) with \(s_u\) for the model-specific positive-support ceiling.

For supported target j, its exact deterministic rank is

$$
\operatorname{rank}_u(j)=
1+\sum_{i\in J_u}\mathbf1[F_{ui}>F_{uj}]
+\sum_{i\in J_u}\mathbf1[F_{ui}=F_{uj},\ \mathrm{ID}(i)<\mathrm{ID}(j)].
$$

Each target falls into exactly one of: ineligible, eligible with no positive score, supported below K, or recovered in Top-K. Average each user's fractions before averaging users so recovered fraction equals macro Recall@K. Pooled target fractions are a different denominator and are labeled separately.

Union oracles use targets in the union of the three component Top-L lists, L=20,50,100, and retain the final budget K in the oracle formula. They use held-out labels and are **not deployable recommender performance**.

## C1. Stable exact PPR at high restart

With \(a=1-r\), exact artist probabilities are

$$f_u=ra\,e_u^\top(I-a^2T)^{-1}R.$$

The resolvent identity yields

$$
f_u=raR_u+ra^3e_u^\top T(I-a^2T)^{-1}R.
$$

For unseen destinations \(R_{uj}=0\). Thus rank with the exact scaled scores

$$
G_u(r)=e_u^\top T(I-a^2T)^{-1}R
$$

instead of subtracting a large direct term from small artist probabilities. This scaling does not change unseen rankings.

Let \(Z=D_U^{-1/2}BD_A^{-1/2}\), \(S=ZZ^\top\). Because \(T=D_U^{-1/2}SD_U^{1/2}\),

$$
G(r)=D_U^{-1/2}(I-a^2S)^{-1}S D_U^{1/2}R.
$$

Solve \((I-a^2S)X=S\) by the original symmetric Cholesky formulation. The matrix is positive definite with eigenvalues in \([r(2-r),1]\). No walk truncation is introduced.

$$
G(r)=TR+a^2T^2R+a^4T^3R+\cdots
\longrightarrow TR=RCR\quad(r\to1^-).
$$

Before filtering, nonnegative row-mass difference from TR is \(a^2/(1-a^2)\); restriction to eligible destinations cannot increase its L1 norm. The operational grid ends at 0.99, not 1. At r=1 the unscaled artist probabilities are zero.

## C2. Finite-order local diffusion

Raw path matrices \(Q_3=TR,\ Q_5=T^2R,\ Q_7=T^3R\) represent three-, five- and seven-edge walks. The **implemented** comparable-mass mixture is

$$F^{local}=\theta_1\mathcal N(Q_3)+
\theta_2\mathcal N(Q_5)+\theta_3\mathcal N(Q_7),
\qquad \theta\in\mathcal W_{66}.$$

The 0.1-step simplex has 66 points. The pure-three-step boundary exactly retains M5. This eligible-normalized mixture differs from assigning the same raw coefficients before candidate filtering when retained path masses differ; that choice is explicit.

## C3. Weighted HeatS–ProbS adaptation

Define \(L=B^\top D_U^{-1}B=L^\top\) and, under **row-vector propagation**,

$$
H_\lambda=D_A^{-\lambda}L D_A^{-(1-\lambda)},\qquad
F_\lambda=RH_\lambda.
$$

Do not construct a dense artist-squared matrix; evaluate the factored product

$$
F_\lambda=
(RD_A^{-\lambda}B^\top)R D_A^{-(1-\lambda)}.
$$

At the boundaries

$$F_1=RD_A^{-1}B^\top D_U^{-1}B=RCR,\qquad H_0=H_1^\top.$$

H1 is row-stochastic on active artists; H0 is column-stochastic. Intermediate H need not preserve row mass, making eligible normalization explicit.

$$
(H_\lambda)_{ij}=
\frac{L_{ij}}{b_i^\lambda b_j^{1-\lambda}}.
$$

Reducing lambda increases the relative destination-strength penalty, but also changes source normalization. It is not merely an independent candidate-popularity correction.

All diagonal factors are strictly positive on active artists. Consequently every lambda in this family has the **same positive-score support as RCR** (before and after identical candidate filtering). Its accuracy changes therefore come from reordering supported candidates, not from creating new information or changing eligibility. Catalog exposure can nevertheless change because different supported artists enter Top-K.

All active H are similar to the symmetric positive-semidefinite matrix

$$
A= D_A^{-1/2}L D_A^{-1/2}=Z^\top Z,\qquad
H_\lambda=D_A^{1/2-\lambda} A D_A^{\lambda-1/2}.
$$

The midpoint is symmetric. This connects the degree-sensitive family to normalized network spectra. Use lambda=0,0.1,...,1 and zero inverse strengths at isolates.

This is a **weighted log-count adaptation** of Zhou et al. (2010), DOI [10.1073/pnas.1000488107](https://doi.org/10.1073/pnas.1000488107), not a claim of reproducing their original binary-data experiment. Transposing conventions reverses the apparent normalization orientation, so the row-vector identity above is explicitly verified.

## D. Global hybrid calibration and semantic alternatives

Original channels are \(F_C=RCR,\ F_F=P_FR,\ F_S=RP_{AT}P_{TA}\), with unchanged controlled TF-IDF features.

For p>0, component calibration is

$$
\widehat F^{(p)}_{c,uj}=
\frac{(\widehat F_{c,uj})^p}{\sum_{i\in J_u}(\widehat F_{c,ui})^p}.
$$

It preserves zero support and each component's own ranking. It can change **fusion** rankings by changing concentration; it cannot alone recover a zero-score target. Use one shared p from 0.5,0.75,1,1.5,2.

Reciprocal-rank fusion is

$$
F^{RRF}_{uj}=\sum_c\frac{w_c}{q+\operatorname{rank}_c(u,j)}
\mathbf1[F_{c,uj}>0].
$$

Here q=5,10,20,60 (called c in the request; renamed q to avoid a component-index collision). No additional component L1 normalization is imposed on reciprocal-rank contributions; a final row scaling is ranking-invariant.

Cosine uses the original L2 TF-IDF V, similarities \(S=VV^\top\), positive top-neighbor truncation \(\widetilde S_K\), and \(F^{cos}=R\widetilde S_K\), K=50,100,200,500. Counts/features/leakage policy are unchanged. The 50/100/200 cases use frozen cosine values; 500 uses the same feature representation.

The semantic candidate is

$$
F^{sem}(\eta)=
\eta\mathcal N(RP_{AT}P_{TA})+
(1-\eta)\mathcal N(R\widetilde S_{K^*}),
\quad\eta=0,0.1,\ldots,1.
$$

First choose the cosine neighbor count on validation, then eta. The global heterogeneous mixture chooses 66 simplex weights, with zero boundaries permitted. Individual replacements and cumulative stages are separately saved.

To bound complexity, choose score-power versus RRF formulation on original channels, then transfer that formulation to upgraded channels while reselecting only simplex weights. This is staged optimization, not an exhaustive joint optimum.

## E. Reliability-weighted social structure

Using training-only log vectors,

$$
\rho_{uv}=\frac{B_uB_v^\top}{\|B_u\|_2\|B_v\|_2},\quad
G'_{uv}=G_{uv}(10^{-3}+\rho_{uv})^\delta,\quad
a_v=\frac{n_v}{n_v+\tau}.
$$

Use delta=0,0.5,1,2 and tau=0,10, where \(n_v\) is the number of **training** artists. Tau=0 means no shrinkage. Form \(G''_{uv}=G'_{uv}a_v\), row-normalize to \(P_F^*\), then score \(P_F^*R\).

No unobserved friendship is added. Receiver-specific evidence factors can make weights asymmetric even when the binary topology is undirected. Delta=tau=0 reproduces the original social transition exactly.

## F. Spectral recommendation

For normalized Z, choose truncated SVD \(Z_d=U_d\Sigma_dV_d^\top\), d=8,16,32,64,128. Unscale:

$$
F^{spec,norm}
=D_U^{1/2}U_d\Sigma_dV_d^\top D_A^{1/2}
=D_U^{1/2}U_dU_d^\top D_U^{-1/2}B.
$$

The implementation obtains U from the top eigenvectors of \(ZZ^\top\), algebraically equivalent to its left singular vectors. Direct log-matrix truncation is

$$F^{spec,log}=U_d^{(B)}(U_d^{(B)})^\top B.$$

Filter and clip negative reconstructed scores to zero, then eligible-normalize. Choose formulation and dimension using validation only. A final bounded late blend \((1-\omega)\widehat F^{hyb}+\omega\widehat F^{spec}\), omega=0,0.1,...,0.5, tests complementary information without multiplying all parameter grids.

## G. Catalog expansion and robustness

Separately evaluate common, training-active, and full-original catalogs. Transfer common-validation-selected parameters and weights; recompute candidate normalization and ranks, but do not tune on expanded-catalog test results. All original test targets remain in denominators. Full-original candidate oracles can include cold targets even though these training-linked operators have zero cold support.

Training preference concentration is \(HHI_u=\sum_iR_{ui}^2\); use within-split training tertiles. These groups and friend-degree groups are descriptive, not causal interventions.

Conditional validation user-fold checks choose a configuration on four user folds and score the fifth using saved validation metrics, holding upstream staged representations fixed. This probes within-family selection stability. It is **not full nested pipeline refitting**, does not eliminate graph dependence, and is not independent external validation.

Paired bootstrap averages five differences within each user, resamples N user clusters 5,000 times and reports percentile intervals. Shared bootstrap draws permit simultaneous computation of many paired contrasts, but intervals remain pointwise, conditional and exploratory, without multiplicity adjustment.
