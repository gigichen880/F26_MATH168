# Exact bipartite personalized PageRank: derivation and interpretation

This derivation explains the log-weighted method already used in the **frozen primary `run_v2`**. The additional restart experiment changes only the restart value on the existing training graphs and evaluates validation targets only. It does not define a new recommender or replace any primary test result.

## 1. Graph and conventions

Let there be $m$ users and $n$ **training-active** artists. Define the rectangular weighted adjacency matrix

$$
B_{ui}=\begin{cases}\log(1+w_{ui}),&(u,i)\in E_{\mathrm{train}},\\0,&\text{otherwise}.\end{cases}
$$

The undirected graph assigns this same weight in both directions. Put

$$
d^U=B\mathbf1_n,\qquad d^A=B^\top\mathbf1_m,
\qquad D_U=\operatorname{diag}(d^U),\quad D_A=\operatorname{diag}(d^A).
$$

These are **log-weighted strengths**, not the unweighted listener degrees used for the degree baseline and popularity reporting. Every user in the saved training graph has a training edge. We restrict the derivation to positive-strength artists so the inverses of $D_U,D_A$ exist. Training-cold artists in the full candidate catalog are unreachable from a user and have zero PPR mass; their formal inclusion does not create a path or make a target recoverable. Disconnected active components do not invalidate the solver.

Use row-stochastic transition matrices and row probability vectors throughout:

$$
R=D_U^{-1}B\in\mathbb R^{m\times n},\qquad
C=D_A^{-1}B^\top\in\mathbb R^{n\times m},\qquad
P=\begin{pmatrix}0&R\\C&0\end{pmatrix}.
$$

$R$ moves from user to artist; $C$ returns from artist to user. Thus $R\mathbf1_n=\mathbf1_m$ and $C\mathbf1_m=\mathbf1_n$. If column probabilities are used instead, the stationary equation uses $P^\top$, exactly as in the original task. Keeping these conventions explicit avoids a transpose error.

## 2. Eliminate the artist block

Write restart probability as $r\in(0,1)$ and continuation probability as $a=1-r$. For source user $u$, split the stationary row vector into user and artist parts, $(h_u,f_u)$. Personalization is concentrated at $u$:

$$
(h_u,f_u)=a(h_u,f_u)P+r(e_u^\top,0).
$$

Block multiplication gives

$$
h_u=r e_u^\top+a f_uC,\qquad f_u=a h_uR.
$$

Substitution yields the **exact reduced user-space system**

$$
h_u(I_m-a^2RC)=r e_u^\top,
\qquad
h_u=r e_u^\top(I_m-a^2RC)^{-1},\qquad f_u=a h_uR.
$$

The two-step user transition $T=RC$ already contains all user–artist–user paths, with their original transition weights. This is a reduction of the original stationary equations, not an unweighted projection, sampled neighborhood, or walk-length approximation. All training artists, including artists without tag features, contribute to it. Candidate filtering is applied only when ranking $f_u$.

## 3. Transform the nonsymmetric system into a symmetric one

Although $T$ is stochastic, it is generally nonsymmetric. Define the normalized rectangular matrix and its user Gram matrix:

$$
Z=D_U^{-1/2}BD_A^{-1/2},\qquad M=ZZ^\top.
$$

Direct multiplication proves

$$
T=D_U^{-1}BD_A^{-1}B^\top
  =D_U^{-1/2}MD_U^{1/2}.
$$

Therefore $T$ is **similar** to the symmetric positive semidefinite matrix $M$. With

$$
A_r=I_m-a^2M,
$$

we have

$$
I_m-a^2T=D_U^{-1/2}A_rD_U^{1/2},\qquad
(I_m-a^2T)^{-1}=D_U^{-1/2}A_r^{-1}D_U^{1/2}.
$$

Stacking all source-user probability rows gives

$$
\boxed{H=rD_U^{-1/2}A_r^{-1}D_U^{1/2}},\qquad
\boxed{F=aHR}.
$$

The source-user diagonal scaling and destination-user diagonal scaling are different; omitting either generally changes the personalization probabilities. The rows of $H$ contain stationary mass on users, and the corresponding rows of $F$ contain mass on artists. They are not separately normalized to sum to one.

## 4. Why the matrix is positive definite

Since $M=ZZ^\top$, $x^\top Mx=\|Z^\top x\|_2^2\ge0$. Also $T$ is stochastic, so its eigenvalues have absolute value at most one. Similarity transfers those eigenvalues to $M$, whose eigenvalues are real and nonnegative. Consequently

$$
0\le\lambda_j(M)\le1,
\qquad
1-a^2\le\lambda_j(A_r)\le1.
$$

For every nonzero real vector $x$,

$$
x^\top A_rx\ge(1-a^2)\|x\|_2^2
=r(2-r)\|x\|_2^2>0.
$$

Hence $A_r$ is symmetric positive definite for **every** restart considered, regardless of whether the training graph is connected. It has a unique solution and a Cholesky factorization. The spectral condition number satisfies $\kappa_2(A_r)\le1/[r(2-r)]$: the bound is about 5.26 at $r=0.10$ and 1.01 at $r=0.90$. Larger restart therefore does not make this reduced linear system ill-conditioned. It does reduce total artist mass, which is a separate issue.

## 5. Cholesky solution and reconstruction

Factor once per restart:

$$
A_r=LL^\top.
$$

For one source user, solve the two triangular systems

$$
Lt=e_u,\qquad L^\top z=t,
$$

so $z=A_r^{-1}e_u$. Symmetry gives the desired user row and artist row as

$$
h_u=\frac{r}{\sqrt{d^U_u}}z^\top D_U^{1/2},\qquad f_u=a h_uR.
$$

Multiple right-hand sides reuse the same factorization. The existing implementation solves $A_rX=I_m$ using Cholesky, obtaining all source-user rows together, then scores artists in batches with sparse $R$. Thus it does materialize the small user-space inverse-equivalent solution, but never needs a dense artist-by-artist matrix. The reduction preserves the entire weighted bipartite graph and all evaluation users.

After reconstructing probabilities, the code checks the full stationary residual, nonnegativity, transition sums, and total mass. It also enforces exact zero outside the source user's connected component to remove floating-point dust. Independent NetworkX comparisons use `alpha = 1-r` and the same personalization. These numerical checks support implementation correctness; they are separate from statistical evidence about recommendation accuracy.

For a useful normalization check, let $s_h=h_u\mathbf1$ and $s_f=f_u\mathbf1$. The block equations imply $s_f=a s_h$ and $s_h=r+a s_f$, hence

$$
s_h=\frac1{2-r},\qquad s_f=\frac{1-r}{2-r},\qquad s_h+s_f=1.
$$

Filtering seen artists makes the sum of **eligible recommendation scores** smaller still. It must not be mistaken for a failure of full stationary mass conservation.

## 6. Odd-length paths explain personalization

Because $\rho(a^2T)=a^2<1$, the Neumann series converges:

$$
f_u=r a\sum_{k=0}^{\infty}a^{2k}e_u^\top(RC)^kR.
$$

The $k=0$ term represents one-edge paths from $u$ to artists already in the training history. These artists are excluded. The $k=1$ term represents three-edge paths

$$
u\longrightarrow i\longrightarrow v\longrightarrow j,
$$

where user $v$ shares a training artist $i$ with $u$ and listens to candidate $j$. Its candidate score contribution is

$$
(e_u^\top RCR)_j
=\sum_i\sum_v
\frac{B_{ui}}{d^U_u}
\frac{B_{vi}}{d^A_i}
\frac{B_{vj}}{d^U_v}.
$$

This formula shows exactly how shared listening is weighted. A very widely connected intermediate artist divides its incoming mass among many listeners; a user divides outgoing mass across their weighted history. A popular candidate can nevertheless receive contributions through many local listeners. Thus PPR is personalized but is not popularity-free. Terms with $k=2,3,\ldots$ add five-, seven-, and longer-edge paths, each attenuated by another $a^2$.

Increasing $r$ reduces the contribution of longer paths relative to three-step paths. In the limit $r\to1^-$, for an unseen candidate with a three-step path,

$$
\frac{f_{uj}}{r(1-r)^3}\longrightarrow(e_u^\top RCR)_j.
$$

The common multiplicative factor does not alter the ranking. This explains how a high-restart PPR can still recommend unseen artists even though most stationary mass is on the source user or seen artists. At **exactly** $r=1$, all artist scores are zero, so the limiting ranking must not be confused with an operational recommender at $r=1$.

At smaller restart, longer walks mix more broadly through a component. Undirected-walk stationary mass is proportional to weighted node strength, giving a mathematical route for popularity concentration. The balance between local shared-listening evidence and broader mixing can explain observed validation trends, but the trend alone does not establish a causal mechanism or a global optimal restart. In particular, a new validation boundary maximum does not license replacing the frozen primary test result.
