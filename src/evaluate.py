"""Interpret, compare, and validate artist partitions (steps 4-6)."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def _onehot(labels):
    labels = np.asarray(labels)
    k = labels.max() + 1
    return sparse.csr_matrix(
        (np.ones(len(labels)), (np.arange(len(labels)), labels)), shape=(len(labels), k)
    )


# ---------------------------------------------------------------- step 4


def describe_clusters(X, labels, tag_names, names, popularity, n_tags=8, n_artists=5):
    """One row per cluster: size, top tags (mean TF-IDF), most popular artists.

    popularity: array aligned with rows of X (e.g. listener counts).
    """
    labels = np.asarray(labels)
    rows = []
    for c in np.unique(labels):
        mask = labels == c
        mean_w = np.asarray(X[mask].mean(axis=0)).ravel()
        top_t = tag_names[np.argsort(mean_w)[::-1][:n_tags]]
        members = np.where(mask)[0]
        top_a = names[members[np.argsort(popularity[members])[::-1][:n_artists]]]
        rows.append({"cluster": c, "size": int(mask.sum()),
                     "top_tags": ", ".join(top_t), "top_artists": ", ".join(map(str, top_a))})
    return pd.DataFrame(rows).sort_values("size", ascending=False).reset_index(drop=True)


def nesting(coarse, fine):
    """How well a fine partition nests inside a coarse one.

    Returns (purity, crosstab). purity = fraction of artists whose fine
    cluster's majority coarse cluster equals their own coarse cluster;
    1.0 means perfectly nested.
    """
    ct = pd.crosstab(pd.Series(fine, name="fine"), pd.Series(coarse, name="coarse"))
    return ct.max(axis=1).sum() / ct.values.sum(), ct


def nearest_tags(tag_names, probes, tag_emb, X, n=6):
    """Nearest tags by embedding similarity vs. by co-occurrence across artists.

    tag_emb: L2-normalized embeddings aligned with tag_names.
    X: artist x tag matrix (co-occurrence similarity = cosine of its columns).
    Returns a DataFrame with one row per probe tag found in tag_names.
    """
    tag_names = np.asarray(tag_names)
    cols = sparse.csr_matrix(X).T.tocsr()
    norms = np.sqrt(np.asarray(cols.multiply(cols).sum(axis=1)).ravel())
    cols = sparse.diags(1 / norms) @ cols
    fmt = lambda idx, s: ", ".join(f"{tag_names[j]} ({s[j]:.2f})" for j in idx)
    rows = []
    for t in probes:
        hits = np.where(tag_names == t)[0]
        if not len(hits):
            continue
        i = hits[0]
        s_emb = tag_emb @ tag_emb[i]
        s_co = (cols @ cols[i].T).toarray().ravel()
        top = lambda s: [j for j in np.argsort(-s) if j != i][:n]
        rows.append({"tag": t, "by_embedding": fmt(top(s_emb), s_emb),
                     "by_cooccurrence": fmt(top(s_co), s_co)})
    return pd.DataFrame(rows).set_index("tag")


# ---------------------------------------------------------------- step 5


def compare_partitions(partitions):
    """Pairwise NMI and ARI between named partitions of the same artists."""
    names = list(partitions)
    nmi = pd.DataFrame(index=names, columns=names, dtype=float)
    ari = nmi.copy()
    for a in names:
        for b in names:
            nmi.loc[a, b] = normalized_mutual_info_score(partitions[a], partitions[b])
            ari.loc[a, b] = adjusted_rand_score(partitions[a], partitions[b])
    return nmi, ari


# ---------------------------------------------------------------- step 6


def _within_mean_cosine(L, labels):
    """Mean cosine similarity over all within-cluster artist pairs.

    With unit rows, ||sum of rows in c||^2 = n_c + 2 * (sum of pairwise dots),
    so this needs one sparse product instead of all pairs.
    """
    S = _onehot(labels).T @ L
    sq = np.asarray(S.multiply(S).sum(axis=1)).ravel()
    n = np.bincount(labels)
    pair_sum = (sq - n) / 2
    n_pairs = n * (n - 1) / 2
    return pair_sum.sum() / n_pairs.sum()


def listening_coherence(L, labels, n_null=200, seed=0):
    """Do artists in the same cluster share listeners more than chance?

    L: artist x user matrix with unit rows (matrix.listening_matrix).
    Null model: randomly permute cluster labels (same cluster sizes).
    Returns a dict with the observed value, the null mean/std, and a z-score.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    obs = _within_mean_cosine(L, labels)
    null = np.array([_within_mean_cosine(L, rng.permutation(labels)) for _ in range(n_null)])
    return {"within_cosine": obs, "null_mean": null.mean(), "null_std": null.std(),
            "ratio": obs / null.mean(), "z": (obs - null.mean()) / null.std()}
