"""Clustering methods for artists described by tags (step 3).

A. cocluster                      spectral co-clustering of the artist x tag matrix
B. tag_hierarchy + assign_artists semantic tag groups from embeddings, then
                                  each artist gets its dominant tag group
C. knn_graph + louvain            network baseline on the artist similarity graph
D. kmeans_artists                 k-means on TF-IDF rows (simple baseline)
"""

import networkx as nx
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans, SpectralCoclustering
from sklearn.neighbors import NearestNeighbors

# ---------------------------------------------------------------- method A


def cocluster(X, n_clusters, seed=0):
    """Spectral co-clustering (Dhillon 2001) of a nonnegative artist x tag matrix.

    Returns (artist_labels, tag_labels).
    """
    model = SpectralCoclustering(n_clusters=n_clusters, random_state=seed)
    model.fit(X)
    return model.row_labels_, model.column_labels_


# ---------------------------------------------------------------- method B


def tag_hierarchy(tag_emb, levels=(12, 60), method="ward"):
    """Hierarchically cluster tag embeddings and cut the tree at several sizes.

    Because every level is a cut of the same tree, finer levels nest exactly
    inside coarser ones. tag_emb should be L2-normalized, so Euclidean (Ward)
    distance is equivalent to cosine distance.

    Returns {n_clusters: tag_labels (0-based)}.
    """
    Z = linkage(tag_emb, method=method)
    return {k: fcluster(Z, t=k, criterion="maxclust") - 1 for k in levels}


def assign_artists(X, tag_labels, size_norm=True):
    """Give each artist the tag group carrying the most of its (TF-IDF) weight.

    size_norm: divide each group's score by sqrt(number of tags in the group).
    Without it, groups with many tags collect artists just by being large
    (in our sweep this raised listening coherence by roughly 10-15%).
    """
    n_groups = tag_labels.max() + 1
    H = np.zeros((X.shape[1], n_groups))
    H[np.arange(X.shape[1]), tag_labels] = 1.0
    scores = np.asarray(X @ H)
    if size_norm:
        scores = scores / np.sqrt(H.sum(axis=0))
    return scores.argmax(axis=1)


# ---------------------------------------------------------------- method C


def knn_graph(X, k=15):
    """Undirected weighted k-nearest-neighbour graph under cosine similarity.

    Node i is artist row i. An edge exists if either endpoint lists the other
    among its k nearest neighbours; weight = cosine similarity.
    """
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine", algorithm="brute").fit(X)
    dist, idx = nn.kneighbors(X)
    G = nx.Graph()
    G.add_nodes_from(range(X.shape[0]))
    for i in range(X.shape[0]):
        for d, j in zip(dist[i, 1:], idx[i, 1:]):
            if i != j and d < 1:
                G.add_edge(i, int(j), weight=1.0 - float(d))
    return G


def kmeans_artists(X, n_clusters, seed=0):
    """Method D baseline: k-means directly on the (L2-normalized) TF-IDF rows."""
    return KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit_predict(X)


def louvain_best(G, resolution=1.0, n_runs=20, seed=0):
    """Run Louvain n_runs times (different seeds); keep the highest-modularity partition.

    Returns (labels, modularity, all_labels) so seed stability can be checked.
    """
    runs = [louvain(G, resolution=resolution, seed=seed + r) for r in range(n_runs)]

    def Q(lab):
        comms = [np.where(lab == c)[0] for c in range(lab.max() + 1)]
        return nx.community.modularity(G, comms, weight="weight", resolution=resolution)

    scores = [Q(lab) for lab in runs]
    best = int(np.argmax(scores))
    return runs[best], scores[best], runs


def resolution_for(G, target, gammas=None, n_runs=10, seed=0):
    """Pick the Louvain resolution whose community count is closest to `target`.

    Grid search (Louvain counts are noisy, not strictly monotone in gamma);
    each gamma uses the best of n_runs Louvain runs. Returns (gamma, labels).
    """
    gammas = np.round(np.arange(0.1, 5.01, 0.1), 2) if gammas is None else gammas
    best = None
    for g in gammas:
        lab = louvain_best(G, resolution=g, n_runs=n_runs, seed=seed)[0]
        gap = abs(lab.max() + 1 - target)
        if best is None or gap < best[0]:
            best = (gap, g, lab)
        if gap == 0:
            break
    return best[1], best[2]


def louvain(G, resolution=1.0, seed=0):
    """Louvain modularity communities; returns labels indexed by node 0..n-1."""
    comms = nx.community.louvain_communities(G, weight="weight", resolution=resolution, seed=seed)
    labels = np.empty(G.number_of_nodes(), dtype=int)
    for c, nodes in enumerate(sorted(comms, key=len, reverse=True)):
        labels[list(nodes)] = c
    return labels
