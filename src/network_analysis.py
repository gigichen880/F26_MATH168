"""Extra analyses on the artist k-NN graphs (notebooks/extra_analysis.ipynb).

1. rewired / modularity_null    is the community structure stronger than chance?
2. leiden                       does a second algorithm find the same communities?
3. resolution_sweep             partitions across a range of resolutions gamma
4. neighbour_overlap            do the two graphs agree link by link?
5. participation                which artists bridge communities?
"""

import networkx as nx
import numpy as np

import clustering as cl


# ------------------------------------------------------------ 1. null model


def rewired(G, seed=0, swaps_per_edge=10):
    """Degree-preserving randomization of G.

    Repeated double-edge swaps (a-b, c-d -> a-d, c-b) keep every node's number
    of links but destroy which nodes are linked. Edge weights are shuffled
    over the new edges, so the weight distribution is also kept.
    """
    rng = np.random.default_rng(seed)
    H = nx.Graph(G.edges())
    H.add_nodes_from(G.nodes())
    m = H.number_of_edges()
    nx.double_edge_swap(H, nswap=swaps_per_edge * m, max_tries=100 * swaps_per_edge * m,
                        seed=int(rng.integers(1 << 31)))
    w = np.array([d["weight"] for *_, d in G.edges(data=True)])
    rng.shuffle(w)
    nx.set_edge_attributes(H, dict(zip(H.edges(), w)), "weight")
    return H


def modularity_null(G, resolution, n_rewire=5, n_runs=5, seed=0):
    """Best Louvain modularity on n_rewire degree-preserving randomizations of G."""
    return np.array([cl.louvain_best(rewired(G, seed=seed + r), resolution=resolution,
                                     n_runs=n_runs, seed=seed)[1] for r in range(n_rewire)])


# ------------------------------------------------------------- 2. Leiden


def leiden(G, resolution=1.0, seed=0, n_runs=20):
    """Leiden (Traag et al. 2019) with the same modularity + resolution as Louvain.

    Best of n_runs seeds. Returns (labels ordered by community size, modularity).
    """
    import igraph as ig
    import leidenalg

    n = G.number_of_nodes()
    edges = list(G.edges(data="weight"))
    g = ig.Graph(n=n, edges=[(u, v) for u, v, _ in edges])
    w = [x for *_, x in edges]
    best = None
    for r in range(n_runs):
        part = leidenalg.find_partition(g, leidenalg.RBConfigurationVertexPartition, weights=w,
                                        resolution_parameter=resolution, n_iterations=-1,
                                        seed=seed + r)
        comms = sorted(part, key=len, reverse=True)
        q = nx.community.modularity(G, comms, weight="weight", resolution=resolution)
        if best is None or q > best[1]:
            labels = np.empty(n, dtype=int)
            for c, nodes in enumerate(comms):
                labels[nodes] = c
            best = (labels, q)
    return best


def disconnected_communities(G, labels):
    """Number of communities whose artists do not form one connected piece of G."""
    return sum(not nx.is_connected(G.subgraph(np.where(labels == c)[0].tolist()))
               for c in range(labels.max() + 1))


# ---------------------------------------------------- 3. resolution sweep


def resolution_sweep(G, gammas, n_runs=10, seed=0):
    """{gamma: (labels, modularity)} using the best of n_runs Louvain runs per gamma."""
    out = {}
    for g in gammas:
        lab, q, _ = cl.louvain_best(G, resolution=g, n_runs=n_runs, seed=seed)
        out[float(g)] = (lab, q)
    return out


# ------------------------------------------------ 4. neighbour overlap


def knn_lists(X, k=15):
    """Each artist's k nearest neighbours (cosine), as an n x k index array."""
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine", algorithm="brute").fit(X)
    idx = nn.kneighbors(X, return_distance=False)
    return np.array([[j for j in row if j != i][:k] for i, row in enumerate(idx)])


def neighbour_overlap(A, B):
    """Fraction of each artist's k neighbours in A that are also its neighbours in B."""
    k = A.shape[1]
    return np.array([len(set(a) & set(b)) / k for a, b in zip(A, B)])


def edge_jaccard(G, H):
    """Jaccard overlap of the two graphs' edge sets."""
    e1 = {frozenset(e) for e in G.edges()}
    e2 = {frozenset(e) for e in H.edges()}
    return len(e1 & e2) / len(e1 | e2), len(e1 & e2)


# ------------------------------------------------- 5. participation


def participation(G, labels):
    """Participation coefficient P_i = 1 - sum_c (k_ic / k_i)^2  (Guimera & Amaral 2005).

    k_ic is the weight of i's links into community c. P = 0: all links stay in
    one community; P near 1: links spread evenly over many communities (a bridge).
    """
    n, C = G.number_of_nodes(), labels.max() + 1
    K = np.zeros((n, C))
    for u, v, w in G.edges(data="weight"):
        K[u, labels[v]] += w
        K[v, labels[u]] += w
    k = K.sum(axis=1, keepdims=True)
    return 1 - ((K / np.where(k > 0, k, 1)) ** 2).sum(axis=1)
