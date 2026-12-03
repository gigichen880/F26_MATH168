"""Presentation figures for the community analysis (static matplotlib PNGs).

- community_overview : ranked bars, one per community: size + top artists
- community_network  : one node per community (sized by #artists), edges =
                       how strongly communities link in the artist k-NN graph
- jaccard_heatmap    : overlap of artist sets between two partitions

Colors follow the reference data-viz palette: one blue hue for bars/nodes,
a single-hue sequential ramp for the heatmap, gray for context.
"""

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import linear_sum_assignment

# ---------------------------------------------------------------- style

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
MUTED = "#a3a29c"
GRID = "#e4e3df"
BLUE = "#2a78d6"
# sequential blue ramp, near-surface -> dark (steps 100..700 of the palette)
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
                 "#256abf", "#184f95", "#0d366b"])

plt.rcParams.update({
    # Latin first, then fallbacks for Japanese/Cyrillic and Korean artist names
    "font.family": ["Helvetica Neue", "Hiragino Sans", "Apple SD Gothic Neo",
                    "Arial Unicode MS", "DejaVu Sans"],
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": TEXT, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT,
    "axes.edgecolor": GRID, "axes.titleweight": "bold", "axes.titlesize": 13,
    "axes.titlelocation": "left",
})


# ---------------------------------------------------------------- naming


def community_names(X, labels, tag_names, names, popularity, n_tags=2, n_artists=5):
    """{community: (name from top tags, [most-listened artists], size)}.

    The name uses the community's highest mean-TF-IDF tags. For listening
    communities this is only a descriptive label; tags were not used to build them.
    """
    out = {}
    for c in np.unique(labels):
        mask = labels == c
        mean_w = np.asarray(X[mask].mean(axis=0)).ravel()
        tag = " / ".join(tag_names[np.argsort(-mean_w)[:n_tags]])
        members = np.where(mask)[0]
        top = list(names[members[np.argsort(-popularity[members])[:n_artists]]])
        out[c] = (tag, top, int(mask.sum()))
    return out


# ---------------------------------------------------------------- figure 1


def community_overview(info, title, subtitle, path, max_rows=None):
    """Ranked horizontal bars: one row per community, largest first.

    Bar length = number of artists; the text after each bar lists the top
    artists by listener count.
    """
    rows = sorted(info.items(), key=lambda kv: -kv[1][2])[:max_rows]
    n = len(rows)
    sizes = np.array([r[1][2] for r in rows])
    fig, ax = plt.subplots(figsize=(13, 0.52 * n + 1.6))
    y = np.arange(n)
    ax.barh(y, sizes, height=0.62, color=BLUE, edgecolor=SURFACE, linewidth=2)
    ax.set_yticks(y)
    ax.set_yticklabels([r[1][0] for r in rows], fontsize=10)
    ax.invert_yaxis()
    xmax = sizes.max()
    for yi, (_, (_, top, size)) in zip(y, rows):
        # fixed point offsets so the gap after each bar is the same for every row
        ax.annotate(f"{size}", (size, yi), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=10, fontweight="bold", color=TEXT)
        ax.annotate(", ".join(top), (size, yi), xytext=(36, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT_2)
    ax.set_xlim(0, xmax * 2.6)
    ax.set_xticks([])
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("number of artists (bar)   ·   most-listened artists (text)",
                  loc="left", fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold")
    ax.set_title(subtitle, fontsize=10, fontweight="normal", color=TEXT_2, pad=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- figure 2


def community_graph(G, labels):
    """Collapse an artist graph into a community graph.

    Edge weight between communities a, b = total artist-edge weight between
    them, divided by sqrt(size_a * size_b) so large communities don't link to
    everything by size alone.
    """
    labels = np.asarray(labels)
    sizes = np.bincount(labels)
    W = np.zeros((len(sizes), len(sizes)))
    for u, v, d in G.edges(data=True):
        a, b = labels[u], labels[v]
        if a != b:
            W[a, b] += d.get("weight", 1.0)
            W[b, a] += d.get("weight", 1.0)
    W = W / np.sqrt(np.outer(sizes, sizes))
    H = nx.Graph()
    for c, s in enumerate(sizes):
        H.add_node(c, size=int(s))
    for a in range(len(sizes)):
        for b in range(a + 1, len(sizes)):
            if W[a, b] > 0:
                H.add_edge(a, b, weight=W[a, b])
    return H


def _draw_network(B, pos, info, title, subtitle):
    fig, ax = plt.subplots(figsize=(13, 9))
    w = np.array([B[a][b]["weight"] for a, b in B.edges])
    nx.draw_networkx_edges(B, pos, ax=ax, width=1 + 7 * w / w.max(), edge_color=MUTED, alpha=0.7)
    sizes = np.array([B.nodes[c]["size"] for c in B.nodes])
    nx.draw_networkx_nodes(B, pos, ax=ax, node_size=80 + 10 * sizes, node_color=BLUE,
                           edgecolors=SURFACE, linewidths=2)
    texts = []
    for c, (x, y) in pos.items():
        tag, top, size = info[c]
        r = 6 + np.sqrt(80 + 10 * size) / 2       # node radius in points
        # one label block under the node: name (bold) + two top artists
        t = ax.annotate(f"{tag}  ({size})\n{', '.join(top[:2])}", (x, y), xytext=(0, -r),
                        textcoords="offset points", ha="center", va="top", fontsize=9,
                        color=TEXT, linespacing=1.35,
                        bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.85))
        texts.append(t)
    ax.margins(0.12)
    ax.axis("off")
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold")
    ax.set_title(subtitle, fontsize=10, fontweight="normal", color=TEXT_2)
    fig.tight_layout()
    return fig, ax, texts


def _label_overlap(fig, texts):
    """Total pixel area where label boxes overlap each other."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(r).expanded(1.04, 1.1) for t in texts]
    area = 0.0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            dx = min(a.x1, b.x1) - max(a.x0, b.x0)
            dy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if dx > 0 and dy > 0:
                area += dx * dy
    return area


def community_network(G, labels, info, title, subtitle, path, top_edges=2, n_layouts=30):
    """Community-level network: node area = #artists, edge width = link strength.

    Each community keeps its `top_edges` strongest links (so the picture shows
    the backbone rather than a hairball). Nodes are labeled directly. Several
    spring layouts are tried and the one with the least label overlap is kept.
    """
    H = community_graph(G, labels)
    keep = set()
    for c in H.nodes:
        nbrs = sorted(H[c].items(), key=lambda kv: -kv[1]["weight"])[:top_edges]
        keep |= {tuple(sorted((c, nb))) for nb, _ in nbrs}
    B = nx.Graph()
    B.add_nodes_from(H.nodes(data=True))
    B.add_edges_from((a, b, H[a][b]) for a, b in keep)

    best = None
    for seed in range(n_layouts):
        pos = nx.spring_layout(B, weight="weight", seed=seed, k=2.2 / np.sqrt(len(B)),
                               iterations=500)
        fig, _, texts = _draw_network(B, pos, info, title, subtitle)
        score = _label_overlap(fig, texts)
        plt.close(fig)
        if best is None or score < best[0]:
            best = (score, pos)
        if score == 0:
            break
    fig, _, _ = _draw_network(B, best[1], info, title, subtitle)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return best[0]


# ---------------------------------------------------------------- figure 3


def jaccard_matrix(rows_lab, cols_lab, row_ids, col_ids):
    """J[i, j] = |row community i ∩ col community j| / |union| (artist sets)."""
    J = np.zeros((len(row_ids), len(col_ids)))
    for i, r in enumerate(row_ids):
        A = set(np.where(rows_lab == r)[0])
        for j, c in enumerate(col_ids):
            B = set(np.where(cols_lab == c)[0])
            J[i, j] = len(A & B) / len(A | B)
    return J


def jaccard_heatmap(row_lab, col_lab, row_info, col_info, title, subtitle, path,
                    n=10, row_axis="tag-based communities", col_axis="listening-based communities"):
    """Heatmap of Jaccard overlap between the n largest communities of two partitions.

    Columns are reordered (Hungarian matching) so best-matching pairs sit on
    the diagonal. Returns the matrix in plotted order.
    """
    row_lab, col_lab = np.asarray(row_lab), np.asarray(col_lab)
    R = list(np.argsort(-np.bincount(row_lab))[:n])
    C = list(np.argsort(-np.bincount(col_lab))[:n])
    J = jaccard_matrix(row_lab, col_lab, R, C)
    _, match = linear_sum_assignment(-J)
    order = list(match) + [j for j in range(len(C)) if j not in match]
    J, C = J[:, order], [C[j] for j in order]

    lab = lambda info, c: f"{info[c][0]}\n{info[c][1][0]} · n={info[c][2]}"
    fig, ax = plt.subplots(figsize=(13, 10.5))
    im = ax.imshow(J, cmap=SEQ, vmin=0, vmax=max(0.6, J.max()))
    for i in range(J.shape[0]):
        for j in range(J.shape[1]):
            v = J[i, j]
            ax.text(j, i, f"{v:.2f}" if v >= 0.005 else "·", ha="center", va="center",
                    fontsize=9, color=SURFACE if v > 0.35 else (TEXT if v >= 0.05 else MUTED))
    ax.set_xticks(range(len(C)))
    ax.set_xticklabels([lab(col_info, c) for c in C], rotation=50, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(R)))
    ax.set_yticklabels([lab(row_info, r) for r in R], fontsize=8.5)
    ax.set_xlabel(col_axis, fontsize=10)
    ax.set_ylabel(row_axis, fontsize=10)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    # 2px surface gap between cells
    ax.set_xticks(np.arange(-0.5, len(C), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(R), 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cb.set_label("Jaccard index = shared artists / artists in either", color=TEXT_2)
    cb.outline.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold")
    ax.set_title(subtitle, fontsize=10, fontweight="normal", color=TEXT_2, pad=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return J
