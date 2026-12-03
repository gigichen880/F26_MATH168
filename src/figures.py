"""Presentation figures for the community analysis (static matplotlib PNGs).

- community_overview : ranked bars, one per community: size + top artists
- community_network  : one node per community (sized by #artists), edges =
                       how strongly communities link in the artist k-NN graph
- jaccard_heatmap    : overlap of artist sets between two partitions
- matched_bars       : tag vs. listening communities side by side, matched rows
- sankey             : flows of artists from tag to listening communities

Colors follow the reference data-viz palette. Each view keeps one color in
every figure: tag-based = blue (slot 1), listening-based = orange (slot 2);
these two slots pass the palette's all-pairs color-vision checks. Figures that
compare both views use neutral gray for the comparison itself and mark each
side with its view color (never colored text).
"""

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path
from scipy.optimize import linear_sum_assignment

# ---------------------------------------------------------------- style

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
MUTED = "#a3a29c"
GRID = "#e4e3df"
TAG_COLOR = "#2a78d6"      # blue: tag-based communities
LISTEN_COLOR = "#eb6834"   # orange: listening-based communities
# neutral sequential ramp for comparison heatmaps (surface -> ink)
GRAY_SEQ = LinearSegmentedColormap.from_list(
    "seq_gray", ["#fcfcfb", "#e4e3df", "#c3c2b7", "#8a8984", "#52514e", "#2b2b29"])

plt.rcParams.update({
    # Latin first, then fallbacks for Japanese/Cyrillic and Korean artist names
    "font.family": ["Helvetica Neue", "Hiragino Sans", "Apple SD Gothic Neo",
                    "Arial Unicode MS", "DejaVu Sans"],
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": TEXT, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT,
    "axes.edgecolor": GRID, "axes.titleweight": "bold", "axes.titlesize": 13,
    "axes.titlelocation": "left",
})


def _titles(fig, ax, title, subtitle, pad=8):
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold")
    ax.set_title(subtitle, fontsize=10, fontweight="normal", color=TEXT_2, pad=pad)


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


# ---------------------------------------------------------------- bars


def community_overview(info, title, subtitle, path, color=TAG_COLOR, max_rows=None):
    """Ranked horizontal bars: one row per community, largest first.

    Bar length = number of artists; the text after each bar lists the top
    artists by listener count.
    """
    rows = sorted(info.items(), key=lambda kv: -kv[1][2])[:max_rows]
    n = len(rows)
    sizes = np.array([r[1][2] for r in rows])
    fig, ax = plt.subplots(figsize=(13, 0.52 * n + 1.6))
    y = np.arange(n)
    ax.barh(y, sizes, height=0.62, color=color, edgecolor=SURFACE, linewidth=2)
    ax.set_yticks(y)
    ax.set_yticklabels([r[1][0] for r in rows], fontsize=10)
    ax.invert_yaxis()
    for yi, (_, (_, top, size)) in zip(y, rows):
        # fixed point offsets so the gap after each bar is the same for every row
        ax.annotate(f"{size}", (size, yi), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=10, fontweight="bold", color=TEXT)
        ax.annotate(", ".join(top), (size, yi), xytext=(36, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT_2)
    ax.set_xlim(0, sizes.max() * 2.6)
    ax.set_xticks([])
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("number of artists (bar)   ·   most-listened artists (text)",
                  loc="left", fontsize=9)
    _titles(fig, ax, title, subtitle)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- networks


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


def _draw_network(B, pos, info, title, subtitle, color):
    fig, ax = plt.subplots(figsize=(13, 9))
    w = np.array([B[a][b]["weight"] for a, b in B.edges])
    nx.draw_networkx_edges(B, pos, ax=ax, width=1 + 7 * w / w.max(), edge_color=MUTED, alpha=0.7)
    sizes = np.array([B.nodes[c]["size"] for c in B.nodes])
    nx.draw_networkx_nodes(B, pos, ax=ax, node_size=80 + 10 * sizes, node_color=color,
                           edgecolors=SURFACE, linewidths=2)
    texts = []
    for c, (x, y) in pos.items():
        tag, top, size = info[c]
        r = 6 + np.sqrt(80 + 10 * size) / 2       # node radius in points
        # one label block under the node: name + two top artists
        t = ax.annotate(f"{tag}  ({size})\n{', '.join(top[:2])}", (x, y), xytext=(0, -r),
                        textcoords="offset points", ha="center", va="top", fontsize=9,
                        color=TEXT, linespacing=1.35,
                        bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.85))
        texts.append(t)
    ax.margins(0.12)
    ax.axis("off")
    _titles(fig, ax, title, subtitle)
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


def community_network(G, labels, info, title, subtitle, path, color=TAG_COLOR,
                      top_edges=2, n_layouts=30):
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
        fig, _, texts = _draw_network(B, pos, info, title, subtitle, color)
        score = _label_overlap(fig, texts)
        plt.close(fig)
        if best is None or score < best[0]:
            best = (score, pos)
        if score == 0:
            break
    fig, _, _ = _draw_network(B, best[1], info, title, subtitle, color)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return best[0]


# ---------------------------------------------------------------- comparison helpers


def jaccard_matrix(rows_lab, cols_lab, row_ids, col_ids):
    """J[i, j] = |row community i ∩ col community j| / |union| (artist sets)."""
    J = np.zeros((len(row_ids), len(col_ids)))
    for i, r in enumerate(row_ids):
        A = set(np.where(rows_lab == r)[0])
        for j, c in enumerate(col_ids):
            B = set(np.where(cols_lab == c)[0])
            J[i, j] = len(A & B) / len(A | B)
    return J


def match_communities(row_lab, col_lab, min_jaccard=0.1):
    """One-to-one matching of communities between two partitions (Hungarian on Jaccard).

    Returns (pairs, unmatched_rows, unmatched_cols); pairs = [(r, c, J)] with
    J >= min_jaccard. Weaker best matches count as unmatched.
    """
    row_lab, col_lab = np.asarray(row_lab), np.asarray(col_lab)
    R, C = np.unique(row_lab), np.unique(col_lab)
    J = jaccard_matrix(row_lab, col_lab, R, C)
    ri, ci = linear_sum_assignment(-J)
    pairs = [(R[i], C[j], J[i, j]) for i, j in zip(ri, ci) if J[i, j] >= min_jaccard]
    used_r = {p[0] for p in pairs}
    used_c = {p[1] for p in pairs}
    return pairs, [r for r in R if r not in used_r], [c for c in C if c not in used_c]


# ---------------------------------------------------------------- heatmap


def jaccard_heatmap(row_lab, col_lab, row_info, col_info, title, subtitle, path,
                    n=10, row_axis="tag-based communities", col_axis="listening-based communities",
                    row_color=TAG_COLOR, col_color=LISTEN_COLOR):
    """Heatmap of Jaccard overlap between the n largest communities of two partitions.

    Cells use a neutral gray ramp; a colored strip along each axis marks which
    view it belongs to. Columns are reordered (Hungarian matching) so the
    best-matching pairs sit on the diagonal. Returns the matrix in plotted order.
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
    im = ax.imshow(J, cmap=GRAY_SEQ, vmin=0, vmax=max(0.6, J.max()))
    for i in range(J.shape[0]):
        for j in range(J.shape[1]):
            v = J[i, j]
            ax.text(j, i, f"{v:.2f}" if v >= 0.005 else "·", ha="center", va="center",
                    fontsize=9, color=SURFACE if v > 0.33 else (TEXT if v >= 0.05 else MUTED))
    ax.set_xticks(range(len(C)))
    ax.set_xticklabels([lab(col_info, c) for c in C], rotation=50, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(R)))
    ax.set_yticklabels([lab(row_info, r) for r in R], fontsize=8.5)
    ax.tick_params(axis="x", length=0, pad=16)
    ax.tick_params(axis="y", length=0, pad=24)   # clear of the colored strip
    for s in ax.spines.values():
        s.set_visible(False)
    # 2px surface gap between cells
    ax.set_xticks(np.arange(-0.5, len(C), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(R), 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    # view-color strips along both axes
    ax.add_patch(Rectangle((-0.5 - 0.22, -0.5), 0.12, len(R), color=row_color, clip_on=False))
    ax.add_patch(Rectangle((-0.5, len(R) - 0.5 + 0.1), len(C), 0.12, color=col_color, clip_on=False))
    ax.set_xlim(-0.5, len(C) - 0.5)
    ax.set_ylim(len(R) - 0.5, -0.5)
    ax.set_xlabel(col_axis, fontsize=10.5, fontweight="bold", color=TEXT, labelpad=8)
    ax.set_ylabel(row_axis, fontsize=10.5, fontweight="bold", color=TEXT, labelpad=8)
    cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cb.set_label("Jaccard index = shared artists / artists in either", color=TEXT_2)
    cb.outline.set_visible(False)
    _titles(fig, ax, title, subtitle, pad=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return J


# ---------------------------------------------------------------- matched bars


def matched_bars(row_lab, col_lab, row_info, col_info, title, subtitle, path,
                 min_jaccard=0.1, left_name="Tag-based", right_name="Listening-based",
                 left_color=TAG_COLOR, right_color=LISTEN_COLOR):
    """Side-by-side bars: left = row partition, right = column partition.

    Matched communities (one-to-one, Jaccard >= min_jaccard) share a row, with
    their Jaccard index printed in the middle. Communities without a match are
    listed below, on their own side.
    """
    pairs, un_r, un_c = match_communities(row_lab, col_lab, min_jaccard)
    pairs.sort(key=lambda p: -(row_info[p[0]][2] + col_info[p[1]][2]))
    rows = [(r, c, j) for r, c, j in pairs]
    un_r.sort(key=lambda r: -row_info[r][2])
    un_c.sort(key=lambda c: -col_info[c][2])
    n_un = max(len(un_r), len(un_c))
    rows += [(un_r[i] if i < len(un_r) else None, un_c[i] if i < len(un_c) else None, None)
             for i in range(n_un)]

    n = len(rows)
    vmax = max([row_info[r][2] for r in row_info] + [col_info[c][2] for c in col_info])
    gap = vmax * 0.16
    SEP = 0.6   # extra vertical space between matched and unmatched rows
    fig, ax = plt.subplots(figsize=(15, 0.62 * n + 2.6))
    n_matched = len(pairs)
    for i, (r, c, j) in enumerate(rows):
        y = i + (SEP if i >= n_matched else 0)
        if r is not None:
            s = row_info[r][2]
            ax.barh(y, -s, left=-gap, height=0.6, color=left_color, edgecolor=SURFACE, linewidth=2)
            ax.annotate(f"{row_info[r][0]}  ({s})\n{', '.join(row_info[r][1][:3])}",
                        (-gap - s, y), xytext=(-6, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=8.8, color=TEXT, linespacing=1.3)
        if c is not None:
            s = col_info[c][2]
            ax.barh(y, s, left=gap, height=0.6, color=right_color, edgecolor=SURFACE, linewidth=2)
            ax.annotate(f"{col_info[c][0]}  ({s})\n{', '.join(col_info[c][1][:3])}",
                        (gap + s, y), xytext=(6, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=8.8, color=TEXT, linespacing=1.3)
        if j is not None:
            ax.text(0, y, f"J = {j:.2f}", ha="center", va="center", fontsize=9, color=TEXT_2)
    n_pairs = len(pairs)
    if n_un:
        # unmatched rows were shifted down by SEP (see ys below); line sits in the gap
        ax.axhline(n_pairs - 0.5 + SEP / 2, color=GRID, linewidth=1.2)
        ax.text(0, n_pairs - 0.5 + SEP / 2, "no match in the other view", ha="center",
                va="center", fontsize=9, color=TEXT_2, style="italic",
                bbox=dict(fc=SURFACE, ec="none", pad=3))
    ax.set_ylim(n - 0.5 + (SEP if n_un else 0), -1.3)
    ax.set_xlim(-gap - vmax * 2.25, gap + vmax * 2.25)
    ax.axis("off")
    # column headers with view-color swatches
    for x, name, colr, ha in ((-gap, left_name, left_color, "right"), (gap, right_name, right_color, "left")):
        ax.add_patch(Rectangle((x - (vmax * 0.06 if ha == "right" else 0), -1.15), vmax * 0.06, 0.32,
                               color=colr, clip_on=False))
        ax.text(x + (-vmax * 0.08 if ha == "right" else vmax * 0.08), -1.0, f"{name} communities",
                ha=ha, va="center", fontsize=11, fontweight="bold", color=TEXT)
    ax.text(0, -1.0, "overlap", ha="center", va="center", fontsize=9, color=TEXT_2)
    _titles(fig, ax, title, subtitle)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return pairs


# ---------------------------------------------------------------- sankey


def _stack(order, info, gap):
    """Top y of each block when blocks are stacked in `order` with `gap` between."""
    pos, y = {}, 0.0
    for c in order:
        pos[c] = y
        y += info[c][2] + gap
    return pos


def _spread(ys, min_gap):
    """Move label positions apart so neighbours are at least min_gap apart.

    Keeps the original order and stays as close to the original positions as
    a simple forward/backward pass allows.
    """
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for k in range(1, len(order)):                     # push down
        i, prev = order[k], order[k - 1]
        out[i] = max(out[i], out[prev] + min_gap)
    shift = (out - np.asarray(ys))[order].mean()      # re-centre the group
    out -= max(0.0, shift)
    for k in range(1, len(order)):                     # restore spacing after re-centring
        i, prev = order[k], order[k - 1]
        out[i] = max(out[i], out[prev] + min_gap)
    return out


def sankey(left_lab, right_lab, left_info, right_info, title, subtitle, path,
           min_flow=8, left_name="Tag-based", right_name="Listening-based",
           left_color=TAG_COLOR, right_color=LISTEN_COLOR, sweeps=4):
    """Alluvial diagram of artists moving between two partitions.

    Blocks (height = #artists) are stacked per side; ribbons (width = #artists
    shared) connect them. Flows smaller than `min_flow` artists are not drawn
    (block heights still count every artist). Both sides are reordered by
    alternating barycenter sweeps to reduce crossings; labels are spread apart
    with leader lines where needed.
    """
    left_lab, right_lab = np.asarray(left_lab), np.asarray(right_lab)
    Lall, Rall = np.unique(left_lab), np.unique(right_lab)
    F = {(a, b): int(np.sum((left_lab == a) & (right_lab == b))) for a in Lall for b in Rall}
    total = len(left_lab)
    gap = total * 0.012

    def bary(side_order, side_info, other, flow):
        pos = _stack(side_order, side_info, gap)
        centre = {c: pos[c] + side_info[c][2] / 2 for c in side_order}
        return sorted(other, key=lambda o: sum(flow(c, o) * centre[c] for c in side_order)
                      / max(1, sum(flow(c, o) for c in side_order)))

    L = sorted(Lall, key=lambda c: -left_info[c][2])
    for _ in range(sweeps):
        R = bary(L, left_info, Rall, lambda a, b: F[(a, b)])
        L = bary(R, right_info, Lall, lambda b, a: F[(a, b)])
    R = bary(L, left_info, Rall, lambda a, b: F[(a, b)])
    ypos_l = _stack(L, left_info, gap)
    ypos_r = _stack(R, right_info, gap)
    height = max(sum(left_info[a][2] for a in L) + gap * len(L),
                 sum(right_info[b][2] for b in R) + gap * len(R))

    xl, xr, bw = 0.0, 1.0, 0.035
    fig, ax = plt.subplots(figsize=(14, 11))
    # ribbons: within each block, flows are stacked in the order of the other side
    off_l = {a: ypos_l[a] for a in L}
    off_r = {b: ypos_r[b] for b in R}
    order_r = {b: i for i, b in enumerate(R)}
    flows = sorted(((a, b) for a in L for b in R if F[(a, b)] > 0),
                   key=lambda ab: (L.index(ab[0]), order_r[ab[1]]))
    starts = {}
    for a, b in flows:
        starts[(a, b, "l")] = off_l[a]
        off_l[a] += F[(a, b)]
    for b in R:
        for a in L:
            if F[(a, b)] > 0:
                starts[(a, b, "r")] = off_r[b]
                off_r[b] += F[(a, b)]
    fmax = max(F.values())
    for a, b in flows:
        w = F[(a, b)]
        if w < min_flow:
            continue
        y0, y1 = starts[(a, b, "l")], starts[(a, b, "r")]
        x0, x1 = xl + bw, xr - bw
        xm = (x0 + x1) / 2
        verts = [(x0, y0), (xm, y0), (xm, y1), (x1, y1),
                 (x1, y1 + w), (xm, y1 + w), (xm, y0 + w), (x0, y0 + w), (x0, y0)]
        codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4,
                 Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
        shade = 0.18 + 0.42 * (w / fmax) ** 0.5
        ax.add_patch(PathPatch(Path(verts, codes), fc=MUTED, ec="none", alpha=shade))
    # blocks + labels (labels spread apart; a leader line marks any that moved)
    y_top, y_bottom = -total * 0.07, height
    min_gap = (y_bottom - y_top) * 0.036          # about one two-line label at 8.8 pt
    for side, order, ypos, info, colr, xb, xt, ha in (
            ("l", L, ypos_l, left_info, left_color, xl, xl - 0.05, "right"),
            ("r", R, ypos_r, right_info, right_color, xr - bw, xr + 0.05, "left")):
        centres = [ypos[c] + info[c][2] / 2 for c in order]
        label_y = _spread(centres, min_gap)
        for c, yc, yl in zip(order, centres, label_y):
            s = info[c][2]
            ax.add_patch(Rectangle((xb, ypos[c]), bw, s, color=colr, ec=SURFACE, lw=1.5))
            edge = xb if side == "l" else xb + bw
            ax.plot([edge, (edge + xt) / 2, xt], [yc, yl, yl], color=MUTED, lw=0.8)
            ax.text(xt + (-0.006 if side == "l" else 0.006), yl,
                    f"{info[c][0]}  ({s})\n{info[c][1][0]}", ha=ha, va="center",
                    fontsize=8.8, color=TEXT, linespacing=1.25)
    ax.set_xlim(-0.45, 1.45)
    ax.set_ylim(y_bottom + min_gap / 2, y_top)
    ax.axis("off")
    for x, name, colr, ha in ((xl + bw / 2, left_name, left_color, "center"),
                              (xr - bw / 2, right_name, right_color, "center")):
        ax.text(x, -total * 0.035, f"{name}", ha=ha, va="center", fontsize=11,
                fontweight="bold", color=TEXT)
    _titles(fig, ax, title, subtitle)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
