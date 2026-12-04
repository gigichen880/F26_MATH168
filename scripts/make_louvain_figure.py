"""Explainer figure for the Louvain modularity gain (Delta Q).

Builds a small example graph, computes Delta Q for moving node i into
community C (and, for contrast, into community D), and draws it next to the
formula. All numbers in the figure are computed from the drawn graph.

    .venv/bin/python scripts/make_louvain_figure.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402

import figures as fg  # noqa: E402  (shared style: fonts, white surface, ink colors)

INK, INK_2, MUTED, GRID = fg.TEXT, fg.TEXT_2, fg.MUTED, fg.GRID
C_FILL, D_FILL = "#8a8984", "#c3c2b7"   # neutral grays: this is a method figure, not a view


def delta_q(G, i, community, gamma=1.0):
    """Modularity gain for moving isolated node i into `community` (Blondel et al. 2008)."""
    m = G.size(weight="weight")
    k_i = G.degree(i, weight="weight")
    k_in = sum(d.get("weight", 1) for _, j, d in G.edges(i, data=True) if j in community)
    s_tot = sum(G.degree(j, weight="weight") for j in community)
    return k_in / m - gamma * s_tot * k_i / (2 * m * m), dict(m=m, k_i=k_i, k_in=k_in, s_tot=s_tot)


def main():
    # example graph: community C (5 nodes), community D (4 nodes), node i in between
    C = ["c1", "c2", "c3", "c4", "c5"]
    D = ["d1", "d2", "d3", "d4"]
    G = nx.Graph()
    G.add_edges_from([("c1", "c2"), ("c1", "c3"), ("c2", "c3"), ("c3", "c4"), ("c4", "c5"),
                      ("c2", "c5"), ("c1", "c5")])
    G.add_edges_from([("d1", "d2"), ("d2", "d3"), ("d3", "d4"), ("d1", "d4"), ("d1", "d3")])
    G.add_edge("c4", "d1")                                   # one link between C and D
    G.add_edges_from([("i", "c2"), ("i", "c3"), ("i", "c4"), ("i", "d1")])
    nx.set_edge_attributes(G, 1.0, "weight")

    dq_c, v = delta_q(G, "i", C)
    dq_d, vd = delta_q(G, "i", D)

    pos = {"c1": (-2.6, 1.3), "c2": (-1.6, 1.9), "c3": (-1.2, 0.8), "c4": (-1.9, 0.0),
           "c5": (-2.9, 0.3), "i": (0.0, 1.0),
           "d1": (1.3, 0.2), "d2": (2.4, 0.6), "d3": (2.1, -0.6), "d4": (1.1, -0.9)}

    fig = plt.figure(figsize=(12, 6))
    ax = fig.add_axes([0.02, 0.04, 0.44, 0.80])
    i_to_c = [("i", j) for j in ("c2", "c3", "c4")]
    other = [e for e in G.edges if "i" not in e]
    nx.draw_networkx_edges(G, pos, edgelist=other, ax=ax, edge_color=GRID, width=2)
    nx.draw_networkx_edges(G, pos, edgelist=[("i", "d1")], ax=ax, edge_color=MUTED, width=2,
                           style="dashed")
    nx.draw_networkx_edges(G, pos, edgelist=i_to_c, ax=ax, edge_color=INK, width=3)
    nx.draw_networkx_nodes(G, pos, nodelist=C, ax=ax, node_color=C_FILL, node_size=520,
                           edgecolors=fg.SURFACE, linewidths=2)
    nx.draw_networkx_nodes(G, pos, nodelist=D, ax=ax, node_color=D_FILL, node_size=520,
                           edgecolors=fg.SURFACE, linewidths=2)
    nx.draw_networkx_nodes(G, pos, nodelist=["i"], ax=ax, node_color=fg.SURFACE, node_size=700,
                           edgecolors=INK, linewidths=2.5)
    ax.text(*pos["i"], "i", ha="center", va="center", fontsize=14, fontweight="bold", color=INK)
    ax.text(-2.1, 2.3, "community C", ha="center", fontsize=11, fontweight="bold", color=INK)
    ax.text(1.75, 0.95, "community D", ha="center", fontsize=11, fontweight="bold", color=INK)
    ax.annotate(f"3 links into C\n$k_{{i,in}} = {v['k_in']:g}$", xy=(-0.6, 1.25),
                xytext=(0.55, 2.1), ha="left", fontsize=10, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
    ax.margins(0.08)
    ax.axis("off")

    # right: formula + worked numbers
    tx = fig.add_axes([0.50, 0.10, 0.49, 0.74])
    tx.axis("off")
    tx.text(0, 0.93, "Gain from moving node $i$ into community $C$", fontsize=12,
            fontweight="bold", color=INK, transform=tx.transAxes)
    tx.text(0, 0.74, r"$\Delta Q \;=\; \dfrac{k_{i,in}}{m} \;-\; \gamma\,\dfrac{\Sigma_{tot}\,k_i}{2m^2}$",
            fontsize=22, color=INK, transform=tx.transAxes)
    defs = [
        (r"$k_{i,in}$", "weight of links from $i$ into $C$  (gain: joining $C$ keeps these inside)"),
        (r"$\Sigma_{tot}$", "total weight of all nodes already in $C$  (cost: big, busy $C$)"),
        (r"$k_i$", "total weight of node $i$"),
        (r"$m$", r"total edge weight of the whole graph;   $\gamma$ = resolution"),
    ]
    for r, (sym, txt) in enumerate(defs):
        y = 0.56 - r * 0.075
        tx.text(0.0, y, sym, fontsize=12, color=INK, transform=tx.transAxes)
        tx.text(0.09, y, txt, fontsize=10.5, color=INK_2, transform=tx.transAxes)

    tx.text(0, 0.21, f"Example (γ = 1):   m = {v['m']:g},  k$_i$ = {v['k_i']:g}", fontsize=11,
            color=INK, transform=tx.transAxes)
    tx.text(0, 0.12,
            f"into C:   {v['k_in']:g}/{v['m']:g} − ({v['s_tot']:g}·{v['k_i']:g})/(2·{v['m']:g}²)"
            f"  =  {dq_c:+.3f}", fontsize=11, color=INK, transform=tx.transAxes)
    tx.text(0, 0.04,
            f"into D:   {vd['k_in']:g}/{vd['m']:g} − ({vd['s_tot']:g}·{vd['k_i']:g})/(2·{vd['m']:g}²)"
            f"  =  {dq_d:+.3f}", fontsize=11, color=INK, transform=tx.transAxes)
    best = "C" if dq_c > dq_d else "D"
    tx.text(0, -0.06, f"So Louvain moves $i$ into {best} (largest positive ΔQ), then repeats for every node,\n"
            "merges each community into a single node, and starts again.",
            fontsize=10, color=INK_2, transform=tx.transAxes, style="italic")

    fig.suptitle("Louvain: when does a node join a community?", x=0.02, y=0.97, ha="left",
                 fontsize=14, fontweight="bold")
    out = ROOT / "outputs" / "figures" / "louvain_delta_q.png"
    fig.savefig(out, dpi=170)
    print(f"ΔQ(C) = {dq_c:.4f}, ΔQ(D) = {dq_d:.4f}  |  {v}  {vd}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
