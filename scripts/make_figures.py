"""Generate the presentation figures into outputs/figures/.

Run from the repository root, after notebooks/listening_communities.ipynb has
written outputs/partitions.csv:

    .venv/bin/python scripts/make_figures.py

Figures (coarse level):
    01_tag_communities.png      community sizes + top artists, tag-based
    02_listen_communities.png   community sizes + top artists, listening-based
    03_tag_network.png          community-level network, tag-based
    04_listen_network.png       community-level network, listening-based
    05_jaccard_tag_vs_listen.png  overlap heatmap between the two partitions
    06_communities_side_by_side.png  tag and listening communities side by side
    07_sankey_tag_to_listen.png artists flowing from tag to listening communities

Colors: tag-based = blue, listening-based = orange, in every figure.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import clustering as cl  # noqa: E402
import data  # noqa: E402
import figures as fg  # noqa: E402
import matrix as mx  # noqa: E402
import pipeline  # noqa: E402

K_NN = 15
LISTEN_WEIGHTING = "log"


def main():
    out = ROOT / "outputs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    parts = pd.read_csv(ROOT / "outputs" / "partitions.csv")

    d = data.load_clean(verbose=False)
    F = pipeline.tag_features(d, cache_dir=ROOT / "outputs" / "cache", verbose=False)
    if not np.array_equal(F["artist_ids"], parts["artistID"].to_numpy()):
        sys.exit("partitions.csv was built on a different artist set; re-run the listening notebook.")
    X, tags, names, pop = F["X"], F["tag_names"], F["names"], F["listeners"]

    tag_lab = parts["tag_coarse"].to_numpy()
    lis_lab = parts["listen_coarse"].to_numpy()
    tag_info = fg.community_names(X, tag_lab, tags, names, pop)
    lis_info = fg.community_names(X, lis_lab, tags, names, pop)

    n_art = len(parts)
    fg.community_overview(
        tag_info, "Tag-based artist communities",
        f"{n_art:,} artists grouped by the tags users gave them (Louvain on a k-NN tag-similarity graph). "
        "Names = top tags.",
        out / "01_tag_communities.png", color=fg.TAG_COLOR)
    fg.community_overview(
        lis_info, "Listening-based artist communities",
        f"{n_art:,} artists grouped by shared listeners (Louvain on a k-NN listening-similarity graph). "
        "Names = top tags, for reading only.",
        out / "02_listen_communities.png", color=fg.LISTEN_COLOR)

    G_tag = cl.knn_graph(X, k=K_NN)
    G_lis = cl.knn_graph(mx.listening_matrix(d["user_artists"], F["artist_ids"], LISTEN_WEIGHTING), k=K_NN)
    fg.community_network(
        G_tag, tag_lab, tag_info, "How tag-based communities connect",
        "Node area = number of artists; edge width = similarity links between communities "
        "(each community's 2 strongest shown).",
        out / "03_tag_network.png", color=fg.TAG_COLOR)
    fg.community_network(
        G_lis, lis_lab, lis_info, "How listening-based communities connect",
        "Node area = number of artists; edge width = shared-listener links between communities "
        "(each community's 2 strongest shown).",
        out / "04_listen_network.png", color=fg.LISTEN_COLOR)

    # Figures 5-7: listening communities are numbered by size (1 = largest)
    # instead of named by tags, since tags were not used to build them.
    ranked = sorted(lis_info, key=lambda c: -lis_info[c][2])
    lis_numbered = {c: (f"Community {i}", lis_info[c][1], lis_info[c][2])
                    for i, c in enumerate(ranked, start=1)}

    J = fg.jaccard_heatmap(
        tag_lab, lis_lab, tag_info, lis_numbered,
        "Do tags and listening produce the same communities?",
        "Jaccard overlap of artist sets, 10 largest communities in each view. "
        "Columns reordered so best matches sit on the diagonal.",
        out / "05_jaccard_tag_vs_listen.png")
    print(f"best-matched pairs: mean Jaccard {np.diag(J).mean():.2f}")

    fg.side_by_side_bars(
        tag_lab, lis_lab, tag_info, lis_numbered,
        "Artist communities from tags and from listening",
        "Each side sorted by community size. Bar = number of artists. Tag communities are named "
        "by their top tags; listening communities are numbered by size.",
        out / "06_communities_side_by_side.png")

    fg.sankey(
        tag_lab, lis_lab, tag_info, lis_numbered,
        "How artists move from tag communities to listening communities",
        "Block height = number of artists; ribbon width = artists shared by the two communities "
        "(flows under 8 artists not drawn).",
        out / "07_sankey_tag_to_listen.png")
    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()
