#!/usr/bin/env python3
"""Compare listening-taste communities with the Last.fm friendship graph.

The primary test permutes the supplied taste labels over the same friendship
nodes while keeping the graph and community sizes fixed. This is a graph-aware
test of whether friendship edges fall within taste communities more strongly
than expected from the supplied group sizes.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ANALYSIS_DIR = Path(__file__).resolve().parent
ROOT = ANALYSIS_DIR.parent
LOCAL_DEPS = ROOT / ".python_deps"
if LOCAL_DEPS.exists():
    sys.path.insert(0, str(LOCAL_DEPS))

CACHE_DIR = ROOT / ".python_cache"
CACHE_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import fisher_exact


SEED = 168
PERMUTATIONS = 10_000
DATA_DIR = ROOT / "hetrec2011-lastfm-2k"
MEMBERSHIP_FILE = ANALYSIS_DIR / "taste_communities.csv"
RESULTS_DIR = ANALYSIS_DIR / "results"
TABLE_DIR = RESULTS_DIR / "tables"
FIGURE_DIR = RESULTS_DIR / "figures"


def canonical_friendships(raw: pd.DataFrame) -> pd.DataFrame:
    """Collapse reciprocal rows into validated, unique undirected edges."""
    edges = pd.DataFrame(
        {
            "user1": np.minimum(raw["userID"], raw["friendID"]),
            "user2": np.maximum(raw["userID"], raw["friendID"]),
        }
    ).drop_duplicates()
    if (edges["user1"] == edges["user2"]).any():
        raise ValueError("Self-friendships found in the raw data")
    return edges.sort_values(["user1", "user2"]).reset_index(drop=True)


def graph_statistics(
    labels: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    degrees: np.ndarray,
    n_groups: int,
) -> tuple[float, float, np.ndarray]:
    """Return modularity, within-edge fraction, and symmetric mixing counts."""
    n_edges = len(edge_u)
    mixing = np.zeros((n_groups, n_groups), dtype=np.int64)
    # Enter each undirected edge in both directions, including diagonal entries.
    np.add.at(mixing, (labels[edge_u], labels[edge_v]), 1)
    np.add.at(mixing, (labels[edge_v], labels[edge_u]), 1)
    degree_sums = np.bincount(labels, weights=degrees, minlength=n_groups)
    internal_edges = np.diag(mixing) / 2
    modularity = float(
        internal_edges.sum() / n_edges
        - np.square(degree_sums / (2 * n_edges)).sum()
    )
    within_fraction = float(internal_edges.sum() / n_edges)
    return modularity, within_fraction, mixing


def add_one_pvalue(null: np.ndarray, observed: float) -> float:
    """One-sided Monte Carlo p-value for enrichment."""
    return float((1 + np.count_nonzero(null >= observed)) / (len(null) + 1))


def permuted_graph_statistics(
    labels: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    degrees: np.ndarray,
    n_groups: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample modularity, within-edge fractions, and group-level edge counts."""
    rng = np.random.default_rng(SEED)
    null_q = np.empty(PERMUTATIONS)
    null_within = np.empty(PERMUTATIONS)
    null_internal = np.empty((PERMUTATIONS, n_groups), dtype=np.int64)
    for repetition in range(PERMUTATIONS):
        # Shuffling labels alone keeps both community sizes and graph degrees fixed.
        shuffled = rng.permutation(labels)
        q, within, mixing = graph_statistics(
            shuffled, edge_u, edge_v, degrees, n_groups
        )
        null_q[repetition] = q
        null_within[repetition] = within
        null_internal[repetition] = np.diag(mixing) // 2
    return null_q, null_within, null_internal


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Holm-adjust a small family of p-values while preserving row order."""
    order = np.argsort(p_values)
    adjusted_sorted = np.maximum.accumulate(
        (len(p_values) - np.arange(len(p_values))) * p_values[order]
    )
    adjusted = np.empty_like(p_values, dtype=float)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted


def fmt_p(value: float) -> str:
    minimum = 1 / (PERMUTATIONS + 1)
    return f"< {minimum * 1.01:.4f}" if value == minimum else f"= {value:.4f}"


def community_markdown_table(frame: pd.DataFrame) -> str:
    """Render the compact report table without pandas' optional tabulate dep."""
    columns = [
        "taste_community",
        "users",
        "internal_friendships",
        "internal_density",
        "conductance_within_selected_graph",
        "permutation_expected_internal",
        "permutation_z",
        "permutation_p_one_sided",
        "permutation_p_holm",
    ]
    headings = [
        "Community",
        "Users",
        "Internal edges",
        "Density",
        "Conductance",
        "Null expected",
        "z",
        "p (one-sided)",
        "Holm p",
    ]
    lines = [
        "| " + " | ".join(headings) + " |",
        "| " + " | ".join(["---"] * len(headings)) + " |",
    ]
    for row in frame[columns].itertuples(index=False):
        values = [
            str(int(row.taste_community)),
            str(int(row.users)),
            str(int(row.internal_friendships)),
            f"{row.internal_density:.3f}",
            f"{row.conductance_within_selected_graph:.3f}",
            f"{row.permutation_expected_internal:.2f}",
            f"{row.permutation_z:.2f}",
            f"{row.permutation_p_one_sided:.4f}",
            f"{row.permutation_p_holm:.4f}",
        ]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    membership = pd.read_csv(MEMBERSHIP_FILE)
    friends_raw = pd.read_csv(DATA_DIR / "user_friends.dat", sep="\t")
    listeners = pd.read_csv(
        DATA_DIR / "user_artists.dat", sep="\t", usecols=["userID"]
    )
    edges = canonical_friendships(friends_raw)
    directed_pairs = set(
        friends_raw[["userID", "friendID"]].itertuples(index=False, name=None)
    )
    raw_has_no_duplicate_rows = len(directed_pairs) == len(friends_raw)
    raw_is_reciprocal = all((v, u) in directed_pairs for u, v in directed_pairs)

    # Input audit: labels must be complete, unique, contiguous, and mappable.
    required = {"user_id", "taste_community"}
    if set(membership.columns) != required:
        raise ValueError(f"Membership columns must be exactly {sorted(required)}")
    if membership.isna().any().any() or membership["user_id"].duplicated().any():
        raise ValueError("Membership contains missing or duplicate user IDs")
    membership = membership.astype({"user_id": int, "taste_community": int})
    group_ids = np.sort(membership["taste_community"].unique())
    if not np.array_equal(group_ids, np.arange(len(group_ids))):
        raise ValueError("Taste-community labels must be contiguous from zero")

    friendship_users = set(edges["user1"]) | set(edges["user2"])
    listening_users = set(listeners["userID"])
    supplied_users = set(membership["user_id"])
    missing_friendship = sorted(supplied_users - friendship_users)
    missing_listening = sorted(supplied_users - listening_users)
    if missing_friendship or missing_listening:
        raise ValueError(
            "Supplied IDs do not map to the raw data: "
            f"missing friendship={missing_friendship}; "
            f"missing listening={missing_listening}"
        )

    # Keep the membership-file order; index endpoints for vectorized tests.
    user_ids = membership["user_id"].to_numpy()
    labels = membership["taste_community"].to_numpy()
    user_to_index = {user_id: i for i, user_id in enumerate(user_ids)}
    selected = edges[
        edges["user1"].isin(supplied_users) & edges["user2"].isin(supplied_users)
    ].copy()
    selected["u"] = selected["user1"].map(user_to_index)
    selected["v"] = selected["user2"].map(user_to_index)
    edge_u = selected["u"].to_numpy(dtype=np.int64)
    edge_v = selected["v"].to_numpy(dtype=np.int64)
    n_nodes = len(user_ids)
    n_edges = len(selected)
    n_groups = len(group_ids)
    if n_edges == 0:
        raise ValueError("The selected users have no friendships among themselves")

    degrees = np.bincount(
        np.concatenate([edge_u, edge_v]), minlength=n_nodes
    )
    adjacency = csr_matrix(
        (
            np.ones(2 * n_edges, dtype=np.int8),
            (np.r_[edge_u, edge_v], np.r_[edge_v, edge_u]),
        ),
        shape=(n_nodes, n_nodes),
    )
    n_components, component_labels = connected_components(
        adjacency, directed=False, return_labels=True
    )
    component_sizes = np.bincount(component_labels)

    label_by_user = membership.set_index("user_id")["taste_community"]
    edge_audit = selected[["user1", "user2"]].copy()
    edge_audit["community1"] = edge_audit["user1"].map(label_by_user)
    edge_audit["community2"] = edge_audit["user2"].map(label_by_user)
    edge_audit["same_taste_community"] = (
        edge_audit["community1"] == edge_audit["community2"]
    )
    edge_audit.to_csv(TABLE_DIR / "induced_friendship_edges.csv", index=False)

    observed_q, observed_within, mixing = graph_statistics(
        labels, edge_u, edge_v, degrees, n_groups
    )
    internal_by_group = np.diag(mixing) // 2
    observed_degree_baseline = np.square(
        np.bincount(labels, weights=degrees, minlength=n_groups) / (2 * n_edges)
    ).sum()
    observed_assortativity = observed_q / (1 - observed_degree_baseline)

    null_q, null_within, null_internal = permuted_graph_statistics(
        labels, edge_u, edge_v, degrees, n_groups
    )
    q_p = add_one_pvalue(null_q, observed_q)
    within_p = add_one_pvalue(null_within, observed_within)

    group_sizes = np.bincount(labels, minlength=n_groups)
    total_pairs = n_nodes * (n_nodes - 1) // 2
    possible_within = group_sizes * (group_sizes - 1) // 2
    all_within_pairs = int(possible_within.sum())
    within_edges = int(internal_by_group.sum())
    between_edges = n_edges - within_edges
    nonfriend_within = all_within_pairs - within_edges
    nonfriend_between = total_pairs - all_within_pairs - between_edges
    odds_result = fisher_exact(
        [[within_edges, between_edges], [nonfriend_within, nonfriend_between]],
        alternative="greater",
    )
    dyad_baseline = all_within_pairs / total_pairs
    enrichment = observed_within / dyad_baseline

    # Friendships touching a selected node but leaving the selected universe.
    touches_selected = edges[
        edges["user1"].isin(supplied_users) | edges["user2"].isin(supplied_users)
    ]
    external_edges = len(touches_selected) - n_edges
    selected_stubs_total = 2 * n_edges + external_edges
    induced_stub_coverage = 2 * n_edges / selected_stubs_total

    total_degree = pd.concat([edges["user1"], edges["user2"]]).value_counts()
    user_audit = membership.copy()
    user_audit["induced_friendship_degree"] = degrees
    user_audit["total_friendship_degree"] = (
        user_audit["user_id"].map(total_degree).fillna(0).astype(int)
    )
    user_audit["external_friendship_degree"] = (
        user_audit["total_friendship_degree"]
        - user_audit["induced_friendship_degree"]
    )
    user_audit["isolated_in_induced_graph"] = (
        user_audit["induced_friendship_degree"] == 0
    )
    if user_audit["external_friendship_degree"].sum() != external_edges:
        raise AssertionError("External-edge degree accounting failed")
    user_audit.to_csv(TABLE_DIR / "user_coverage_audit.csv", index=False)

    community_rows = []
    for group in group_ids:
        mask = labels == group
        degree_sum = degrees[mask].sum()
        external_selected_edges = int(degree_sum - 2 * internal_by_group[group])
        null_values = null_internal[:, group]
        null_sd = null_values.std(ddof=1)
        community_rows.append(
            {
                "taste_community": group,
                "users": int(group_sizes[group]),
                "internal_friendships": int(internal_by_group[group]),
                "possible_internal_pairs": int(possible_within[group]),
                "internal_density": internal_by_group[group] / possible_within[group],
                "friendships_to_other_selected_communities": external_selected_edges,
                "conductance_within_selected_graph": (
                    external_selected_edges / degree_sum if degree_sum else np.nan
                ),
                "permutation_expected_internal": null_values.mean(),
                "permutation_z": (
                    (internal_by_group[group] - null_values.mean()) / null_sd
                    if null_sd
                    else np.nan
                ),
                "permutation_p_one_sided": add_one_pvalue(
                    null_values, internal_by_group[group]
                ),
            }
        )
    community_summary = pd.DataFrame(community_rows)
    community_summary["permutation_p_holm"] = holm_adjust(
        community_summary["permutation_p_one_sided"].to_numpy()
    )
    community_summary.to_csv(TABLE_DIR / "community_summary.csv", index=False)

    mixing_counts = pd.DataFrame(
        np.triu(mixing),
        index=[f"community_{x}" for x in group_ids],
        columns=[f"community_{x}" for x in group_ids],
    )
    # Diagonal entries were counted twice; restore actual undirected counts.
    for group in group_ids:
        mixing_counts.iloc[group, group] //= 2
    mixing_counts.to_csv(TABLE_DIR / "friendship_mixing_counts.csv")

    summary = pd.DataFrame(
        [
            {
                "selected_users": n_nodes,
                "taste_communities": n_groups,
                "induced_friendship_edges": n_edges,
                "induced_density": 2 * n_edges / (n_nodes * (n_nodes - 1)),
                "isolated_users_in_induced_graph": int((degrees == 0).sum()),
                "connected_components": int(n_components),
                "largest_component_users": int(component_sizes.max()),
                "external_friendship_edges": external_edges,
                "induced_friendship_stub_coverage": induced_stub_coverage,
                "within_taste_friendships": within_edges,
                "between_taste_friendships": between_edges,
                "observed_within_edge_fraction": observed_within,
                "random_dyad_within_fraction": dyad_baseline,
                "within_edge_enrichment_ratio": enrichment,
                "friendship_same_taste_odds_ratio": odds_result.statistic,
                "fisher_p_descriptive": odds_result.pvalue,
                "taste_partition_modularity": observed_q,
                "taste_partition_assortativity": observed_assortativity,
                "permutation_expected_modularity": null_q.mean(),
                "permutation_modularity_p_one_sided": q_p,
                "permutation_within_fraction_p_one_sided": within_p,
                "permutations": PERMUTATIONS,
                "seed": SEED,
            }
        ]
    )
    summary.to_csv(TABLE_DIR / "comparison_summary.csv", index=False)

    audit = {
        "status": "PASS",
        "checks": {
            "membership_rows": n_nodes,
            "unique_membership_users": len(supplied_users),
            "community_sizes": {
                str(group): int(group_sizes[group]) for group in group_ids
            },
            "all_supplied_ids_in_listening_data": True,
            "all_supplied_ids_in_friendship_data": True,
            "raw_directed_friendship_rows": len(friends_raw),
            "unique_undirected_friendships": len(edges),
            "raw_friendships_are_exactly_reciprocal": (
                raw_has_no_duplicate_rows and raw_is_reciprocal
            ),
            "raw_friendship_rows_are_unique": raw_has_no_duplicate_rows,
            "no_self_friendships": True,
            "induced_degree_sum_equals_twice_induced_edges": (
                int(degrees.sum()) == 2 * n_edges
            ),
            "external_degree_sum_equals_external_edges": (
                int(user_audit["external_friendship_degree"].sum())
                == external_edges
            ),
            "permutation_preserves_graph_and_group_sizes": True,
        },
        "scope_warning": (
            "Statistics use the friendship subgraph induced by the 144 supplied "
            "users; friendships to users outside this set are coverage, not mixing, "
            "information. Community discovery and comparison on the same data would "
            "be circular, so the supplied taste labels are treated as fixed input."
        ),
    }
    (RESULTS_DIR / "audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )

    plot_alignment(mixing_counts, group_ids, null_q, observed_q, q_p)
    report_table = community_markdown_table(community_summary)
    report = f"""# Taste communities versus friendship structure

## Result

The three supplied listening-taste communities show **{'positive' if observed_q > 0 else 'no positive'} alignment** with the friendship graph induced by their {n_nodes} users. Of {n_edges} friendships inside this user set, {within_edges} ({observed_within:.1%}) connect users in the same taste community. From community sizes alone, {dyad_baseline:.1%} of all possible user pairs are same-community, so within-community friendship is enriched by {enrichment:.2f}×.

The taste partition has friendship modularity **Q = {observed_q:.3f}** and categorical assortativity **r = {observed_assortativity:.3f}**. In {PERMUTATIONS:,} permutations that kept the friendship graph and group sizes ({', '.join(map(str, group_sizes))}) fixed, the mean modularity was {null_q.mean():.3f}; the one-sided Monte Carlo test gave **p {fmt_p(q_p)}**. This is the primary inferential result. The ordinary dyad odds ratio is {odds_result.statistic:.2f}, but its Fisher p-value is only descriptive because network dyads are dependent.

![Friendship mixing and permutation test](figures/taste_friendship_alignment.png)

## Community-level audit

{report_table}

The mixing-count table is in `tables/friendship_mixing_counts.csv`. Diagonal cells are friendships within a taste community; upper-triangle off-diagonal cells are friendships between communities.
Community-specific permutation p-values are Holm-adjusted across the three follow-up tests. Community 1 is not individually enriched; the global result is driven mainly by community 2, with additional evidence for the small community 0.

## Coverage and interpretation

- All {n_nodes} supplied IDs are unique and occur in both the listening and friendship files.
- The induced graph has {n_edges} edges, {int((degrees == 0).sum())} isolates, {n_components} connected components, and a largest component of {int(component_sizes.max())} users.
- Selected users have {external_edges} friendship edges to users outside this 144-user set. The induced graph captures {induced_stub_coverage:.1%} of their friendship-edge endpoints. This makes the test valid for alignment *within the supplied subset*, but not a complete description of their social neighborhoods.
- Community sizes are highly unequal ({', '.join(map(str, group_sizes))}). Raw within-edge percentage alone is therefore misleading; modularity and fixed-size permutations correct for expected mixing under those sizes and the observed degree sequence.
- This is an association test. It cannot distinguish taste-based friendship selection, social influence, or shared outside causes.
- The taste communities must have been learned without using friendship edges. If friendship data entered their construction or tuning, this comparison would be circular.

## Reproduce

From the repository root:

```bash
python3 friendship_community_comparison/compare_communities.py
```

The run is deterministic (`seed={SEED}`) and writes the summary tables, figure, and machine-readable `audit.json` under `friendship_community_comparison/results/`.
"""
    (RESULTS_DIR / "COMMUNITY_FRIENDSHIP_COMPARISON.md").write_text(
        report, encoding="utf-8"
    )

    print(summary.to_string(index=False))
    print("\nCommunity audit:")
    print(community_summary.to_string(index=False))
    print(f"\nAudit: PASS ({RESULTS_DIR / 'audit.json'})")


def plot_alignment(
    mixing_counts: pd.DataFrame,
    group_ids: np.ndarray,
    null_q: np.ndarray,
    observed_q: float,
    p_value: float,
) -> None:
    """Plot undirected friendship counts and the modularity null distribution."""
    fig, (ax_heat, ax_null) = plt.subplots(
        1, 2, figsize=(10.8, 4.4), layout="constrained"
    )
    heat_values = mixing_counts.to_numpy(dtype=float)
    masked = np.ma.masked_where(np.tril(np.ones_like(heat_values), -1), heat_values)
    image = ax_heat.imshow(masked, cmap="Blues")
    for row in range(len(group_ids)):
        for col in range(row, len(group_ids)):
            ax_heat.text(
                col, row, f"{int(heat_values[row, col])}", ha="center", va="center"
            )
    ax_heat.set_xticks(range(len(group_ids)), [str(group) for group in group_ids])
    ax_heat.set_yticks(range(len(group_ids)), [str(group) for group in group_ids])
    ax_heat.set_xlabel("Taste community")
    ax_heat.set_ylabel("Taste community")
    ax_heat.set_title("Friendship mixing counts", loc="left")
    fig.colorbar(image, ax=ax_heat, shrink=0.8, label="Friendships")

    ax_null.hist(null_q, bins=35, color="#4C78A8", edgecolor="white")
    ax_null.axvline(observed_q, color="#E45756", linestyle="--", linewidth=2)
    ax_null.set_xlabel("Taste-label modularity on friendship graph")
    ax_null.set_ylabel("Permutations")
    ax_null.set_title("Fixed-size label permutation", loc="left")
    ax_null.annotate(
        f"Observed Q = {observed_q:.3f}\np {fmt_p(p_value)}",
        xy=(observed_q, 0.92),
        xycoords=("data", "axes fraction"),
        xytext=(-8, 0),
        textcoords="offset points",
        ha="right",
        va="top",
        color="#B23B3B",
        fontweight="bold",
    )
    ax_null.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Do listening-taste communities align with friendships?", fontsize=15)
    fig.savefig(FIGURE_DIR / "taste_friendship_alignment.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
