#!/usr/bin/env python3
"""Friendship-taste homophily analysis for HetRec 2011 Last.fm.

Run from the repository root:
    python3 friendship_homophily/friendship_homophily.py

The script implements the complete pipeline in Python:
  * TF-IDF artist-tag profiles
  * log-weighted semantic user profiles
  * three direct-listening robustness profiles
  * degree/activity-stratified non-friend matching
  * paired bootstrap intervals and node-label permutation tests
  * CSV tables and publication-ready figures
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# The repository-local dependency directory makes this script runnable without
# modifying the user's global Python environment.
ANALYSIS_DIR = Path(__file__).resolve().parent
ROOT = ANALYSIS_DIR.parent
LOCAL_DEPS = ROOT / ".python_deps"
if LOCAL_DEPS.exists():
    sys.path.insert(0, str(LOCAL_DEPS))

PYTHON_CACHE = ROOT / ".python_cache"
PYTHON_CACHE.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(PYTHON_CACHE / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(PYTHON_CACHE))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import gaussian_kde


SEED = 168
BOOTSTRAP_REPETITIONS = 2_000
PERMUTATION_REPETITIONS = 1_000

DATA_DIR = ROOT / "hetrec2011-lastfm-2k"
TABLE_DIR = ANALYSIS_DIR / "results" / "tables"
FIGURE_DIR = ANALYSIS_DIR / "results" / "figures"


def row_l2_normalize(matrix: sparse.spmatrix) -> sparse.csr_matrix:
    """Return a CSR matrix whose nonzero rows have Euclidean norm one."""
    matrix = matrix.tocsr()
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    inverse = np.zeros_like(norms, dtype=float)
    np.divide(1.0, norms, out=inverse, where=norms != 0)
    return sparse.diags(inverse) @ matrix


def quantile_bins(values: np.ndarray, groups: int = 10) -> np.ndarray:
    """Create quantile bins without separating observations with equal values."""
    probabilities = np.linspace(0, 1, groups + 1)
    breaks = np.unique(
        np.quantile(values, probabilities, method="averaged_inverted_cdf")
    )
    inner_breaks = breaks[1:-1]
    return np.searchsorted(inner_breaks, values, side="right")


def pair_codes(u: np.ndarray, v: np.ndarray, n_users: int) -> np.ndarray:
    """Encode an ordered-index pair u < v as one integer."""
    return u.astype(np.int64) * n_users + v


def stratum_pair_codes(
    u: np.ndarray, v: np.ndarray, node_strata: np.ndarray, n_strata: int
) -> np.ndarray:
    """Encode the unordered pair of endpoint matching strata."""
    first = node_strata[u]
    second = node_strata[v]
    low = np.minimum(first, second)
    high = np.maximum(first, second)
    return low.astype(np.int64) * n_strata + high


def match_nonfriends(
    friend_u: np.ndarray,
    friend_v: np.ndarray,
    node_strata: np.ndarray,
    n_users: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Match every friend dyad to a non-friend dyad in the same stratum pair."""
    all_u, all_v = np.triu_indices(n_users, k=1)
    friend_code = pair_codes(friend_u, friend_v, n_users)
    is_friend = np.isin(pair_codes(all_u, all_v, n_users), friend_code)
    nonfriend_u = all_u[~is_friend]
    nonfriend_v = all_v[~is_friend]

    n_strata = int(node_strata.max()) + 1
    friend_keys = stratum_pair_codes(
        friend_u, friend_v, node_strata, n_strata
    )
    candidate_keys = stratum_pair_codes(
        nonfriend_u, nonfriend_v, node_strata, n_strata
    )

    # Sort candidates once, then retrieve each stratum as a contiguous slice.
    candidate_order = np.argsort(candidate_keys, kind="stable")
    sorted_keys = candidate_keys[candidate_order]
    unique_keys, starts, counts = np.unique(
        sorted_keys, return_index=True, return_counts=True
    )
    candidate_slices = {
        int(key): candidate_order[start : start + count]
        for key, start, count in zip(unique_keys, starts, counts)
    }

    matched_u = np.empty_like(friend_u)
    matched_v = np.empty_like(friend_v)
    replacement_strata = 0

    for key in np.unique(friend_keys):
        friend_rows = np.flatnonzero(friend_keys == key)
        candidates = candidate_slices.get(int(key))
        if candidates is None or len(candidates) == 0:
            raise RuntimeError(f"No non-friend candidates for stratum pair {key}")
        replace = len(candidates) < len(friend_rows)
        replacement_strata += int(replace)
        selected = rng.choice(candidates, size=len(friend_rows), replace=replace)
        matched_u[friend_rows] = nonfriend_u[selected]
        matched_v[friend_rows] = nonfriend_v[selected]

    return matched_u, matched_v, replacement_strata


def bootstrap_mean_interval(
    differences: np.ndarray,
    repetitions: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Paired dyad-bootstrap percentile interval for a mean difference."""
    n = len(differences)
    estimates = np.empty(repetitions)
    for repetition in range(repetitions):
        indices = rng.integers(0, n, size=n)
        estimates[repetition] = differences[indices].mean()
    return tuple(np.quantile(estimates, [0.025, 0.975]))


def standardized_mean_difference(x: np.ndarray, y: np.ndarray) -> float:
    """Scale the mean difference by the pooled endpoint standard deviation."""
    pooled_sd = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
    return float((x.mean() - y.mean()) / pooled_sd)


def permuted_similarity_gaps(
    similarity: np.ndarray,
    friend_u: np.ndarray,
    friend_v: np.ndarray,
    matched_u: np.ndarray,
    matched_v: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Reassign whole profiles while keeping the two pair lists fixed."""
    gaps = np.empty(PERMUTATION_REPETITIONS)
    for repetition in range(PERMUTATION_REPETITIONS):
        # Use the same reassigned profile wherever a user appears in either list.
        reassigned = rng.permutation(similarity.shape[0])
        shuffled_friends = similarity[reassigned[friend_u], reassigned[friend_v]]
        shuffled_matches = similarity[reassigned[matched_u], reassigned[matched_v]]
        gaps[repetition] = shuffled_friends.mean() - shuffled_matches.mean()
    return gaps


def plot_permutation_test(
    shuffled_gaps: np.ndarray,
    observed_gap: float,
    exceedances: int,
    p_value: float,
) -> None:
    """Show the primary test's shuffled and observed mean similarity gaps."""
    fig, (zoom, full) = plt.subplots(
        1, 2, figsize=(10.6, 4.2), sharey=True, layout="constrained"
    )
    fig.suptitle("Permutation test for log-weighted tag profiles", fontsize=16)
    fig.supxlabel(
        "Mean cosine similarity of friends − mean cosine similarity of matched non-friends",
        fontsize=11,
    )
    bins = np.histogram_bin_edges(shuffled_gaps, bins=24)
    for ax in (zoom, full):
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)

    zoom.hist(shuffled_gaps, bins=bins, color="#4C78A8", edgecolor="white")
    zoom.set_title("Shuffled gaps up close", loc="left")
    zoom.set_ylabel("Number of shuffles")
    full.hist(shuffled_gaps, bins=bins, color="#4C78A8")
    full.set_title("Shuffled and observed gaps", loc="left")
    full.axvline(observed_gap, color="#C45C0A", linestyle="--", linewidth=2)
    full.annotate(
        f"Observed {observed_gap:+.3f}",
        xy=(observed_gap, 0.94),
        xycoords=("data", "axes fraction"),
        xytext=(-8, 0),
        textcoords="offset points",
        ha="right",
        va="top",
        color="#A74B08",
        fontweight="bold",
    )
    full.text(
        0.51,
        0.5,
        f"{exceedances:,} of {len(shuffled_gaps):,} shuffles reached\n"
        f"or exceeded the observed gap\nOne-sided $p \\approx {p_value:.6f}$",
        transform=full.transAxes,
        ha="center",
        va="center",
        linespacing=1.5,
    )
    fig.savefig(FIGURE_DIR / "semantic_permutation_test.png", dpi=300)
    plt.close(fig)


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    print("Loading data...")
    user_artists = pd.read_csv(DATA_DIR / "user_artists.dat", sep="\t")
    friends_raw = pd.read_csv(DATA_DIR / "user_friends.dat", sep="\t")
    tagged = pd.read_csv(DATA_DIR / "user_taggedartists.dat", sep="\t")

    user_ids = np.sort(user_artists["userID"].unique())
    artist_ids = np.sort(user_artists["artistID"].unique())
    user_to_index = {user_id: i for i, user_id in enumerate(user_ids)}
    artist_to_index = {artist_id: i for i, artist_id in enumerate(artist_ids)}
    n_users = len(user_ids)
    n_artists = len(artist_ids)

    user_artists["u"] = user_artists["userID"].map(user_to_index)
    user_artists["a"] = user_artists["artistID"].map(artist_to_index)

    # Collapse reciprocal directed records into unique undirected friendships.
    friends = pd.DataFrame(
        {
            "user1": np.minimum(friends_raw["userID"], friends_raw["friendID"]),
            "user2": np.maximum(friends_raw["userID"], friends_raw["friendID"]),
        }
    ).drop_duplicates()
    friends = friends.loc[friends["user1"] != friends["user2"]].reset_index(drop=True)
    friends["u"] = friends["user1"].map(user_to_index)
    friends["v"] = friends["user2"].map(user_to_index)
    if friends[["u", "v"]].isna().any().any() or len(friends) != 12_717:
        raise ValueError("Friendship validation failed")
    friend_u = friends["u"].to_numpy(dtype=np.int64)
    friend_v = friends["v"].to_numpy(dtype=np.int64)

    # User-level matching variables.
    degree = np.bincount(
        np.concatenate([friend_u, friend_v]), minlength=n_users
    )
    activity = (
        user_artists.groupby("u")
        .agg(total_plays=("weight", "sum"), artists_listened=("artistID", "nunique"))
        .reindex(range(n_users))
    )
    total_plays = activity["total_plays"].to_numpy()
    artists_listened = activity["artists_listened"].to_numpy()

    degree_bin = quantile_bins(degree)
    activity_bin = quantile_bins(np.log1p(total_plays))
    unique_joint_labels, node_strata = np.unique(
        np.column_stack([degree_bin, activity_bin]), axis=0, return_inverse=True
    )

    # All profiles share the same user indices so either pair list can index them.
    shape = (n_users, n_artists)
    user_index = user_artists["u"].to_numpy()
    artist_index = user_artists["a"].to_numpy()
    weights = user_artists["weight"].to_numpy(dtype=float)
    W_raw = sparse.csr_matrix((weights, (user_index, artist_index)), shape=shape)
    W_log = sparse.csr_matrix(
        (np.log1p(weights), (user_index, artist_index)), shape=shape
    )
    W_binary = sparse.csr_matrix(
        (np.ones(len(weights)), (user_index, artist_index)), shape=shape
    )

    print("Constructing TF-IDF artist-tag profiles...")
    tag_triples = tagged[["userID", "artistID", "tagID"]].drop_duplicates()
    tag_frequency = tag_triples.groupby("tagID")["artistID"].nunique()
    n_tagged_artists = tag_triples["artistID"].nunique()
    retained_tags = tag_frequency.index[
        (tag_frequency >= 5) & (tag_frequency <= 0.5 * n_tagged_artists)
    ]

    # Estimate overall tag prevalence from the tag data and build matrix rows
    # only for artists in the listening data.
    filtered_tags = tag_triples.loc[
        tag_triples["tagID"].isin(retained_tags)
        & tag_triples["artistID"].isin(artist_to_index)
    ]
    artist_tag = (
        filtered_tags.groupby(["artistID", "tagID"])["userID"]
        .nunique()
        .rename("distinct_taggers")
        .reset_index()
    )
    retained_tag_ids = np.sort(artist_tag["tagID"].unique())
    tag_to_index = {tag_id: i for i, tag_id in enumerate(retained_tag_ids)}
    artist_tag["a"] = artist_tag["artistID"].map(artist_to_index)
    artist_tag["t"] = artist_tag["tagID"].map(tag_to_index)
    tag_df = artist_tag.groupby("t")["artistID"].nunique()
    artist_tag["df"] = artist_tag["t"].map(tag_df)
    artist_tag["tfidf"] = np.log1p(artist_tag["distinct_taggers"]) * np.log(
        (1 + n_tagged_artists) / (1 + artist_tag["df"])
    )

    T_artist = sparse.csr_matrix(
        (
            artist_tag["tfidf"].to_numpy(),
            (artist_tag["a"].to_numpy(), artist_tag["t"].to_numpy()),
        ),
        shape=(n_artists, len(retained_tag_ids)),
    )
    T_artist = row_l2_normalize(T_artist)

    # Each entry ties its stable CSV column prefix to its display label and matrix.
    profiles = (
        ("semantic_log", "Tag-semantic (log weights)", W_log @ T_artist),
        ("listening_log", "Direct listening (log weights)", W_log),
        ("listening_binary", "Direct listening (binary)", W_binary),
        ("listening_raw", "Direct listening (raw weights)", W_raw),
    )

    print("Matching friendships to degree/activity-stratified non-friends...")
    matched_u, matched_v, replacement_strata = match_nonfriends(
        friend_u, friend_v, node_strata, n_users, rng
    )

    # Matching diagnostics use all dyad endpoints.
    friend_endpoints = np.concatenate([friend_u, friend_v])
    matched_endpoints = np.concatenate([matched_u, matched_v])
    matching_variables = {
        "log_degree": np.log1p(degree),
        "log_total_plays": np.log1p(total_plays),
        "artists_listened": artists_listened,
    }
    balance_rows = []
    for variable, values in matching_variables.items():
        friend_values = values[friend_endpoints]
        matched_values = values[matched_endpoints]
        balance_rows.append(
            {
                "variable": variable,
                "friend_mean": friend_values.mean(),
                "matched_nonfriend_mean": matched_values.mean(),
                "standardized_mean_difference": standardized_mean_difference(
                    friend_values, matched_values
                ),
            }
        )
    balance = pd.DataFrame(balance_rows)
    balance.to_csv(
        TABLE_DIR / "homophily_matching_balance.csv", index=False
    )

    print("Computing similarities, intervals, and permutation tests...")
    pair_results = pd.DataFrame(
        {
            "match_id": np.arange(1, len(friends) + 1),
            "friend_user1": user_ids[friend_u],
            "friend_user2": user_ids[friend_v],
            "matched_nonfriend_user1": user_ids[matched_u],
            "matched_nonfriend_user2": user_ids[matched_v],
        }
    )
    summary_rows = []

    for stem, profile_name, matrix in profiles:
        # Unit rows turn dot products into cosine similarities. Build one dense
        # similarity matrix at a time for fast lookup during the permutations.
        profile = row_l2_normalize(matrix)
        similarity = (profile @ profile.T).toarray()
        friend_similarity = similarity[friend_u, friend_v]
        nonfriend_similarity = similarity[matched_u, matched_v]
        differences = friend_similarity - nonfriend_similarity

        pair_results[f"{stem}_friend"] = friend_similarity
        pair_results[f"{stem}_matched_nonfriend"] = nonfriend_similarity
        pair_results[f"{stem}_difference"] = differences

        ci_lower, ci_upper = bootstrap_mean_interval(
            differences, BOOTSTRAP_REPETITIONS, rng
        )
        observed = differences.mean()
        permutation_differences = permuted_similarity_gaps(
            similarity, friend_u, friend_v, matched_u, matched_v, rng
        )

        # Include the observed assignment in the Monte Carlo calculation.
        exceedances = np.count_nonzero(permutation_differences >= observed)
        p_one_sided = (1 + exceedances) / (PERMUTATION_REPETITIONS + 1)
        if stem == "semantic_log":
            plot_permutation_test(
                permutation_differences, observed, exceedances, p_one_sided
            )

        summary_rows.append(
            {
                "profile": profile_name,
                "friend_pairs": len(friends),
                "matched_nonfriend_pairs": len(matched_u),
                "friend_mean": friend_similarity.mean(),
                "friend_median": np.median(friend_similarity),
                "matched_nonfriend_mean": nonfriend_similarity.mean(),
                "matched_nonfriend_median": np.median(nonfriend_similarity),
                "mean_difference": observed,
                "percent_difference_vs_matched": (
                    100 * observed / nonfriend_similarity.mean()
                ),
                "ci_95_lower": ci_lower,
                "ci_95_upper": ci_upper,
                "paired_standardized_effect": observed / differences.std(ddof=1),
                "qap_p_one_sided": p_one_sided,
                "qap_p_two_sided": (
                    1
                    + np.count_nonzero(
                        np.abs(permutation_differences) >= abs(observed)
                    )
                )
                / (PERMUTATION_REPETITIONS + 1),
                "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
                "permutation_repetitions": PERMUTATION_REPETITIONS,
            }
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(TABLE_DIR / "homophily_summary.csv", index=False)
    pair_results.to_csv(
        TABLE_DIR / "homophily_pair_similarities.csv", index=False
    )
    profile_summary = pd.DataFrame(
        {
            "quantity": [
                "Users",
                "Friend pairs",
                "Matched non-friend pairs",
                "Tagged artists used for IDF",
                "Retained tags",
                "Nonzero artist-tag cells",
                "Degree bins",
                "Activity bins",
                "Node strata",
                "Strata requiring replacement",
            ],
            "value": [
                n_users,
                len(friends),
                len(matched_u),
                n_tagged_artists,
                len(retained_tag_ids),
                len(artist_tag),
                len(np.unique(degree_bin)),
                len(np.unique(activity_bin)),
                len(unique_joint_labels),
                replacement_strata,
            ],
        }
    )
    profile_summary.to_csv(
        TABLE_DIR / "homophily_profile_summary.csv", index=False
    )

    plot_effects(summary)
    plot_semantic_distributions(
        pair_results["semantic_log_friend"].to_numpy(),
        pair_results["semantic_log_matched_nonfriend"].to_numpy(),
    )

    print("\nMain results:")
    print(
        summary[
            [
                "profile",
                "friend_mean",
                "matched_nonfriend_mean",
                "mean_difference",
                "ci_95_lower",
                "ci_95_upper",
                "qap_p_one_sided",
            ]
        ].to_string(index=False)
    )
    print(
        "Maximum absolute matching SMD:",
        f"{balance['standardized_mean_difference'].abs().max():.4f}",
    )


def plot_effects(summary: pd.DataFrame) -> None:
    """Plot the four gaps with descriptive intervals and permutation p-values."""
    fig, (ax, stats_ax) = plt.subplots(
        1,
        2,
        figsize=(10.5, 4.2),
        gridspec_kw={"width_ratios": [1.65, 1]},
        layout="constrained",
    )
    positions = np.arange(len(summary))[::-1]
    effects = summary["mean_difference"].to_numpy()
    lower = summary["ci_95_lower"].to_numpy()
    upper = summary["ci_95_upper"].to_numpy()
    ax.axvline(0, color="0.65", linewidth=1)
    ax.errorbar(
        effects,
        positions,
        xerr=np.vstack([effects - lower, upper - effects]),
        fmt="o",
        color="#E68613",
        ecolor="#236B8E",
        elinewidth=2,
        capsize=5,
        markersize=7,
    )
    ax.set_yticks(positions, summary["profile"])
    ax.set_ylim(-0.5, positions[0] + 0.85)
    ax.set_xlabel("Mean cosine similarity gap (friends − matched non-friends)")
    fig.suptitle(
        "Friends have more similar music tastes than matched non-friends",
        x=0.02,
        ha="left",
        fontsize=15,
    )
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right", "left"]].set_visible(False)
    stats_ax.set_ylim(ax.get_ylim())
    stats_ax.set_axis_off()
    heading_y = positions[0] + 0.58
    stats_ax.text(0.02, heading_y, "Gap [95% interval]", fontweight="bold")
    stats_ax.text(0.76, heading_y, "One-sided $p$", ha="center", fontweight="bold")
    for position, row in zip(positions, summary.itertuples(index=False)):
        stats_ax.text(
            0.02,
            position,
            f"{row.mean_difference:+.3f} [{row.ci_95_lower:.3f}, {row.ci_95_upper:.3f}]",
            va="center",
        )
        stats_ax.text(
            0.76, position, f"{row.qap_p_one_sided:.6f}", ha="center", va="center"
        )
    fig.savefig(
        FIGURE_DIR / "homophily_effects.png", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)


def plot_semantic_distributions(
    friend_semantic: np.ndarray, nonfriend_semantic: np.ndarray
) -> None:
    """Plot the primary metric's distributions and group means."""
    grid = np.linspace(0, 1, 400)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for values, label, color in [
        (nonfriend_semantic, "Matched non-friends", "#4C78A8"),
        (friend_semantic, "Friends", "#F58518"),
    ]:
        density = gaussian_kde(values)(grid)
        ax.fill_between(grid, density, alpha=0.42, color=color, label=label)
        ax.plot(grid, density, color=color, linewidth=2)
        ax.axvline(values.mean(), color=color, linestyle="--", linewidth=2)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Cosine similarity")
    ax.set_ylabel("Density")
    ax.set_title(
        "Tag-semantic taste similarity by friendship status",
        loc="left",
        fontsize=15,
    )
    ax.legend(frameon=False, ncol=2, loc="upper center")
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "semantic_similarity_distributions.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

if __name__ == "__main__":
    main()
