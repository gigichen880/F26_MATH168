"""Build the artist x tag matrix M and the artist x user listening matrix (step 2)."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize


def artists_with_min_listeners(user_artists, min_listeners):
    listeners = user_artists.groupby("artistID")["userID"].nunique()
    return set(listeners[listeners >= min_listeners].index)


def build_artist_tag_matrix(genre_events, min_tags=3, min_artists_per_tag=2,
                            restrict_to=None, verbose=True):
    """Sparse artist x tag count matrix.

    M[i, j] = number of distinct users who applied cleaned tag j to artist i.

    Filters (repeated until stable, since each can affect the other):
      - artists need >= min_tags distinct cleaned tags
      - tags need to be applied to >= min_artists_per_tag kept artists
    restrict_to: optional set of artistIDs (e.g. artists with >= 10 listeners)

    Returns (M, artist_ids, tag_names), with M as a float CSR matrix.
    """
    counts = (
        genre_events.groupby(["artistID", "canonical"])["userID"].nunique()
        .rename("n").reset_index()
    )
    if restrict_to is not None:
        counts = counts[counts["artistID"].isin(restrict_to)]

    while True:
        n_before = len(counts)
        tags_per_artist = counts.groupby("artistID")["canonical"].transform("size")
        counts = counts[tags_per_artist >= min_tags]
        artists_per_tag = counts.groupby("canonical")["artistID"].transform("size")
        counts = counts[artists_per_tag >= min_artists_per_tag]
        if len(counts) == n_before:
            break

    artist_ids = np.sort(counts["artistID"].unique())
    tag_names = np.sort(counts["canonical"].unique())
    rows = np.searchsorted(artist_ids, counts["artistID"])
    cols = np.searchsorted(tag_names, counts["canonical"])
    M = sparse.csr_matrix(
        (counts["n"].astype(float), (rows, cols)), shape=(len(artist_ids), len(tag_names))
    )
    if verbose:
        print(f"artist x tag matrix: {M.shape[0]:,} artists x {M.shape[1]:,} tags, "
              f"{M.nnz:,} nonzeros (density {M.nnz / np.prod(M.shape):.3%})")
    return M, artist_ids, tag_names


def tfidf(M):
    """TF-IDF weighting (log-scaled counts) with L2-normalized rows.

    Down-weights tags that are applied to almost every artist ('rock', 'pop').
    """
    return TfidfTransformer(sublinear_tf=True).fit_transform(M)


LISTENING_WEIGHTINGS = ("binary", "log", "share")


def listening_matrix(user_artists, artist_ids, weighting="binary"):
    """Artist x user matrix aligned to artist_ids, with L2-normalized rows.

    weighting:
      "binary" - 1 if the user listens to the artist (used to validate tag clusters)
      "log"    - log(1 + play count); damps superfans (plays range 1 to 352,698)
      "share"  - play count / the user's total plays over all their artists,
                 so every user contributes the same total weight

    Row dot products are cosine similarities of the artists' listener vectors.
    """
    if weighting not in LISTENING_WEIGHTINGS:
        raise ValueError(f"weighting must be one of {LISTENING_WEIGHTINGS}")
    ua = user_artists
    if weighting == "share":
        ua = ua.assign(weight=ua["weight"] / ua.groupby("userID")["weight"].transform("sum"))
    ua = ua[ua["artistID"].isin(artist_ids)]
    users = np.sort(ua["userID"].unique())
    rows = np.searchsorted(artist_ids, ua["artistID"])
    cols = np.searchsorted(users, ua["userID"])
    w = ua["weight"].to_numpy(dtype=float)
    vals = {"binary": np.ones(len(ua)), "log": np.log1p(w), "share": w}[weighting]
    L = sparse.csr_matrix((vals, (rows, cols)), shape=(len(artist_ids), len(users)))
    return normalize(L)


def artist_names(artists, artist_ids):
    return pd.Series(artist_ids).map(artists.set_index("id")["name"]).to_numpy()
