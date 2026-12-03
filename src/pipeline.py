"""Shared setup so every notebook works on the same artists and tag features."""

import embeddings
import matrix as mx
import tag_cleaning as tc


def tag_features(d, min_users=10, merge_threshold=0.85, min_listeners=10,
                 min_tags=3, cache_dir=None, verbose=True):
    """Clean tags and build the artist x tag TF-IDF matrix.

    Uses the same defaults as notebooks/artist_tag_clustering.ipynb, so the
    resulting artist set (about 1,468 artists) matches that analysis.

    Returns a dict with M (counts), X (TF-IDF), artist_ids, tag_names,
    names (artist names) and listeners (listener count per artist).
    """
    mapping, _ = tc.build_tag_mapping(
        d, min_users=min_users, use_embeddings=embeddings.available(),
        threshold=merge_threshold, cache_dir=cache_dir, verbose=verbose,
    )
    genre_events = tc.apply_mapping(d["tag_events"], mapping, categories=("genre",))
    restrict = (None if min_listeners is None
                else mx.artists_with_min_listeners(d["user_artists"], min_listeners))
    M, artist_ids, tag_names = mx.build_artist_tag_matrix(
        genre_events, min_tags=min_tags, restrict_to=restrict, verbose=verbose)
    listeners = (d["user_artists"].groupby("artistID")["userID"].nunique()
                 .reindex(artist_ids).to_numpy())
    return {
        "M": M, "X": mx.tfidf(M), "artist_ids": artist_ids, "tag_names": tag_names,
        "names": mx.artist_names(d["artists"], artist_ids), "listeners": listeners,
        "mapping": mapping,
    }
