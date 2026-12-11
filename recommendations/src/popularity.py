"""Global baselines computed only from the training matrix."""
import numpy as np


def popularity_scores(raw):
    return {'degree':np.asarray((raw>0).sum(axis=0)).ravel().astype(float),
            'strength':np.asarray(raw.sum(axis=0)).ravel()}


def rank_positive(scores, item_ids, allowed, seen, k=20):
    """Deterministic top k; positive-only, no padding, ties by actual ID."""
    s = np.asarray(scores).ravel()
    mask = np.asarray(allowed,dtype=bool).copy() & (s>0) & np.isfinite(s)
    mask[np.asarray(seen,dtype=int)] = False
    ix = np.flatnonzero(mask)
    if len(ix)>k:
        cutoff = np.partition(s[ix],len(ix)-k)[len(ix)-k]
        ix = ix[s[ix]>=cutoff]
    return ix[np.lexsort((item_ids[ix],-s[ix]))][:k]
