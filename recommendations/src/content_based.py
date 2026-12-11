"""Unique-user TF-IDF, sparse cosine neighbors, and log-weight profiles."""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer
from .popularity import rank_positive


def fit_features(counts):
    usable = np.diff(counts.indptr)>0
    transformer = TfidfTransformer(norm='l2',use_idf=True,smooth_idf=True,sublinear_tf=False)
    fitted = transformer.fit_transform(counts[usable]).tocsr()
    coo = fitted.tocoo()
    full = sparse.csr_matrix((coo.data,(np.flatnonzero(usable)[coo.row],coo.col)),shape=counts.shape)
    return full,usable,transformer.idf_


def cosine_neighbors(features, item_ids, max_neighbors=200, block_size=192):
    """At most block_size by catalog temporary sparse products; no dense A²."""
    rows,cols,values = [],[],[]
    for start in range(0,features.shape[0],block_size):
        block = (features[start:start+block_size] @ features.T).tocsr()
        for j in range(block.shape[0]):
            i = start+j
            row = block.getrow(j)
            allowed = (row.indices!=i) & (row.data>0)
            ix, val = row.indices[allowed], row.data[allowed]
            if len(ix)>max_neighbors:
                cutoff = np.partition(val,len(val)-max_neighbors)[len(val)-max_neighbors]
                keep = val>=cutoff
                ix,val = ix[keep],val[keep]
            take = np.lexsort((item_ids[ix],-val))[:max_neighbors]
            rows.extend([i]*len(take)); cols.extend(ix[take]); values.extend(val[take])
    return sparse.csr_matrix((values,(rows,cols)),shape=(features.shape[0],features.shape[0]))


def truncate_neighbors(neighbors,item_ids,k):
    out=neighbors.copy()
    for i in range(out.shape[0]):
        a,b=out.indptr[i:i+2]
        if b-a>k:
            order=np.lexsort((item_ids[out.indices[a:b]],-out.data[a:b]))
            out.data[a+order[k:]]=0
    out.eliminate_zeros()
    return out


def user_profiles(raw):
    q=raw.copy().astype(float)
    q.data=np.log1p(q.data)
    return (sparse.diags(1/np.asarray(q.sum(axis=1)).ravel()) @ q).tocsr()


def content_scores(raw, neighbors):
    return (user_profiles(raw) @ neighbors).tocsr()
