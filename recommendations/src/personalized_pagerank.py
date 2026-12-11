"""Exact bipartite PPR via a positive definite reduced user system.

No walk truncation or approximate graph is used.  With a=1-r, R=D_u^-1 B,
C=D_a^-1 B.T, H=r(I-a² RC)^-1, artist mass=a H R.  RC is similar to
M=ZZ.T with Z=D_u^-1/2 B D_a^-1/2, so Cholesky solves the symmetric system.
Only the 1892 by 1892 user system is dense; artist scores are batched.
"""
import numpy as np
from scipy import sparse, linalg
from scipy.sparse.csgraph import connected_components


class BipartitePPR:
    def __init__(self, raw, mode='log'):
        self.B = raw.copy().astype(float)
        if mode in ('log','user_normalized'):
            self.B.data = np.log1p(self.B.data)
        if mode == 'user_normalized':
            self.B = sparse.diags(1/np.asarray(self.B.sum(axis=1)).ravel()) @ self.B
        if mode not in ('raw','log','user_normalized'):
            raise ValueError(mode)
        self.B = self.B.tocsr()
        self.du = np.asarray(self.B.sum(axis=1)).ravel()
        self.da = np.asarray(self.B.sum(axis=0)).ravel()
        if (self.du<=0).any():
            raise ValueError('Target/background users must have training edges')
        ia = np.divide(1,self.da,out=np.zeros_like(self.da),where=self.da>0)
        self.R = sparse.diags(1/self.du) @ self.B
        self.C = sparse.diags(ia) @ self.B.T
        z = sparse.diags(1/np.sqrt(self.du)) @ self.B @ sparse.diags(np.sqrt(ia))
        self.M = (z @ z.T).toarray()
        # Connected components enforce exact zero outside reachable components,
        # including any tiny positive roundoff in the dense solve.
        adj = sparse.bmat([[None,self.B],[self.B.T,None]],format='csr')
        _, labels = connected_components(adj,directed=False)
        self.user_component, self.item_component = labels[:raw.shape[0]], labels[raw.shape[0]:]
        self.diagnostics = dict(mode=mode, max_user_transition_error=float(np.max(np.abs(np.asarray(self.R.sum(axis=1)).ravel()-1))),
            max_artist_transition_error=float(np.max(np.abs(np.asarray(self.C.sum(axis=1)).ravel()[self.da>0]-1))))

    def solve(self, restart):
        if not 0<restart<1:
            raise ValueError('restart must lie in (0,1)')
        self.r, self.a = restart, 1-restart
        a = np.eye(len(self.du))-self.a**2*self.M
        inv = linalg.cho_solve(linalg.cho_factor(a,lower=True,check_finite=False),np.eye(len(self.du)),check_finite=False)
        self.H = restart*inv*np.sqrt(self.du)[None,:]/np.sqrt(self.du)[:,None]
        self.diagnostics.update(restart=restart, solver='exact symmetric Cholesky',
            min_user_probability=float(self.H.min()), max_mass_error=0., max_stationary_residual=0., min_artist_probability=0.)
        return self

    def score_batches(self, user_indices, batch_size=96):
        for start in range(0,len(user_indices),batch_size):
            us = np.asarray(user_indices[start:start+batch_size])
            h = self.H[us]
            scores = self.a*np.asarray(h @ self.R)
            minimum = float(scores.min())
            # Full stationary residual and probability mass, before ranking masks.
            residual = self.a*np.asarray(scores @ self.C)-h
            residual[np.arange(len(us)),us] += self.r
            self.diagnostics['max_stationary_residual'] = max(self.diagnostics['max_stationary_residual'],float(np.abs(residual).max()))
            self.diagnostics['max_mass_error'] = max(self.diagnostics['max_mass_error'],float(np.abs(h.sum(axis=1)+scores.sum(axis=1)-1).max()))
            self.diagnostics['min_artist_probability'] = min(self.diagnostics['min_artist_probability'],minimum)
            if minimum < -1e-11:
                raise ArithmeticError('Negative PPR probability')
            scores = np.maximum(scores,0)
            scores[self.user_component[us,None]!=self.item_component[None,:]] = 0
            yield us,scores
        assert self.diagnostics['max_mass_error'] < 1e-9
        assert self.diagnostics['max_stationary_residual'] < 1e-9


def networkx_check(model, users):
    import networkx as nx
    n = model.B.shape[0]
    g = nx.Graph()
    g.add_nodes_from(range(n+model.B.shape[1]))
    coo = model.B.tocoo()
    g.add_weighted_edges_from((int(u),n+int(i),float(w)) for u,i,w in zip(coo.row,coo.col,coo.data))
    checks = []
    for u in users:
        ref = nx.pagerank(g,alpha=model.a,personalization={int(u):1.},tol=1e-15,max_iter=2000,weight='weight')
        got = next(model.score_batches([int(u)]))[1][0]
        expected = np.array([ref[n+i] for i in range(model.B.shape[1])])
        checks.append(dict(user_index=int(u),max_artist_abs_error=float(np.max(np.abs(got-expected))),l1_artist_error=float(np.abs(got-expected).sum())))
    assert max(x['max_artist_abs_error'] for x in checks)<1e-9
    return checks
